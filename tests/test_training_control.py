"""Run the real slime loops with the budget and training-control patches applied."""

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from modal_dojo import Budget
from modal_dojo.common import budget as budget_mod
from modal_dojo.common import run_control
from modal_dojo.common.budget_stop_patch import patch_source as budget_patch
from modal_dojo.common.patch_training_control import patch_source as control_patch

TESTDATA = Path(__file__).parent / "testdata" / "budget_stop"
RUN_ID = "test-run"


class FakeStore:
    requests: dict = {}
    states: dict = {}

    def __init__(self, run_id):
        self.run_id = run_id

    def request(self):
        return self.requests.get(self.run_id)

    def state(self):
        return self.states.get(self.run_id)

    def publish(self, state, *, durable=False):
        self.states[self.run_id] = state.model_copy(deep=True)

    def submit(self, request):
        self.requests[self.run_id] = request


@pytest.fixture(autouse=True)
def fake_store(monkeypatch):
    FakeStore.requests, FakeStore.states = {}, {}
    monkeypatch.setattr(run_control, "ControlStore", FakeStore)
    monkeypatch.setenv("MODAL_DOJO_TRAINING_RUN_ID", RUN_ID)
    monkeypatch.delenv(budget_mod.BUDGET_ENV, raising=False)


@pytest.mark.parametrize(
    "name",
    ["slime_train", "slime_train_async", "miles_train", "miles_train_async"],
)
def test_control_patch_passes_the_budget_decision_to_the_controller(name):
    src = (TESTDATA / f"{name}.py.input").read_text()
    patched = control_patch(budget_patch(src))
    assert "check(rollout_id + 1, budget_final=_md_final)" in patched.replace(
        "check_async", "check"
    )
    assert "_dojo_control.exit_after_save" in patched
    assert "budget_final" not in control_patch(src)


def _run_slime(monkeypatch, name, *, num_rollout, budget=None, on_train=None, **extra):
    events = []

    class Model:
        def __init__(self, role):
            self.role = role

        def update_weights(self):
            events.append(("update_weights",))

        def async_train(self, rollout_id, data, external_data=None):
            events.append((f"train_{self.role}", rollout_id))
            if on_train:
                on_train(self.role, rollout_id)

        def save_model(self, rollout_id, force_sync=False):
            events.append((f"save_{self.role}", rollout_id, force_sync))

        def clear_memory(self):
            pass

        def create(self):
            pass

    class Method:
        def __init__(self, name):
            self.name = name

        def remote(self, *args, **kwargs):
            events.append((self.name, *args))
            return (self.name, *args)

    class RolloutManager:
        generate = Method("generate")
        dispose = Method("dispose")
        eval = Method("eval")
        save = Method("save_rollout")
        onload_weights = onload_kv = offload = check_weights = Method("noop")

    def ray_get(value):
        if isinstance(value, tuple) and value and value[0] == "generate":
            events.append(("wait", value[1]))
        return value

    def should_run_periodic_action(rollout_id, interval, per_epoch=None, total=None):
        if interval is None:
            return False
        return (rollout_id + 1) % interval == 0 or rollout_id == total - 1

    use_critic = extra.get("use_critic", False)
    fakes = {
        "ray": SimpleNamespace(get=ray_get),
        "slime": types.ModuleType("slime"),
        "slime.ray": types.ModuleType("slime.ray"),
        "slime.ray.placement_group": SimpleNamespace(
            create_placement_groups=lambda args: {"rollout": None},
            create_rollout_manager=lambda args, pg: (RolloutManager(), 1000),
            create_training_models=lambda args, pgs, rm: (
                Model("actor"),
                Model("critic") if use_critic else None,
            ),
        ),
        "slime.utils": types.ModuleType("slime.utils"),
        "slime.utils.arguments": SimpleNamespace(parse_args=None),
        "slime.utils.logging_utils": SimpleNamespace(
            configure_logger=lambda: None,
            finish_tracking=lambda args: None,
            init_tracking=lambda args: None,
        ),
        "slime.utils.misc": SimpleNamespace(
            should_run_periodic_action=should_run_periodic_action
        ),
    }
    for module_name, module in fakes.items():
        monkeypatch.setitem(sys.modules, module_name, module)
    if budget is not None:
        env = budget.driver_env(started_at=0.0, gpus=1, gpu_hour_usd=None)
        monkeypatch.setenv(budget_mod.BUDGET_ENV, env[budget_mod.BUDGET_ENV])

    src = (TESTDATA / f"{name}.py.input").read_text()
    if budget is not None:
        src = budget_patch(src)
    namespace = {"__name__": name}
    exec(compile(control_patch(src), "train.py", "exec"), namespace)
    args = SimpleNamespace(
        colocate=False,
        release_train=False,
        offload_rollout=False,
        offload_train=False,
        check_weight_update_equal=False,
        num_rollout=num_rollout,
        start_rollout_id=0,
        eval_interval=1,
        skip_eval_before_train=True,
        use_critic=False,
        num_critic_only_steps=0,
        save_interval=None,
        rollout_global_dataset=False,
        update_weights_interval=1,
        save="/checkpoints/run",
        load=None,
    )
    for key, value in extra.items():
        setattr(args, key, value)
    namespace["train"](args)
    return events, FakeStore.states[RUN_ID]


def _clock(monkeypatch, times):
    clock = iter(times)
    monkeypatch.setattr(budget_mod.time, "time", lambda: next(clock))


def test_budget_stop_is_reported_by_the_controller(monkeypatch):
    _clock(monkeypatch, [0.0, 0.0, 30.0])  # rollout 2 spends the budget
    events, state = _run_slime(
        monkeypatch,
        "slime_train",
        num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
        budget=Budget(max_hours=0.005),
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    assert [e for e in events if e[0] == "save_actor"] == [("save_actor", 2, True)]
    # Unlike a requested stop, a spent Budget keeps its weight sync and final eval.
    tail = [e[0] for e in events[events.index(("save_actor", 2, True)) :]]
    assert tail == ["save_actor", "update_weights", "eval", "dispose"]
    assert state.phase == "completed"
    assert state.stop_reason == "budget"
    assert state.checkpoint_path == "/checkpoints/run"


def test_spent_budget_starts_no_generation_and_drains_the_prefetch(monkeypatch):
    _clock(monkeypatch, [0.0, 0.0, 30.0])
    events, state = _run_slime(
        monkeypatch,
        "slime_train_async",
        num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
        budget=Budget(max_hours=0.005),
        update_weights_interval=4,  # no weight sync drains rollout 3 for us
    )
    generated = [e[1] for e in events if e[0] == "generate"]
    waited = [e[1] for e in events if e[0] == "wait"]
    assert generated == [0, 1, 2, 3]  # 3 was prefetched before the budget ran out
    assert waited == generated
    assert events.index(("wait", 3)) < events.index(("save_actor", 2, True))
    assert events[-1][0] == "dispose"
    assert state.stop_reason == "budget"


def test_target_beyond_a_spent_budget_is_not_applied(monkeypatch):
    _clock(monkeypatch, [0.0, 0.0, 30.0])

    def extend(role, rollout_id):
        if rollout_id == 0:
            run_control.request_stop(RUN_ID, 10)

    events, state = _run_slime(
        monkeypatch,
        "slime_train",
        num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
        budget=Budget(max_hours=0.005),
        on_train=extend,
    )
    status = run_control.control_status(RUN_ID)
    assert state.completed_steps == 3
    assert status.request_status == "not_applied"


@pytest.mark.parametrize("name", ["slime_train", "slime_train_async"])
def test_requested_stop_saves_and_exits_after_the_save(monkeypatch, name):
    def shorten(role, rollout_id):
        if rollout_id == 0:
            run_control.request_stop(RUN_ID, 2)

    events, state = _run_slime(monkeypatch, name, num_rollout=8, on_train=shorten)
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1]
    assert events[-2:] == [("save_actor", 1, True), ("dispose",)]
    assert state.phase == "stopped"
    assert state.stop_reason == "request"
    assert run_control.control_status(RUN_ID).request_status == "stopped"


def test_requested_stop_within_a_budget_is_a_requested_stop(monkeypatch):
    def shorten(role, rollout_id):
        if rollout_id == 0:
            run_control.request_stop(RUN_ID, 2)

    events, state = _run_slime(
        monkeypatch,
        "slime_train",
        num_rollout=4,
        budget=Budget(max_rollouts=4),
        on_train=shorten,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1]
    assert state.phase == "stopped"
    assert state.stop_reason == "request"


@pytest.mark.parametrize("name", ["slime_train", "slime_train_async"])
def test_actor_critic_stop_targets_start_after_critic_only_steps(monkeypatch, name):
    def shorten(role, rollout_id):
        if role == "critic" and rollout_id == 0:
            with pytest.raises(ValueError, match="at least 4"):
                run_control.request_stop(RUN_ID, 3)
            run_control.request_stop(RUN_ID, 4)

    events, state = _run_slime(
        monkeypatch,
        name,
        num_rollout=8,
        on_train=shorten,
        use_critic=True,
        num_critic_only_steps=3,
    )
    assert state.min_steps == 4
    assert [e[1] for e in events if e[0] == "train_actor"] == [3]
    saves = [e for e in events if e[0].startswith("save_")]
    assert saves == [("save_actor", 3, True), ("save_critic", 3, True)]
    assert state.phase == "stopped"


def test_final_acknowledgment_retries_transient_publish_errors(monkeypatch):
    import modal

    monkeypatch.setattr(run_control.time, "sleep", lambda seconds: None)
    failures = iter([True, True, False, False])
    publish = FakeStore.publish

    def flaky(self, state, *, durable=False):
        if state.phase == "completed" and next(failures):
            raise modal.exception.ConnectionError("transient")
        publish(self, state, durable=durable)

    monkeypatch.setattr(FakeStore, "publish", flaky)
    events, state = _run_slime(monkeypatch, "slime_train", num_rollout=2)
    assert state.phase == "completed"
    assert events[-1] == ("dispose",)
