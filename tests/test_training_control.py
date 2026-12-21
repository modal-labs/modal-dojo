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
    [
        "slime_train",
        "slime_train_async",
        "miles_disposer_train",
        "miles_disposer_train_async",
    ],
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
    # Only the budget reads this clock; the patched loops also call time.time().
    monkeypatch.setattr(budget_mod, "time", SimpleNamespace(time=lambda: next(clock)))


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


def _target_original(requests):
    """Request each (rollout_id, target) pair while that rollout trains."""

    def on_train(role, rollout_id):
        if rollout_id in requests:
            run_control.request_stop(RUN_ID, requests[rollout_id])

    return on_train


# Naming the original step count directly, or reverting an extension to it.
ORIGINAL_TARGETS = [{0: 3}, {0: 5, 2: 3}]


@pytest.mark.parametrize("name", ["slime_train", "slime_train_async"])
@pytest.mark.parametrize("requests", ORIGINAL_TARGETS)
@pytest.mark.parametrize("update_weights_interval", [1, 2])
def test_original_target_finishes_like_an_untouched_run(
    monkeypatch, name, requests, update_weights_interval
):
    events, state = _run_slime(
        monkeypatch,
        name,
        num_rollout=3,
        on_train=_target_original(requests),
        update_weights_interval=update_weights_interval,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    # Native end: no forced save, then the native final eval.
    assert events[-2:] == [("eval", 2), ("dispose",)]
    assert not [e for e in events if e[0] == "save_actor" and e[2]]
    # A generation started for the reverted extension is waited for.
    assert {e[1] for e in events if e[0] == "generate"} == {
        e[1] for e in events if e[0] == "wait"
    }
    assert state.phase == "completed"
    assert state.stop_reason is None
    assert run_control.control_status(RUN_ID).request_status == "completed"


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


DISPOSER = [
    "miles_disposer_train",
    "miles_disposer_train_async",
    "miles_disposer_beam_train_async",
]
DISPOSER_ASYNC = DISPOSER[1:]


def _run_miles(monkeypatch, name, *, num_rollout, budget=None, on_train=None, **extra):
    """Run a current (Disposer-layout) Miles loop against async fakes."""
    import asyncio

    events, tasks = [], []
    use_critic = extra.get("use_critic", False)

    async def noop(*args, **kwargs):
        pass

    class Model:
        def __init__(self, role):
            self.role = role

        async def train(self, rollout_id, data, external_data=None):
            # The data's rollout proves no step trains on a stale batch.
            events.append((f"train_{self.role}", rollout_id, data[1]))
            if on_train:
                on_train(self.role, rollout_id)

        async def save_model(self, rollout_id, force_sync=False):
            events.append((f"save_{self.role}", rollout_id, force_sync))

        offload = onload = clear_memory = offload_grad_buffer = staticmethod(noop)

    class Executor:
        async def get(self, rollout_id):
            events.append(("generate", rollout_id))
            await asyncio.sleep(0)
            return ("data", rollout_id)

        async def save(self, rollout_id):
            events.append(("save_rollout", rollout_id))

        release = staticmethod(noop)

    class Inference:
        def __getattr__(self, name):
            return noop

    class EvalDispatcher:
        def __init__(self, *args):
            pass

        async def dispatch(self, rollout_id, **kwargs):
            events.append(("eval", rollout_id))

        drain = staticmethod(noop)

    async def eager_create_task(coro):
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    async def update_weights(*args, rollout_id=None):
        events.append(("update_weights", rollout_id))

    executor, inference = Executor(), Inference()
    actor, critic = Model("actor"), Model("critic") if use_critic else None

    async def create_components(args, **kwargs):
        return (inference, executor, 1000), actor, critic

    async def create_rollout_components(args):
        return inference, executor, 1000

    async def create_training_models(args, rollout_executor):
        return actor, critic

    def should_run_periodic_action(rollout_id, interval, per_epoch=None, total=None):
        if interval is None:
            return False
        return (rollout_id + 1) % interval == 0 or rollout_id == total - 1

    miles = SimpleNamespace(
        create_components=create_components,
        create_rollout_components=create_rollout_components,
        create_training_models=create_training_models,
        create_trainer_handles=lambda *args, **kwargs: None,
        maybe_start_api_server=lambda *args, **kwargs: None,
        update_weights=update_weights,
        EvalDispatcher=EvalDispatcher,
        compute_trainer_configs=lambda args: None,
        validate_async_off_policy_correction=lambda args: None,
        parse_args=None,
        Disposer=object,
        eager_create_task=eager_create_task,
        with_disposer=None,
        remove_rollout_data_refs=lambda *args: None,
        remove_train_output_refs=lambda *args: None,
        maybe_start_mini_ft_controller=lambda args: None,
        lora_rollout_enabled=lambda args: False,
        should_run_periodic_action=should_run_periodic_action,
        OrchestratorStartupInfo=object,
        init_orchestration_script=lambda *args, **kwargs: None,
        parse_orchestrator_startup_info=None,
        checkpoint_decay=None,
        GPU_MEMORY_TYPE_CUDA_GRAPH="cuda_graph",
        GPU_MEMORY_TYPE_KV_CACHE="kv_cache",
        GPU_MEMORY_TYPE_WEIGHTS="weights",
    )
    for module_name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.constants",
        "miles",
        "miles.ray",
        "miles.ray.placement_group",
        "miles.ray.rollout",
        "miles.ray.rollout.eval_dispatch",
        "miles.ray.specs",
        "miles.ray.specs.train",
        "miles.utils",
        "miles.utils.arguments",
        "miles.utils.async_utils",
        "miles.utils.data",
        "miles.utils.ft_utils",
        "miles.utils.ft_utils.mini_ft_controller",
        "miles.utils.lora",
        "miles.utils.lora.utils",
        "miles.utils.misc",
        "miles.utils.orchestration_utils",
    ):
        monkeypatch.setitem(sys.modules, module_name, miles)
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
        fully_async=False,
        pause_generation_mode="abort",
        colocate_memory_peak_device="cpu",
        offload_rollout=False,
        offload_train=False,
        check_weight_update_equal=False,
        num_rollout=num_rollout,
        start_rollout_id=0,
        eval_interval=None,
        skip_eval_before_train=True,
        use_critic=False,
        num_critic_only_steps=0,
        save_interval=None,
        save_trigger_sentinel=None,
        keep_recent_checkpoints=None,
        debug_exit_after_rollout=None,
        update_weights_interval=1,
        save="/checkpoints/run",
        load=None,
    )
    for key, value in extra.items():
        setattr(args, key, value)

    async def run():
        startup = args if "beam" in name else SimpleNamespace(args=args)
        await namespace["train"](
            startup, disposer=SimpleNamespace(add=lambda *objs: None)
        )
        # The Disposer runs next: no generation may still be in flight.
        assert all(task.done() for task in tasks)
        await asyncio.gather(*tasks)

    asyncio.run(run())
    trained = [e for e in events if e[0] == "train_actor"]
    assert all(rollout_id == data for _, rollout_id, data in trained), trained
    return events, FakeStore.states[RUN_ID]


@pytest.mark.parametrize("name", DISPOSER)
def test_disposer_entrypoints_take_both_patches(name):
    patched = control_patch(budget_patch((TESTDATA / f"{name}.py.input").read_text()))
    assert "check_async(rollout_id + 1, budget_final=_md_final)" in patched
    lines = patched.splitlines()
    main = lines.index("if __name__ == '__main__':")
    assert lines[main - 1] == "    await _dojo_control.finish_async()"


@pytest.mark.parametrize("name", DISPOSER)
@pytest.mark.parametrize("update_weights_interval", [1, 4])
def test_disposer_requested_stop_saves_and_exits(
    monkeypatch, name, update_weights_interval
):
    def shorten(role, rollout_id):
        if rollout_id == 0:
            run_control.request_stop(RUN_ID, 2)

    events, state = _run_miles(
        monkeypatch,
        name,
        num_rollout=8,
        on_train=shorten,
        update_weights_interval=update_weights_interval,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1]
    assert [e for e in events if e[0] == "save_actor"] == [("save_actor", 1, True)]
    # The requested stop leaves right after its save: no weight sync or eval.
    after = events[events.index(("save_actor", 1, True)) + 1 :]
    assert {e[0] for e in after} <= {"save_rollout"}
    assert state.phase == "stopped"
    assert run_control.control_status(RUN_ID).request_status == "stopped"


@pytest.mark.parametrize("name", DISPOSER)
@pytest.mark.parametrize("requested_during", [0, 1])
@pytest.mark.parametrize("fully_async", [False, True])
def test_disposer_extension_trains_each_new_rollout_on_its_own_batch(
    monkeypatch, name, requested_during, fully_async
):
    if fully_async and name not in DISPOSER_ASYNC:
        pytest.skip("--fully-async requires train_async.py")

    # During rollout 1 the original endpoint has already ruled out prefetch.
    def extend(role, rollout_id):
        if rollout_id == requested_during:
            run_control.request_stop(RUN_ID, 4)

    events, state = _run_miles(
        monkeypatch,
        name,
        num_rollout=2,
        on_train=extend,
        fully_async=fully_async,
        update_weights_interval=2,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2, 3]
    assert [e[1] for e in events if e[0] == "generate"] == [0, 1, 2, 3]
    assert state.completed_steps == 4
    assert state.phase == "stopped"


def test_disposer_colocated_extension_restarts_generation(monkeypatch):
    def extend(role, rollout_id):
        if rollout_id == 1:
            run_control.request_stop(RUN_ID, 3)

    events, state = _run_miles(
        monkeypatch,
        "miles_disposer_train_async",
        num_rollout=2,
        on_train=extend,
        colocate=True,
        fully_async=True,
    )
    assert [e[1] for e in events if e[0] == "generate"] == [0, 1, 2]
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    assert state.phase == "stopped"


@pytest.mark.parametrize("name", DISPOSER_ASYNC)
def test_disposer_spent_budget_drains_and_starts_no_generation(monkeypatch, name):
    _clock(monkeypatch, [0.0, 0.0, 30.0])  # rollout 2 spends the budget
    events, state = _run_miles(
        monkeypatch,
        name,
        num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
        budget=Budget(max_hours=0.005),
        update_weights_interval=4,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    # 3 was prefetched before the budget ran out; nothing starts after it.
    assert [e[1] for e in events if e[0] == "generate"] == [0, 1, 2, 3]
    assert ("save_actor", 2, True) in events
    assert state.phase == "completed"
    assert state.stop_reason == "budget"


def test_disposer_sync_budget_keeps_final_eval(monkeypatch):
    _clock(monkeypatch, [0.0, 0.0, 30.0])
    events, state = _run_miles(
        monkeypatch,
        "miles_disposer_train",
        num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
        budget=Budget(max_hours=0.005),
        eval_interval=1,
    )
    tail = [e[0] for e in events[events.index(("save_actor", 2, True)) :]]
    # Native Miles syncs weights to feed the final eval.
    assert tail == ["save_actor", "update_weights", "eval"]
    assert state.stop_reason == "budget"


@pytest.mark.parametrize("name", DISPOSER)
def test_disposer_run_without_a_request_completes(monkeypatch, name):
    events, state = _run_miles(monkeypatch, name, num_rollout=3, save_interval=3)
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    assert [e[1] for e in events if e[0] == "generate"] == [0, 1, 2]
    assert state.phase == "completed"
    assert state.stop_reason is None


@pytest.mark.parametrize("name", DISPOSER)
@pytest.mark.parametrize("requests", ORIGINAL_TARGETS)
@pytest.mark.parametrize("update_weights_interval", [1, 2])
def test_disposer_original_target_finishes_like_an_untouched_run(
    monkeypatch, name, requests, update_weights_interval
):
    # The harness also asserts no generation is left in flight.
    events, state = _run_miles(
        monkeypatch,
        name,
        num_rollout=3,
        eval_interval=1,
        on_train=_target_original(requests),
        update_weights_interval=update_weights_interval,
    )
    assert [e[1] for e in events if e[0] == "train_actor"] == [0, 1, 2]
    after = [e[0] for e in events[events.index(("train_actor", 2, 2)) + 1 :]]
    assert after[-1] == "eval"
    assert not [e for e in events if e[0] == "save_actor" and e[2]]
    assert state.phase == "completed"
    assert state.stop_reason is None
    assert run_control.control_status(RUN_ID).request_status == "completed"


UNSUPPORTED_ENTRYPOINT = """\
async def train(startup_info, *, disposer):
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        await checkpointer.after_train(rollout_id)
"""


def test_unsupported_entrypoint_is_left_unpatched(tmp_path, capsys):
    from modal_dojo.common.patch_training_control import patch_file

    unsupported = tmp_path / "train_async.py"
    unsupported.write_text(UNSUPPORTED_ENTRYPOINT)
    assert patch_file(unsupported) is False
    assert unsupported.read_text() == UNSUPPORTED_ENTRYPOINT
    assert "dynamic stopping is unavailable" in capsys.readouterr().out

    supported = tmp_path / "train.py"
    supported.write_text((TESTDATA / "slime_train.py.input").read_text())
    assert patch_file(supported) is True
    assert "_dojo_control" in supported.read_text()


def _complete(run):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from modal_dojo.common.launcher_helpers import complete_training_run

    return asyncio.run(
        complete_training_run(
            run,
            checkpoints_volume=Mock(commit=Mock(aio=AsyncMock())),
            app_name="test",
            model={"model_name": "Qwen/Qwen3-0.6B", "model_path": None},
            group_id=None,
        )
    )


def _controlled_run():
    from modal_dojo.common import run as run_mod
    from modal_dojo.common.framework import Framework

    run = run_mod.TrainingRun(
        training_run_id=RUN_ID,
        framework=Framework.MILES,
        config={"metrics": {"provider": "wandb", "project": "t", "run_id": "m"}},
    )
    run_mod.set_checkpoint_location(
        run,
        checkpoint_dir="/checkpoints/run",
        checkpoints_volume_name="outputs",
        checkpoints_mount_path="/checkpoints",
    )
    run.metadata = {**run.metadata, "run_control_attempt": "attempt-1"}
    return run


def test_unregistered_trainer_completes_without_an_acknowledgment(fake_volume):
    run = _controlled_run()
    _complete(run)
    assert run.status.value == "completed"
    assert "run_control" not in run.metadata


def test_registered_trainer_must_acknowledge_its_attempt(fake_volume):
    FakeStore.states[RUN_ID] = run_control.ControlState(
        attempt_id="attempt-0", phase="completed", original_steps=4
    )
    with pytest.raises(RuntimeError, match="acknowledgment"):
        _complete(_controlled_run())


def test_budget_spent_in_critic_only_steps_fails_without_an_actor_checkpoint(
    monkeypatch,
):
    _clock(monkeypatch, [0.0, 30.0])  # rollout 1 spends the budget
    with pytest.raises(RuntimeError, match="actor was never trained"):
        _run_slime(
            monkeypatch,
            "slime_train",
            num_rollout=budget_mod.UNBOUNDED_ROLLOUTS,
            budget=Budget(max_hours=0.005),
            use_critic=True,
            num_critic_only_steps=3,
        )
    state = FakeStore.states[RUN_ID]
    assert state.phase == "failed"
    assert state.stop_reason == "budget"
    assert state.completed_steps == 2
    assert state.checkpoint_path is None


def test_rollout_budget_within_critic_only_steps_is_rejected_at_launch():
    from modal_dojo.common.errors import DojoConfigError

    recipe = SimpleNamespace(
        budget=Budget(max_rollouts=3),
        num_rollout=3,
        use_critic=True,
        extra_config={"num_critic_only_steps": 3},
    )
    with pytest.raises(DojoConfigError, match="critic-only"):
        budget_mod.validate_recipe_budget(recipe)
    recipe.budget, recipe.num_rollout = Budget(max_rollouts=4), 4
    budget_mod.validate_recipe_budget(recipe)
