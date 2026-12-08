from __future__ import annotations

import asyncio
import ast
import copy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from modal.exception import ServiceError

from modal_dojo.common import run_control as control
from modal_dojo.common.patch_training_control import patch_source


class MemoryStore:
    records: dict = {}
    requests: dict = {}
    publications: list = []
    fail_reads = False
    fail_publishes = False

    def __init__(self, run_id):
        self.run_id = run_id

    def state(self):
        return copy.deepcopy(self.records.get(self.run_id))

    def request(self):
        if self.fail_reads:
            raise ServiceError("unavailable")
        return self.requests.get(self.run_id)

    def submit(self, request):
        self.requests[self.run_id] = request

    def publish(self, state, *, durable=False):
        if self.fail_publishes:
            raise ServiceError("unavailable")
        self.records[self.run_id] = copy.deepcopy(state)
        self.publications.append((copy.deepcopy(state), durable))


@pytest.fixture
def store(monkeypatch):
    MemoryStore.records = {}
    MemoryStore.requests = {}
    MemoryStore.publications = []
    MemoryStore.fail_reads = False
    MemoryStore.fail_publishes = False
    monkeypatch.setattr(control, "ControlStore", MemoryStore)
    monkeypatch.setenv("MODAL_DOJO_TRAINING_RUN_ID", "run-1")
    monkeypatch.setenv("MODAL_DOJO_CONTROL_ATTEMPT", "attempt-1")
    return MemoryStore("run-1")


def args(**values):
    return SimpleNamespace(
        **{
            "num_rollout": 50,
            "start_rollout_id": 0,
            "save": "/checkpoints/run-1",
            "load": None,
            "save_interval": 50,
            "eval_interval": None,
            "skip_eval_before_train": True,
            "release_train": False,
            "offload_rollout": False,
            "offload_train": False,
            "use_critic": False,
            "rollout_global_dataset": True,
            "num_critic_only_steps": 0,
            "check_weight_update_equal": False,
            "control_server_port": None,
            "api_server_port": None,
            "colocate_memory_peak_device": "cpu",
            "fully_async": False,
            "colocate": False,
            "update_weights_interval": 1,
            "save_trigger_sentinel": None,
            "debug_exit_after_rollout": None,
            **values,
        }
    )


def test_target_is_acknowledged_at_boundary_and_does_not_change_horizon(store):
    config = args()
    trainer = control.TrainingController(config)
    request = control.request_stop("run-1", 30)
    assert control.control_status("run-1").request_status == "pending"
    trainer.check(3)
    assert store.state().request == request
    assert control.control_status("run-1").request_status == "acknowledged"
    assert config.num_rollout == 50
    trainer.check(29)
    assert not trainer.stopping
    trainer.check(30)
    assert trainer.stopping
    with pytest.raises(RuntimeError, match="without completing"):
        trainer.finish()
    trainer.checkpoint_saved()
    trainer.finish()
    assert control.control_status("run-1").request_status == "stopped"
    assert store.state().completed_steps == 30
    assert store.state().checkpoint_path == config.save


def test_target_can_be_revised_until_stopping_starts(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 10)
    trainer.check(3)
    newer = control.request_stop("run-1", 40)
    trainer.check(10)
    assert not trainer.stopping
    assert store.state().request == newer
    trainer.check(40)
    with pytest.raises(ValueError, match="stopping"):
        control.request_stop("run-1", 45)


def test_late_request_stops_at_current_boundary(store):
    trainer = control.TrainingController(args())
    trainer.check(31)
    control.request_stop("run-1", 30)
    trainer.check(32)
    assert trainer.stopping
    assert store.state().completed_steps == 32


def test_request_racing_shutdown_is_not_falsely_acknowledged(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 30)
    trainer.check(30)
    store.submit(control.StopRequest(stop_step=40))
    trainer.checkpoint_saved()
    trainer.finish()
    status = control.control_status("run-1")
    assert status.requested.stop_step == 40
    assert status.observed.request.stop_step == 30
    assert status.request_status == "not_applied"


def test_transient_read_failure_retains_acknowledged_target(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 5)
    trainer.check(3)
    MemoryStore.fail_reads = True
    trainer.check(5)
    assert trainer.stopping


def test_retry_preserves_target_and_skips_already_completed_updates(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 30)
    trainer.check(30)
    MemoryStore.requests.clear()
    resumed = control.TrainingController(
        args(start_rollout_id=30, load="/checkpoints/run-1")
    )
    assert list(resumed.iterations(30)) == []
    resumed.finish()
    assert store.state().phase == "stopped"
    assert store.state().request.stop_step == 30


def test_acknowledgment_outage_does_not_prevent_checkpointing(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 5)
    trainer.check(3)
    MemoryStore.fail_publishes = True
    trainer.check(5)
    assert trainer.stopping
    trainer.checkpoint_saved()
    assert trainer.state.phase == "checkpointed"
    # Terminal success still requires durable publication.
    with pytest.raises(ServiceError):
        trainer.finish()
    MemoryStore.fail_publishes = False
    trainer.finish()
    assert store.state().phase == "stopped"


@pytest.mark.parametrize("step", [0, -1, True, 1.5, "30"])
def test_invalid_targets_are_rejected(store, step):
    control.TrainingController(args())
    with pytest.raises(ValueError):
        control.request_stop("run-1", step)
    assert not MemoryStore.requests


def test_unregistered_and_checkpoint_disabled_runs_are_rejected(store):
    with pytest.raises(ValueError, match="not registered"):
        control.request_stop("run-1", 30)
    control.TrainingController(args(save=None))
    with pytest.raises(ValueError, match="saving is disabled"):
        control.request_stop("run-1", 30)


SOURCES = [
    (framework, script)
    for framework in ("slime", "miles")
    for script in ("train.py", "train_async.py")
]


@pytest.mark.parametrize(("framework", "script"), SOURCES)
def test_patch_is_idempotent_and_composes_with_existing_patches(
    framework, script, tmp_path
):
    import importlib

    work = tmp_path / script
    work.write_text(
        (Path(__file__).parent / "testdata" / framework / f"{script}.input").read_text()
    )
    reporter = importlib.import_module(
        f"modal_dojo.frameworks.{framework}.modal_helpers.patches.patch_rollout_status_reporting"
    )
    reporter._patch_file(work)
    patched = patch_source(work.read_text())
    assert patch_source(patched) == patched
    compile(patched, str(work), "exec")
    assert "_tg_report(" in patched


def test_unknown_checkpoint_layout_fails_closed():
    source = (Path(__file__).parent / "testdata/slime/train.py.input").read_text()
    with pytest.raises(ValueError, match="checkpoint boundary"):
        patch_source(source.replace("args.save_interval", "args.new_save_interval"))
    with pytest.raises(ValueError, match="cleanup"):
        patch_source(
            source.replace(
                "rollout_manager.dispose.remote()", "rollout_manager.unknown_cleanup()"
            )
        )


@pytest.mark.parametrize(("framework", "script"), SOURCES)
def test_patch_composes_with_launch_time_budget(framework, script):
    from modal_dojo.common.budget_stop_patch import patch_source as patch_budget

    source = (
        Path(__file__).parent / "testdata" / framework / f"{script}.input"
    ).read_text()
    patched = patch_source(patch_budget(source))
    compile(patched, "<budget-and-control>", "exec")
    assert "_md_budget_final(args, rollout_id)" in patched
    assert "_dojo_control" in patched


class Ref:
    """A tiny awaitable usable by both the Ray-get and await-style drivers."""

    def __init__(self, value=None):
        self.value = value

    def __await__(self):
        async def get():
            return self.value

        return get().__await__()


class Remote:
    def __init__(self, function):
        self.function = function

    def remote(self, *values, **kwargs):
        return Ref(self.function(*values, **kwargs))


def execute_loop(
    framework,
    script,
    *,
    on_update,
    fail_save=False,
    start=0,
    use_critic=False,
    update_interval=1,
):
    """Execute the real patched loop with CPU-only framework doubles."""
    events = []

    async def eager_task(coroutine):
        return Ref(await coroutine)

    def noop(*a, **kw):
        return Ref()

    rollout_manager = SimpleNamespace(
        generate=Remote(lambda i: events.append(("generate", i)) or i),
        save=Remote(lambda i: events.append(("save_data", i))),
        eval=Remote(lambda i: None),
        dispose=Remote(lambda: events.append(("dispose",))),
    )

    def train(i, data, **kw):
        assert data == i, "A target revision must not repeat or skip a training batch"
        events.append(("train", i))
        assert config.num_rollout == 50, "Control must preserve the scheduler horizon"
        on_update(i + 1)
        return Ref()

    def save(i, force_sync=False):
        events.append(("save", i, force_sync))
        if fail_save:
            raise RuntimeError("checkpoint write failed")
        return Ref()

    model = SimpleNamespace(
        train=train,
        async_train=train,
        save_model=save,
        update_weights=noop,
        clear_memory=noop,
        offload=noop,
        onload=noop,
        dispose=lambda: events.append(("dispose_model",)) or Ref(),
    )
    critic = SimpleNamespace(
        train=noop,
        async_train=noop,
        save_model=lambda i, force_sync=False: (
            events.append(("save_critic", i, force_sync)) or Ref()
        ),
        offload=noop,
        onload=noop,
        dispose=lambda: events.append(("dispose_model",)) or Ref(),
    )
    globals_ = {
        "_tg_report": noop,
        "eager_create_task": eager_task,
        "_tg_time_phase": lambda *a, **kw: nullcontext(),
        "launch_worker_manager": noop,
        "update_weights": noop,
        "create_rollout_components": lambda *a: Ref(
            (
                SimpleNamespace(
                    prepare_rollout=noop,
                    dispose=lambda: events.append(("dispose_inference",)) or Ref(),
                ),
                SimpleNamespace(
                    get=rollout_manager.generate,
                    save=rollout_manager.save,
                    dispose=rollout_manager.dispose,
                ),
                50,
            )
        ),
        "_tg_role": lambda *a, **kw: nullcontext(
            SimpleNamespace(phase=lambda *a: nullcontext())
        ),
        "_TgRecorder": lambda *a, **kw: nullcontext(
            SimpleNamespace(phase=lambda *a: nullcontext())
        ),
        "ray": SimpleNamespace(get=lambda x: x.value),
        "configure_logger": noop,
        "finish_tracking": noop,
        "init_tracking": noop,
        "create_placement_groups": lambda a: {"rollout": None},
        "create_rollout_manager": lambda *a: (rollout_manager, 50),
        "create_training_models": lambda *a: (
            Ref((model, critic)) if framework == "miles" else (model, critic)
        ),
        "should_run_periodic_action": lambda i, interval, epoch, total=None: (
            interval is not None and ((i + 1) % interval == 0 or i + 1 == total)
        ),
        "validate_async_off_policy_correction": noop,
        "MainProcessIdentity": noop,
        "maybe_start_periodic_pyspy_dump": noop,
        "maybe_start_mini_ft_controller": noop,
        "object_store": SimpleNamespace(init_instance=noop),
        "remove_rollout_data_refs": noop,
        "EvalDispatcher": lambda *a: SimpleNamespace(
            dispatch=noop, drain=lambda: events.append(("drain_eval",)) or Ref()
        ),
    }
    if script == "train_async.executor.py":
        original = (
            Path(__file__).parent / "testdata/miles" / f"{script}.input"
        ).read_text()
    elif ".executor." in script:
        from modal_dojo.frameworks.miles.modal_helpers.patches.patch_substep_timing import (
            _patch_executor_driver,
        )

        original = _patch_executor_driver(
            (Path(__file__).parent / "testdata/miles" / f"{script}.input").read_text(),
            Path("train_async.py" if "async" in script else "train.py"),
        )
    else:
        original = (
            Path(__file__).parent / "testdata" / framework / f"{script}.timing.output"
        ).read_text()
    tree = ast.parse(patch_source(original))
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "train"
    ]
    exec(compile(tree, "<framework-loop>", "exec"), globals_)
    config = args(
        start_rollout_id=start,
        load="/checkpoints/run-1" if start else None,
        use_critic=use_critic,
        update_weights_interval=update_interval,
    )
    result = globals_["train"](config)
    if framework == "miles":
        asyncio.run(result)
    return events


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
@pytest.mark.parametrize("use_critic", [False, True])
def test_real_loop_stops_at_30_saves_synchronously_and_disposes(
    store, framework, script, use_critic
):
    def update(step):
        if step == 3:
            control.request_stop("run-1", 30)

    events = execute_loop(framework, script, on_update=update, use_critic=use_critic)
    assert [event[1] for event in events if event[0] == "train"] == list(range(30))
    assert ("save", 29, True) in events
    if use_critic:
        assert ("save_critic", 29, True) in events
    assert events.index(("save", 29, True)) < events.index(("dispose",))
    # Async drivers may have generated step 31 speculatively, but never train it.
    assert not any(event[0] == "generate" and event[1] > 30 for event in events)
    assert store.state().phase == "stopped"
    assert store.state().completed_steps == 30


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
def test_real_loop_checkpoint_failure_never_reports_stopped(store, framework, script):
    def update(step):
        control.request_stop("run-1", 1)

    with pytest.raises(RuntimeError, match="checkpoint write failed"):
        execute_loop(framework, script, on_update=update, fail_save=True)
    assert store.state().phase == "stopping"


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
def test_real_loop_retry_at_target_does_not_generate_or_train(store, framework, script):
    control.TrainingController(args())
    control.request_stop("run-1", 30)
    events = execute_loop(
        framework,
        script,
        on_update=lambda i: pytest.fail("unexpected training"),
        start=30,
    )
    assert not any(e[0] in {"train", "generate", "save"} for e in events)
    assert ("dispose",) in events
    assert store.state().phase == "stopped"


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
def test_real_loop_without_request_completes_original_horizon(store, framework, script):
    events = execute_loop(framework, script, on_update=lambda i: None)
    assert len([e for e in events if e[0] == "train"]) == 50
    assert ("save", 49, True) in events
    assert store.state().phase == "completed"


def test_public_api_and_cli_report_submission_and_acknowledgment(
    store, fake_volume, capsys
):
    import json
    from modal_dojo.cli import main
    from modal_dojo.common.framework import Framework
    from modal_dojo.common.run import TrainingRun

    run = TrainingRun(training_run_id="run-1", framework=Framework.SLIME, config={})
    run.save()
    trainer = control.TrainingController(args())
    assert main(["run", "stop", "run-1", "--at-step", "30", "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "submitted"
    assert receipt["stop_step"] == 30
    assert run.control_status().request_status == "pending"
    trainer.check(3)
    assert main(["run", "control", "run-1", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["request_status"] == "acknowledged"
    assert status["observed"]["request"]["request_id"] == receipt["request_id"]
    assert run.stop_at(40).stop_step == 40


def test_cli_rejects_invalid_unknown_and_terminal_runs(store, fake_volume, capsys):
    from modal_dojo.cli import main
    from modal_dojo.common.framework import Framework
    from modal_dojo.common.run import TrainingRun, TrainingRunStatus

    run = TrainingRun(training_run_id="run-1", framework=Framework.SLIME, config={})
    run.save()
    assert main(["run", "stop", "run-1", "--at-step", "0", "--json"]) == 2
    assert main(["run", "stop", "missing", "--at-step", "30", "--json"]) == 3
    assert main(["run", "stop", "run-1", "--at-step", "30", "--json"]) == 2
    run.status = TrainingRunStatus.COMPLETED
    run.save()
    with pytest.raises(ValueError, match="completed"):
        run.stop_at(30)
    assert main(["run", "stop", "run-1", "--at-step", "30", "--json"]) == 2
    assert not MemoryStore.requests


@pytest.mark.parametrize("commit_fails", [False, True])
def test_launcher_persists_stop_reason_and_never_hides_commit_failure(
    store, fake_volume, commit_fails
):
    from unittest.mock import AsyncMock, Mock
    from modal_dojo.common.framework import Framework
    from modal_dojo.common.run import TrainingRun, set_checkpoint_location
    from modal_dojo.common.launcher_helpers import (
        complete_training_run,
        training_run_lifecycle,
    )

    trainer = control.TrainingController(args())
    control.request_stop("run-1", 30)
    trainer.check(30)
    trainer.checkpoint_saved()
    trainer.finish()
    run = TrainingRun(
        training_run_id="run-1",
        framework=Framework.SLIME,
        config={"metrics": {}},
        metadata={"run_control_attempt": "attempt-1"},
    )
    set_checkpoint_location(
        run,
        checkpoint_dir="/checkpoints/run-1",
        checkpoints_volume_name="outputs",
        checkpoints_mount_path="/checkpoints",
    )
    run.save()
    commit = AsyncMock(
        side_effect=RuntimeError("commit failed") if commit_fails else None
    )
    # A stale progress writer can replace metadata while the trainer saves.
    # Finalization must retain the trainer's authoritative checkpoint location.
    stale = TrainingRun.from_id("run-1")
    stale.metadata = {"framework_progress": {"current": 30}}
    stale.save()

    async def exercise():
        async with training_run_lifecycle(run):
            await complete_training_run(
                run,
                checkpoints_volume=Mock(commit=Mock(aio=commit)),
                app_name="test",
                model={"model_name": "test"},
                group_id=None,
            )

    if commit_fails:
        with pytest.raises(RuntimeError, match="commit failed"):
            asyncio.run(exercise())
    else:
        asyncio.run(exercise())
    saved = TrainingRun.from_id("run-1")
    expected = "failed" if commit_fails else "stopped"
    assert saved.status.value == expected
    assert saved.metadata["run_control"]["phase"] == expected
    assert saved.metadata["run_control"]["completed_steps"] == 30
    assert saved.checkpoint_dir == "/checkpoints/run-1"
    assert saved.metadata["run_control_attempt"] == "attempt-1"
    assert saved.metadata["framework_progress"]["current"] == 30
    if not commit_fails:
        assert saved.metadata["terminal_reason"] == "requested_stop_step"


@pytest.mark.parametrize(("framework", "script"), SOURCES)
def test_real_loop_target_extension_at_boundary_keeps_training_data(
    store, framework, script
):
    def update(step):
        if step == 3:
            control.request_stop("run-1", 10)
        if step == 10:
            control.request_stop("run-1", 40)

    events = execute_loop(framework, script, on_update=update)
    assert [e[1] for e in events if e[0] == "train"] == list(range(40))
    assert ("save", 39, True) in events
    assert store.state().completed_steps == 40


def test_control_store_keeps_accepted_target_after_live_entries_expire(
    fake_volume, monkeypatch
):
    class LiveDict(dict):
        def put(self, key, value):
            self[key] = copy.deepcopy(value)

    live = LiveDict()
    monkeypatch.setattr(control.modal.Dict, "from_name", lambda *a, **kw: live)
    storage = control.ControlStore("run-1")
    request = control.StopRequest(stop_step=30)
    storage.submit(request)
    state = control.ControlState(
        attempt_id="attempt-1",
        phase="running",
        original_steps=50,
        request=request,
    )
    storage.publish(state, durable=True)
    live.clear()
    recovered = control.control_status("run-1")
    assert recovered.observed.request == request
    assert recovered.requested == request
    assert recovered.request_status == "acknowledged"


def test_launcher_rejects_completion_from_another_attempt(store, fake_volume):
    from unittest.mock import Mock
    from modal_dojo.common.framework import Framework
    from modal_dojo.common.run import TrainingRun
    from modal_dojo.common.launcher_helpers import complete_training_run

    trainer = control.TrainingController(args())
    trainer.finish()
    run = TrainingRun(
        training_run_id="run-1",
        framework=Framework.SLIME,
        config={},
        metadata={"run_control_attempt": "new-attempt"},
    )
    with pytest.raises(RuntimeError, match="matching run-control completion"):
        asyncio.run(
            complete_training_run(
                run,
                checkpoints_volume=Mock(),
                app_name="test",
                model=None,
                group_id=None,
            )
        )


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
@pytest.mark.parametrize("update_interval", [1, 3])
@pytest.mark.parametrize("request_step", [3, 50])
def test_extension_beyond_original_horizon_trains_each_batch_once(
    store, framework, script, update_interval, request_step
):
    def update(step):
        if step == request_step:
            control.request_stop("run-1", 53)

    events = execute_loop(
        framework, script, on_update=update, update_interval=update_interval
    )
    assert [e[1] for e in events if e[0] == "train"] == list(range(53))
    assert ("save", 52, True) in events
    assert store.state().original_steps == 50
    assert store.state().completed_steps == 53
    assert store.state().phase == "stopped"


@pytest.mark.parametrize(
    ("framework", "script"),
    SOURCES + [("miles", "train.executor.py"), ("miles", "train_async.executor.py")],
)
def test_extension_can_be_shortened_after_original_end(store, framework, script):
    def update(step):
        if step == 3:
            control.request_stop("run-1", 80)
        if step == 52:
            control.request_stop("run-1", 55)

    events = execute_loop(framework, script, on_update=update)
    assert [e[1] for e in events if e[0] == "train"] == list(range(55))
    assert ("save", 54, True) in events


def test_natural_final_boundary_rejects_extension(store):
    trainer = control.TrainingController(args())
    trainer.check(50)
    with pytest.raises(ValueError, match="stopping"):
        control.request_stop("run-1", 80)
    # A client that read running just before the boundary can still submit;
    # the trainer must not claim to have applied it.
    store.submit(control.StopRequest(stop_step=80))
    trainer.finish()
    assert control.control_status("run-1").request_status == "not_applied"


def test_resume_at_original_end_without_control_store_skips_prefetch(monkeypatch):
    monkeypatch.delenv("MODAL_DOJO_TRAINING_RUN_ID", raising=False)
    trainer = control.TrainingController(args(start_rollout_id=50))
    assert trainer.finished
    assert not trainer.stopping
    assert list(trainer.iterations(50)) == []


def test_v1_drivers_allow_shortening_but_reject_extension(store):
    store.publish(
        control.ControlState(
            version=1, attempt_id="old", phase="running", original_steps=50
        )
    )
    control.request_stop("run-1", 30)
    with pytest.raises(ValueError, match="does not support lengthening"):
        control.request_stop("run-1", 80)


def test_launch_time_budget_remains_a_hard_bound(store, monkeypatch):
    monkeypatch.setenv("MODAL_DOJO_BUDGET", '{"max_seconds": 300}')
    trainer = control.TrainingController(args())
    assert trainer.state.max_steps == 50
    with pytest.raises(ValueError, match="Budget limit"):
        control.request_stop("run-1", 51)
    control.request_stop("run-1", 30)
    trainer.check(30)
    assert trainer.stopping


@pytest.mark.parametrize("start", [51, 55, 60])
def test_extended_retry_retains_schedule_and_target(store, start):
    from modal_dojo.common.launcher_helpers import resumed_recipe
    from modal_dojo.train_recipes.slime_recipe import Qwen3_0_6B_Recipe

    control.TrainingController(args())
    control.request_stop("run-1", 55)
    recipe = Qwen3_0_6B_Recipe(num_rollout=50)
    checkpoint = {
        "resume_from_iteration": start - 1,
        "resume_checkpoint_path": f"/checkpoints/run-1/iter_{start - 1:07d}",
    }
    with resumed_recipe(
        recipe, "/checkpoints/run-1", checkpoint, training_run_id="run-1"
    ):
        assert recipe.num_rollout == 50
        assert recipe.load == "/checkpoints/run-1"
    events = execute_loop("slime", "train.py", on_update=lambda step: None, start=start)
    assert [e[1] for e in events if e[0] == "train"] == list(range(start, 55))
    assert store.state().completed_steps == max(start, 55)
    assert store.state().phase == "stopped"


def test_acknowledged_extension_survives_read_outage(store):
    trainer = control.TrainingController(args())
    control.request_stop("run-1", 80)
    trainer.check(3)
    MemoryStore.fail_reads = True
    trainer.check(50)
    assert not trainer.finished
    trainer.check(80)
    assert trainer.stopping
