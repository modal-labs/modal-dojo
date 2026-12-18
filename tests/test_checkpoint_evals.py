"""``TrainConfig.eval``: a deployed Modal eval on the checkpoint saved every N steps."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import modal
import pytest

from modal_dojo.common import checkpoint_evals
from modal_dojo.common.checkpoint import Checkpoint, CheckpointType
from modal_dojo.common.checkpoint_evals import ModalEval, serve_checkpoint
from modal_dojo.common.deployment import CustomDeployment
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.framework import Framework
from modal_dojo.common import run as run_module
from modal_dojo.common.run import TrainingRun
from modal_dojo.train_recipes.slime_recipe.recipe import SlimeRecipe
from modal_dojo.utils.metadata import MetadataStore, vol_get, vol_put


def _checkpoint(iteration: int) -> Checkpoint:
    return Checkpoint(
        checkpoint_type=CheckpointType.lora,
        name=f"iter_{iteration:07d}",
        path=f"/checkpoints/run/iter_{iteration:07d}/adapter",
        timestamp=0.0,
        checkpoints_volume_name="checkpoints",
    )


class _Dict(dict):
    """modal.Dict's put(skip_if_exists=True): claims a key only when it's free."""

    def put(self, key, value, *, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


class _Run:
    """A training run that saves one more of ``saves`` each time its checkpoints are listed, then ends."""

    training_run_id = "run-1"
    image_id = ""

    def __init__(self, saves: list[int]) -> None:
        self.saves = saves
        self.saved: list[int] = []
        self.metadata: dict = {}
        self.writes: list[dict] = []

    def done(self) -> bool:
        return len(self.saved) == len(self.saves)

    def checkpoints(self) -> list[Checkpoint]:
        if len(self.saved) < len(self.saves):
            self.saved.append(self.saves[len(self.saved)])
        return [_checkpoint(iteration) for iteration in self.saved]

    def save(self) -> None:
        self.writes.append(dict(self.metadata))


class _Deployment(CustomDeployment):
    def wait_until_ready(self, timeout: int = 0) -> None:
        pass


_RECIPE_SETTINGS = {
    "save_interval",
    "num_rollout",
    "num_epoch",
    "load",
    "start_rollout_id",
    "extra_config",
}


def _train_config(**settings) -> SimpleNamespace:
    eval_settings = {"eval_id": "el-1", "every_n_steps": 40, "unauthenticated": True}
    recipe = {"save_interval": 20, "num_rollout": 100}
    for name in _RECIPE_SETTINGS & settings.keys():
        recipe[name] = settings.pop(name)
    return SimpleNamespace(
        model="base",
        recipe=SlimeRecipe(**recipe),
        eval=ModalEval(**{**eval_settings, **settings}),
    )


@pytest.fixture
def serving(monkeypatch) -> _Dict:
    serving = _Dict()
    monkeypatch.setattr(
        modal.Dict, "from_name", staticmethod(lambda name, **kwargs: serving)
    )
    monkeypatch.setattr(checkpoint_evals.time, "sleep", lambda seconds: None)
    return serving


@pytest.fixture
def dashboard(monkeypatch) -> str:
    """Where Modal's dashboard shows the launch environment's eval runs."""
    dashboard = "https://modal.com/evaluations/acme/main"
    monkeypatch.setattr(checkpoint_evals, "_runs_dashboard", lambda: dashboard)
    return dashboard


@pytest.fixture
def run(monkeypatch) -> _Run:
    run = _Run([19, 39, 59, 79])
    monkeypatch.setattr(TrainingRun, "from_id", classmethod(lambda cls, run_id: run))
    return run


class _Target:
    """modal_evals.CustomTarget."""

    def __init__(self, **fields) -> None:
        self.fields = fields

    def model_dump(self, mode: str) -> dict:
        return {"kind": "custom", **self.fields}


@pytest.fixture
def evals(monkeypatch) -> SimpleNamespace:
    """Modal Evals, with a deployed eval ``el-1`` that records the runs submitted to it."""
    sdk = SimpleNamespace(target_param=None, looked_up=[], submitted=[], failing=set())

    class _Release:
        release_id = "el-1"

        def __call__(self, *, source):
            return SimpleNamespace(release_id="el-1", source=source)

    def release(eval_id):
        sdk.looked_up.append(eval_id)
        return _Release()

    def spawn(release, **request):
        if request["name"] in sdk.failing:
            raise RuntimeError("Modal Evals is unavailable")
        sdk.submitted.append({"source": release.source, **request})
        return SimpleNamespace(job_id=f"jb-{len(sdk.submitted)}")

    monkeypatch.setattr(checkpoint_evals, "_release", release)
    monkeypatch.setattr(
        checkpoint_evals, "_target_param", lambda release: sdk.target_param
    )
    monkeypatch.setattr(checkpoint_evals, "_spawn", spawn)
    monkeypatch.setattr(
        checkpoint_evals,
        "_modal_evals",
        lambda: SimpleNamespace(CustomTarget=_Target, SecretKey=dict),
    )
    return sdk


def test_checkpoint_names_count_steps_from_zero():
    assert checkpoint_evals.checkpoint_name(40) == "iter_0000039"


def test_launch_records_how_to_evaluate_and_submits_nothing(
    serving, run, dashboard, evals, capsys
):
    config = _train_config(solver_params={"step": "{step}"}, source={"n": 2})

    checkpoint_evals.start(config, "run-1")

    assert evals.submitted == [] and run.writes == []
    assert serving["run-1"] == {
        "model": "base",
        "recipe": None,
        "unauthenticated": True,
        "api_key_secret": None,
        "eval": {
            "release_id": "el-1",
            "target_param": None,
            "every_n_steps": 40,
            "after_step": 0,
            "solver_params": {"step": "{step}"},
            "scorer_params": None,
            "source": {"n": 2},
            "dashboard": dashboard,
        },
    }
    assert "submitted once it's saved" in capsys.readouterr().out


def test_each_due_checkpoint_is_submitted_once_it_is_saved(
    fake_volume, serving, run, dashboard, evals
):
    config = _train_config(
        solver_params={"run": "{training_run_id}", "step": "{step}", "raw": "{{}}"},
        source={"checkpoint": "{checkpoint}"},
    )
    checkpoint_evals.start(config, "run-1")

    # The run saves one more checkpoint between each two calls: steps 20, 40, 60, then 80.
    for _ in range(4):
        checkpoint_evals.submit_due("run-1")
    checkpoint_evals.submit_due("run-1")

    assert [
        (r["name"], r["idempotency_key"], r["solver_params"], r["source"])
        for r in evals.submitted
    ] == [
        (
            "run-1 step 40",
            "run-1-step-40",
            {"run": "run-1", "step": "40", "raw": "{}"},
            {"checkpoint": "iter_0000039"},
        ),
        (
            "run-1 step 80",
            "run-1-step-80",
            {"run": "run-1", "step": "80", "raw": "{}"},
            {"checkpoint": "iter_0000079"},
        ),
    ]
    # Its solver serves the checkpoint itself, which starts as soon as the run does.
    assert {r["readiness_timeout_seconds"] for r in evals.submitted} == {None}
    saved = checkpoint_evals.saved_results("run-1")
    assert checkpoint_evals.with_saved_results([], saved) == [
        {
            "checkpoint": "iter_0000039",
            "step": 40,
            "eval_id": "el-1",
            "job_id": "jb-1",
            # Each run links to its page in Modal's dashboard.
            "url": f"{dashboard}/jb-1",
        },
        {
            "checkpoint": "iter_0000079",
            "step": 80,
            "eval_id": "el-1",
            "job_id": "jb-2",
            "url": f"{dashboard}/jb-2",
        },
    ]
    # The release is pinned when the run launches.
    assert evals.looked_up == ["el-1", "el-1", "el-1"]


def test_a_checkpoint_that_fails_to_submit_is_tried_again(
    fake_volume, serving, run, dashboard, evals, capsys
):
    run.saves = [39]
    checkpoint_evals.start(_train_config(), "run-1")
    evals.failing = {"run-1 step 40"}

    checkpoint_evals.submit_due("run-1")
    assert "will be retried: RuntimeError: Modal Evals is unavailable" in (
        capsys.readouterr().out
    )
    assert checkpoint_evals.saved_results("run-1") == {"failures": {"40": 1}}

    evals.failing = set()
    checkpoint_evals.submit_due("run-1")
    assert [r["name"] for r in evals.submitted] == ["run-1 step 40"]
    assert list(checkpoint_evals.saved_results("run-1")["submitted"]) == ["40"]


def test_a_checkpoint_that_keeps_failing_to_submit_is_left_out(
    fake_volume, serving, run, dashboard, evals, capsys
):
    # Say its server can't be deployed: each attempt costs a conversion.
    run.saves = [39]
    checkpoint_evals.start(_train_config(), "run-1")
    evals.failing = {"run-1 step 40"}

    for _ in range(checkpoint_evals.SUBMIT_ATTEMPTS + 2):
        checkpoint_evals.submit_due("run-1")

    out = capsys.readouterr().out
    assert out.count("wasn't submitted") == checkpoint_evals.SUBMIT_ATTEMPTS
    assert (
        f"after {checkpoint_evals.SUBMIT_ATTEMPTS} attempts, and won't be retried"
        in out
    )
    assert checkpoint_evals.saved_results("run-1")["failures"] == {
        "40": checkpoint_evals.SUBMIT_ATTEMPTS
    }


def test_only_checkpoints_after_the_run_s_start_are_evaluated(
    fake_volume, serving, run, dashboard, evals
):
    # A run that continues from another's checkpoints lists them too.
    checkpoint_evals.start(_train_config(start_rollout_id=50), "run-1")

    for _ in range(4):
        checkpoint_evals.submit_due("run-1")

    assert [r["name"] for r in evals.submitted] == ["run-1 step 80"]


def test_a_run_launched_by_an_older_dojo_is_left_alone(fake_volume, serving, run):
    # It submitted every due step when it launched.
    serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": True}

    checkpoint_evals.submit_due("run-1")
    checkpoint_evals.submit_due("run-2")

    assert run.saved == []


def test_an_eval_that_takes_a_target_is_given_the_checkpoint_s_server(
    monkeypatch, fake_volume, serving, run, dashboard, evals
):
    evals.target_param = "inference_target"
    run.saves = [39]
    launched = []

    def launch(model, checkpoint, **settings):
        launched.append((model, checkpoint.name, settings))
        return _Deployment.model_construct(
            app_name=settings["app_name"],
            url="https://served.modal.run/",
            served_model_name="base-model",
            adapter_name=checkpoint.name,
        )

    monkeypatch.setattr(CustomDeployment, "launch", launch)
    checkpoint_evals.start(
        _train_config(unauthenticated=False, api_key_secret="eval-key"), "run-1"
    )

    checkpoint_evals.submit_due("run-1")

    [(model, checkpoint, settings)] = launched
    assert (model, checkpoint) == ("base", "iter_0000039")
    assert {key: settings[key] for key in settings if key != "recipe"} == {
        "app_name": "eval-run-1-40",
        # The server checks the key itself, so Modal's proxy lets requests through.
        "unauthenticated": True,
        "adapter_by_default": True,
        "api_key_secret": "eval-key",
    }
    [submitted] = evals.submitted
    assert submitted["solver_params"]["inference_target"] == {
        "kind": "custom",
        "base_url": "https://served.modal.run/v1",
        # The server applies the adapter to requests for the base model's name.
        "model": "base-model",
        "api_key": {"secret_name": "eval-key", "key": "DOJO_API_KEY"},
    }
    # The server starts cold once the run is submitted.
    assert submitted["readiness_timeout_seconds"] == 60 * 60


def test_a_solver_waits_for_its_checkpoint_and_the_run_s_cases_share_its_server(
    monkeypatch, serving, run
):
    run.saves = [19, 39]
    serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": True}
    launched = []

    def launch(model, checkpoint, **settings):
        launched.append(
            (model, checkpoint.name, settings["app_name"], settings["unauthenticated"])
        )
        return _Deployment.model_construct(
            app_name=settings["app_name"],
            url="https://served.modal.run",
            recipe=settings["recipe"],
        )

    monkeypatch.setattr(CustomDeployment, "launch", launch)

    first = serve_checkpoint("run-1", 40)
    second = serve_checkpoint("run-1", 40)

    # The first case waited until step 40's checkpoint was saved and served it; the second used its server.
    assert run.saved == [19, 39]
    assert launched == [("base", "iter_0000039", "eval-run-1-40", True)]
    assert second.url == first.url == "https://served.modal.run"


@pytest.mark.parametrize("launched_by", ["this Dojo", "an older Dojo"])
def test_a_private_eval_s_servers_stay_behind_proxy_auth(
    monkeypatch, serving, run, dashboard, evals, launched_by
):
    # A solver that serves its checkpoint, on a run launched with neither unauthenticated
    # nor api_key_secret, by this Dojo or one from before evals were submitted on save.
    if launched_by == "this Dojo":
        checkpoint_evals.start(_train_config(unauthenticated=False), "run-1")
    else:
        serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": False}
    launched = []

    def launch(model, checkpoint, **settings):
        launched.append(settings)
        return _Deployment.model_construct(
            app_name=settings["app_name"], recipe=settings["recipe"]
        )

    monkeypatch.setattr(CustomDeployment, "launch", launch)

    serve_checkpoint("run-1", 40)

    assert launched[0]["unauthenticated"] is False
    assert launched[0]["api_key_secret"] is None
    assert launched[0]["adapter_by_default"] is True


def test_a_checkpoint_the_run_never_saves_fails_its_run(serving, run):
    run.saves = [19, 39]
    serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": True}

    with pytest.raises(
        RuntimeError, match="ended without saving the checkpoint of step 80"
    ):
        serve_checkpoint("run-1", 80)
    assert "run-1/80" not in serving
    # A run launched without TrainConfig.eval has nothing to serve.
    with pytest.raises(RuntimeError, match="launched with TrainConfig"):
        serve_checkpoint("run-2", 40)


def test_a_case_whose_server_fails_frees_its_claim_and_a_lost_claim_is_taken_over(
    monkeypatch, serving, run
):
    serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": True}

    def fail(model, checkpoint, **settings):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(CustomDeployment, "launch", fail)
    with pytest.raises(RuntimeError, match="conversion failed"):
        serve_checkpoint("run-1", 40)
    assert "run-1/40" not in serving

    monkeypatch.setattr(
        CustomDeployment,
        "launch",
        lambda model, checkpoint, **settings: _Deployment.model_construct(
            app_name="eval-run-1-40", recipe=settings["recipe"]
        ),
    )
    # A case that claimed the server long ago and never recorded it.
    serving["run-1/40"] = {"claimed_at": 0.0}
    assert serve_checkpoint("run-1", 40).app_name == "eval-run-1-40"


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"save_interval": None}, "saves one only when training ends"),
        ({"save_interval": 30}, "isn't a multiple of recipe.save_interval=30"),
        (
            {"num_rollout": 30},
            "no step between the run's start, step 0, and its end, step 30",
        ),
        # The framework takes extra_config's values over the fields'.
        (
            {"extra_config": {"save_interval": 30}},
            "isn't a multiple of recipe.save_interval=30",
        ),
        ({"extra_config": {"num_rollout": 30}}, "its end, step 30"),
        # Training saves only the steps after the one it starts from.
        ({"start_rollout_id": 90}, "the run's start, step 90, and its end, step 100"),
        ({"recipe": SimpleNamespace(min_containers=1)}, "min_containers=0"),
        (
            {"solver_params": {"endpoint": "{endpoint_url}"}},
            "can't fill in '{endpoint_url}'",
        ),
        (
            {"api_key_secret": "eval-key"},
            "sets both api_key_secret and unauthenticated",
        ),
    ],
)
def test_launch_refuses_a_setting_that_could_never_evaluate(settings, message):
    with pytest.raises(DojoConfigError, match=message):
        checkpoint_evals.validate(_train_config(**settings))


@pytest.mark.parametrize(
    ("target_param", "settings", "message"),
    [
        # Its target can't send Modal proxy credentials.
        ("inference_target", {"unauthenticated": False}, "Set api_key_secret"),
        (
            "inference_target",
            {"solver_params": {"inference_target": {"kind": "modal"}}},
            r"sets solver_params\['inference_target'\]",
        ),
        # serve_checkpoint can't use an API key: its solver would have to send it.
        (
            None,
            {"unauthenticated": False, "api_key_secret": "eval-key"},
            "takes no inference target",
        ),
    ],
)
def test_launch_refuses_a_setting_the_eval_can_t_use(
    evals, target_param, settings, message
):
    evals.target_param = target_param

    with pytest.raises(DojoConfigError, match=message):
        checkpoint_evals.validate(_train_config(**settings))


def test_launch_checks_the_api_key_secret_exists(monkeypatch, evals):
    evals.target_param = "inference_target"
    hydrated = []

    class FakeSecret:
        def __init__(self, name, required_keys):
            self.name = name
            hydrated.append((name, required_keys))

        def hydrate(self):
            if self.name == "missing":
                raise modal.exception.NotFoundError("Secret 'missing' not found")

    monkeypatch.setattr(modal.Secret, "from_name", FakeSecret)
    config = _train_config(unauthenticated=False, api_key_secret="eval-key")

    checkpoint_evals.validate(config)
    assert hydrated == [("eval-key", ["DOJO_API_KEY"])]
    with pytest.raises(DojoConfigError, match="modal secret create missing"):
        checkpoint_evals.validate(
            _train_config(unauthenticated=False, api_key_secret="missing")
        )


def test_launch_takes_a_run_of_any_length(evals):
    # Each checkpoint is submitted once saved, so the run's length needn't be known.
    checkpoint_evals.validate(_train_config(num_epoch=2))
    checkpoint_evals.validate(_train_config(load="/checkpoints/run-0"))


def test_launch_looks_the_eval_up_before_training_starts(evals):
    checkpoint_evals.validate(
        _train_config(solver_params={"step": "{step}", "raw": "{{}}"})
    )

    assert evals.looked_up == ["el-1"]


def test_an_eval_is_looked_up_by_release_id_or_name(monkeypatch):
    found = []
    sdk = SimpleNamespace(
        Eval=SimpleNamespace(
            from_id=lambda release_id: found.append(("id", release_id)),
            from_name=lambda name: found.append(("name", name)),
        )
    )
    monkeypatch.setattr(checkpoint_evals, "_modal_evals", lambda: sdk)

    checkpoint_evals._release("el-1")
    checkpoint_evals._release("harbor")

    assert found == [("id", "el-1"), ("name", "harbor")]


def test_launch_needs_the_eval_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal_evals", None)
    with pytest.raises(DojoConfigError, match="Contact us to get access"):
        checkpoint_evals.validate(_train_config())


def test_evaluations_read_each_run_s_status_and_cards(monkeypatch):
    def cli(command, **options):
        assert command[1:-1] == ["-m", "modal_evals.cli", "job"]
        if command[-1] == "jb-2":
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="job not found"
            )
        return subprocess.CompletedProcess(
            command,
            0,
            stdout='{"status": "succeeded", "cards": {"score": 0.5}}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", cli)
    records = [{"step": 40, "job_id": "jb-1"}, {"step": 80, "job_id": "jb-2"}]

    read = checkpoint_evals.current(records)

    assert read[0] == {
        "step": 40,
        "job_id": "jb-1",
        "status": "succeeded",
        "cards": {"score": 0.5},
    }
    assert read[1]["status"] == "unknown" and "job not found" in read[1]["error"]


def test_evaluations_save_what_they_read_for_the_dashboard(fake_volume, monkeypatch):
    TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config={},
        metadata={
            checkpoint_evals.METADATA_KEY: [
                {"step": 40, "job_id": "jb-1"},
                {"step": 80, "job_id": "jb-2"},
            ]
        },
    ).save()
    vol_put(
        MetadataStore.CHECKPOINT_EVAL_RESULTS,
        "run",
        {"jobs": {"jb-2": {"status": "running", "cards": {}}}},
    )

    def cli(command, **options):
        if command[-1] == "jb-2":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="busy")
        return subprocess.CompletedProcess(
            command,
            0,
            stdout='{"status": "succeeded", "cards": {"score": {"value": 0.5}}}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", cli)

    TrainingRun.from_id("run").evaluations()

    # A job that can't be read keeps what was last saved for it.
    assert vol_get(MetadataStore.CHECKPOINT_EVAL_RESULTS, "run") == {
        "jobs": {
            "jb-1": {"status": "succeeded", "cards": {"score": {"value": 0.5}}},
            "jb-2": {"status": "running", "cards": {}},
        }
    }


def test_evaluations_submit_the_checkpoints_saved_since_and_read_them(
    fake_volume, monkeypatch
):
    TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}},
    ).save()

    def submit_due(training_run_id):
        saved = checkpoint_evals.saved_results(training_run_id)
        vol_put(
            MetadataStore.CHECKPOINT_EVAL_RESULTS,
            training_run_id,
            {**saved, "submitted": {"40": {"step": 40, "job_id": "jb-1"}}},
        )

    monkeypatch.setattr(checkpoint_evals, "submit_due", submit_due)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **options: subprocess.CompletedProcess(
            command, 0, stdout='{"status": "running", "cards": {}}', stderr=""
        ),
    )

    read = TrainingRun.from_id("run").evaluations()

    assert read == [{"step": 40, "job_id": "jb-1", "status": "running", "cards": {}}]
    # Saving what's read keeps the record of what was submitted.
    assert vol_get(MetadataStore.CHECKPOINT_EVAL_RESULTS, "run") == {
        "submitted": {"40": {"step": 40, "job_id": "jb-1"}},
        "jobs": {"jb-1": {"status": "running", "cards": {}}},
    }


class _Clock:
    """``time`` for TrainingRun, where waiting takes no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(run_module, "time", clock)
    return clock


class _Call:
    """A training call that finishes after ``polls`` waits time out."""

    def __init__(self, polls: int, clock: _Clock | None = None) -> None:
        self.polls = polls
        self.clock = clock
        self.timeouts: list[float | None] = []

    def get(self, timeout=None):
        self.timeouts.append(timeout)
        if len(self.timeouts) <= self.polls:
            if self.clock is not None and timeout is not None:
                self.clock.sleep(timeout)
            raise TimeoutError()
        return {}


@pytest.mark.parametrize(("config", "submits"), [({}, 0), (None, 3)])
def test_waiting_on_a_run_submits_its_evals_as_checkpoints_are_saved(
    fake_volume, monkeypatch, clock, config, submits
):
    if config is None:
        config = {"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}}
    run = TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config=config,
    )
    run.save()
    run._function_call = _Call(polls=2 if submits else 0, clock=clock)
    submitted = []
    monkeypatch.setattr(checkpoint_evals, "submit_due", submitted.append)

    run.wait()

    # Once after each minute training is still running, and once when it ends.
    assert submitted == ["run"] * submits
    if submits:
        assert run._function_call.timeouts == [60.0] * 3
    else:
        assert run._function_call.timeouts == [None]


def test_waiting_with_a_timeout_still_times_out(fake_volume, monkeypatch, clock):
    run = TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}},
    )
    run._function_call = _Call(polls=10**9, clock=clock)
    submitted = []
    monkeypatch.setattr(checkpoint_evals, "submit_due", submitted.append)

    with pytest.raises(TimeoutError, match="Timed out after 600s"):
        run.wait(timeout=600)
    # It polled every minute until the time was up, then checked once more.
    assert run._function_call.timeouts == [60.0] * 10 + [0.0]
    # After each poll, and for the checkpoints saved in the last one.
    assert len(submitted) == 11


def test_a_timeout_the_training_call_raises_ends_the_wait(fake_volume, monkeypatch):
    class _TimedOut:
        def get(self, timeout=None):
            raise TimeoutError("the rollout timed out")

    run = TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}},
    )
    run.save()
    run._function_call = _TimedOut()
    monkeypatch.setattr(checkpoint_evals, "submit_due", lambda run_id: None)

    with pytest.raises(TimeoutError, match="the rollout timed out"):
        run.wait()


def test_waiting_on_a_group_submits_each_run_s_evals(fake_volume, monkeypatch):
    runs = [
        TrainingRun(
            training_run_id=run_id,
            modal_app_id=f"ap-{run_id}",
            framework=Framework.SLIME,
            config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}},
        )
        for run_id in ("run-a", "run-b")
    ]
    for run in runs:
        run.save()
        run._function_call = _Call(polls=0)
    submitted = []
    monkeypatch.setattr(checkpoint_evals, "submit_due", submitted.append)
    monkeypatch.setattr(TrainingRun, "close", lambda self: None)

    TrainingRun.wait_all(runs, poll_interval=0)

    assert submitted == ["run-a", "run-b"]


def test_a_failure_to_submit_never_stops_waiting(
    fake_volume, monkeypatch, clock, capsys
):
    run = TrainingRun(
        training_run_id="run",
        modal_app_id="ap-run",
        framework=Framework.SLIME,
        config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 40}},
    )
    run.save()
    run._function_call = _Call(polls=1, clock=clock)

    def submit_due(run_id):
        raise RuntimeError("Modal Evals is unavailable")

    monkeypatch.setattr(checkpoint_evals, "submit_due", submit_due)

    run.wait()

    assert "couldn't submit the checkpoint evals: Modal Evals is unavailable" in (
        capsys.readouterr().out
    )


def test_saved_results_join_their_records_by_job():
    records = [{"step": 40, "job_id": "jb-1"}, {"step": 80, "job_id": "jb-2"}, "x"]
    saved = {"jobs": {"jb-1": {"status": "succeeded", "cards": {}}, "jb-2": "x"}}

    assert checkpoint_evals.with_saved_results(records, saved) == [
        {"step": 40, "job_id": "jb-1", "status": "succeeded", "cards": {}},
        {"step": 80, "job_id": "jb-2"},
        "x",
    ]
    assert checkpoint_evals.with_saved_results(records, None) == records
    assert checkpoint_evals.with_saved_results(records, {"jobs": []}) == records


def test_saved_results_add_the_runs_submitted_as_checkpoints_were_saved():
    saved = {
        "submitted": {
            "80": {"step": 80, "job_id": "jb-2"},
            "40": {"step": 40, "job_id": "jb-1"},
        },
        "jobs": {"jb-2": {"status": "running", "cards": {}}},
    }

    assert checkpoint_evals.with_saved_results([], saved) == [
        {"step": 40, "job_id": "jb-1"},
        {"step": 80, "job_id": "jb-2", "status": "running", "cards": {}},
    ]


def test_the_training_container_keeps_the_launcher_s_eval_flag(
    fake_volume, monkeypatch
):
    # A run reloaded by id, after the container records its own config, still submits evals.
    import asyncio

    from modal_dojo.common import launcher_helpers

    monkeypatch.setattr(launcher_helpers, "serialize_recipe_params", lambda *a, **k: {})
    flag = {"eval_id": "el-1", "every_n_steps": 20}
    TrainingRun(
        training_run_id="run-flag",
        modal_app_id="ap-1",
        framework=Framework.SLIME,
        config={"modal_eval": flag},
    ).save()

    asyncio.run(
        launcher_helpers.init_training_run_record(
            training_run_id="run-flag",
            modal_app_id="ap-1",
            modal_app_url="",
            framework=Framework.SLIME,
            initializing_status=None,
            recipe=SimpleNamespace(metrics=None, lr=1e-6, global_batch_size=8),
            model=None,
            dataset=None,
            eval_dataset=None,
            dataset_path="",
            eval_dataset_path=None,
            metric_entity="",
            framework_status_token="token",
            checkpoint_dir="/checkpoints/run-flag",
            checkpoints_volume_name="checkpoints",
            checkpoints_mount_path="/checkpoints",
        )
    )

    reloaded = TrainingRun.from_id("run-flag")
    assert reloaded.config["modal_eval"] == flag
    assert reloaded._has_checkpoint_evals()


def test_waiting_with_no_time_left_returns_a_finished_run_s_result(
    fake_volume, monkeypatch
):
    run = TrainingRun(
        training_run_id="run-done",
        modal_app_id="ap-1",
        framework=Framework.SLIME,
        config={"modal_eval": {"eval_id": "el-1", "every_n_steps": 1}},
    )
    monkeypatch.setattr(run, "_submit_due_evals", lambda: None)
    run._function_call = SimpleNamespace(get=lambda timeout: "result")

    assert run._await_result(0) == "result"


def test_a_run_whose_settings_expired_warns_once(monkeypatch, capsys):
    monkeypatch.setattr(checkpoint_evals, "_settings", lambda run_id: None)
    monkeypatch.setattr(checkpoint_evals, "_warned_no_settings", set())

    checkpoint_evals.submit_due("run-old")
    checkpoint_evals.submit_due("run-old")

    assert capsys.readouterr().out.count("will not be evaluated") == 1


def test_an_sdk_from_before_inference_targets_serves_evals_from_their_solver(
    monkeypatch,
):
    monkeypatch.setitem(sys.modules, "modal_evals.targets", None)

    assert checkpoint_evals._target_param(SimpleNamespace(release_id="el-1")) is None
