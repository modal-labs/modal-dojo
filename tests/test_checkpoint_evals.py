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
from modal_dojo.common.run import TrainingRun
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe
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
        recipe=MilesRecipe(**recipe),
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
    run = _Run([19, 39])
    monkeypatch.setattr(TrainingRun, "from_id", classmethod(lambda cls, run_id: run))
    return run


def test_checkpoint_names_count_steps_from_zero():
    assert checkpoint_evals.checkpoint_name(40) == "iter_0000039"


def test_launch_submits_a_run_per_due_checkpoint_as_the_launcher(
    monkeypatch, serving, run, dashboard
):
    submitted = []

    class _Release:
        def __call__(self, *, source):
            self.source = source
            return self

        @property
        def run(self):
            def spawn(**request):
                submitted.append({"source": self.source, **request})
                return SimpleNamespace(job_id=f"jb-{len(submitted)}")

            return SimpleNamespace(spawn=spawn)

    monkeypatch.setattr(checkpoint_evals, "_release", lambda config: _Release())
    config = _train_config(
        solver_params={"run": "{training_run_id}", "step": "{step}", "raw": "{{}}"},
        source={"checkpoint": "{checkpoint}"},
    )

    checkpoint_evals.start(config, "run-1")

    # One run per due step, before any checkpoint exists, each filled in with its checkpoint.
    assert [
        (r["name"], r["idempotency_key"], r["solver_params"], r["source"])
        for r in submitted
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
    assert run.saved == []
    assert run.metadata[checkpoint_evals.METADATA_KEY] == [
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
    # In one write, so no handle on the run ever loads part of the list and writes it back over the rest.
    assert len(run.writes) == 1
    # What the solvers serve each checkpoint with.
    assert serving["run-1"] == {
        "model": "base",
        "recipe": None,
        "unauthenticated": True,
    }


def test_a_launch_that_fails_partway_records_the_runs_it_submitted(
    monkeypatch, serving, run, dashboard
):
    class _Release:
        def __call__(self, *, source):
            return self

        @property
        def run(self):
            def spawn(**request):
                if request["name"].endswith("step 80"):
                    raise RuntimeError("Modal Evals is unavailable")
                return SimpleNamespace(job_id="jb-1")

            return SimpleNamespace(spawn=spawn)

    monkeypatch.setattr(checkpoint_evals, "_release", lambda config: _Release())

    with pytest.raises(RuntimeError, match="unavailable"):
        checkpoint_evals.start(_train_config(), "run-1")

    # Step 40's run exists, so the training run shows it.
    assert run.metadata[checkpoint_evals.METADATA_KEY] == [
        {
            "checkpoint": "iter_0000039",
            "step": 40,
            "eval_id": "el-1",
            "job_id": "jb-1",
            "url": f"{dashboard}/jb-1",
        }
    ]


def test_a_solver_waits_for_its_checkpoint_and_the_run_s_cases_share_its_server(
    monkeypatch, serving, run
):
    serving["run-1"] = {"model": "base", "recipe": None, "unauthenticated": True}
    launched = []

    def launch(model, checkpoint, **settings):
        launched.append(
            (model, checkpoint.name, settings["app_name"], settings["unauthenticated"])
        )
        return _Deployment.model_construct(
            app_name=settings["app_name"], url="https://served.modal.run"
        )

    monkeypatch.setattr(CustomDeployment, "launch", launch)

    first = serve_checkpoint("run-1", 40)
    second = serve_checkpoint("run-1", 40)

    # The first case waited until step 40's checkpoint was saved and served it; the second used its server.
    assert run.saved == [19, 39]
    assert launched == [("base", "iter_0000039", "eval-run-1-40", True)]
    assert second.url == first.url == "https://served.modal.run"


def test_a_checkpoint_the_run_never_saves_fails_its_run(serving, run):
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
            app_name="eval-run-1-40"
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
        ({"num_epoch": 2}, "set recipe.num_rollout rather than num_epoch"),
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
        ({"load": "/checkpoints/run-0"}, "Set recipe.start_rollout_id"),
        ({"recipe": SimpleNamespace(min_containers=1)}, "min_containers=0"),
        (
            {"solver_params": {"endpoint": "{endpoint_url}"}},
            "can't fill in '{endpoint_url}'",
        ),
    ],
)
def test_launch_refuses_a_setting_that_could_never_evaluate(settings, message):
    with pytest.raises(DojoConfigError, match=message):
        checkpoint_evals.validate(_train_config(**settings))


@pytest.mark.parametrize(
    ("settings", "steps"),
    [
        ({}, [40, 80]),
        # The framework takes extra_config's values over the fields'.
        ({"extra_config": {"num_rollout": 200}}, [40, 80, 120, 160, 200]),
        ({"save_interval": None, "extra_config": {"save_interval": 20}}, [40, 80]),
        # A run that starts after step 40 never saves it.
        ({"start_rollout_id": 50}, [80]),
        ({"load": "/checkpoints/run-0", "start_rollout_id": 0}, [40, 80]),
    ],
)
def test_launch_submits_the_steps_training_saves(
    monkeypatch, serving, run, dashboard, settings, steps
):
    submitted = []

    class _Release:
        def __call__(self, *, source):
            return self

        @property
        def run(self):
            def spawn(**request):
                submitted.append(request["name"])
                return SimpleNamespace(job_id=f"jb-{len(submitted)}")

            return SimpleNamespace(spawn=spawn)

    monkeypatch.setattr(checkpoint_evals, "_release", lambda config: _Release())
    config = _train_config(**settings)

    checkpoint_evals.validate(config)
    checkpoint_evals.start(config, "run-1")

    assert submitted == [f"run-1 step {step}" for step in steps]


def test_launch_looks_the_eval_up_before_training_starts(monkeypatch):
    looked_up = []
    monkeypatch.setattr(
        checkpoint_evals, "_release", lambda config: looked_up.append(config.eval_id)
    )

    checkpoint_evals.validate(
        _train_config(solver_params={"step": "{step}", "raw": "{{}}"})
    )

    assert looked_up == ["el-1"]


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
        framework=Framework.MILES,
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
