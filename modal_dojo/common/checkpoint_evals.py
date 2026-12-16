"""Run a deployed Modal eval on a training run's checkpoints, every N steps.

Launching submits one run of the eval per due step, as whoever launches the run.
Each run's solver calls ``serve_checkpoint``, which waits until the run saves
that checkpoint and serves it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import modal
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

from modal_dojo._api_reference import exclude_from_api_reference
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.torch_dist_checkpoint import parse_torch_dist_iteration
from modal_dojo.utils.metadata import MetadataStore, vol_get, vol_put

if TYPE_CHECKING:
    from collections.abc import Callable

    from modal_dojo.common.checkpoint import Checkpoint
    from modal_dojo.common.deployment import CustomDeployment
    from modal_dojo.common.run import TrainingRun
    from modal_dojo.common.train import TrainConfig

METADATA_KEY = "modal_evals"
# Each run's serving settings, and each checkpoint's shared server.
SERVING_DICT = "modal-dojo-checkpoint-evals"
# After this long, a claim to serve a checkpoint is presumed lost.
SERVE_CLAIM_TIMEOUT_S = 2 * 60 * 60
# How long a checkpoint's server may take to start. A large model can take longer than
# Modal's default to load and capture its CUDA graphs, and no one waits on it interactively.
SERVER_STARTUP_TIMEOUT_S = 60 * 60


# TODO: add to the API reference once Modal Evals is public.
@exclude_from_api_reference
@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class ModalEval:
    """Run a deployed Modal eval on a training run's checkpoints, every N steps.

    Args:
        eval_id:
            Release ID of the deployed eval, ``el-...``, as ``modal-evals deploy``
            prints it, in the environment the run launches in.
        every_n_steps:
            Evaluate each checkpoint saved on a step that is a multiple of this.
            It must be a multiple of the recipe's ``save_interval``, so that a
            checkpoint exists on each of those steps.
        solver_params:
            The eval's solver parameters. Strings may name the placeholders
            ``{training_run_id}``, ``{step}`` and ``{checkpoint}``, which is how
            the eval learns which checkpoint to serve with ``serve_checkpoint``.
        scorer_params:
            The eval's scorer parameters, with the same placeholders.
        source:
            Configuration of the eval's case provider, with the same placeholders.
        recipe:
            ``SglangRecipe`` or ``VllmRecipe`` each checkpoint is served with.
            Defaults to ``SglangRecipe.from_training_run`` for a run that
            recorded its image, and to ``SglangRecipe()`` otherwise. It must
            keep no container warm, since nothing stops the servers.
        unauthenticated:
            Serve each checkpoint without Modal proxy auth, for an eval that
            can't send proxy credentials. Otherwise the eval's solver needs
            ``MODAL_KEY`` and ``MODAL_SECRET`` set to reach the server.
    """

    eval_id: str
    every_n_steps: int = Field(ge=1)
    solver_params: dict[str, Any] = Field(default_factory=dict)
    scorer_params: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    recipe: Any = None
    unauthenticated: bool = False


def checkpoint_name(step: int) -> str:
    """The name of the checkpoint saved after ``step`` training steps."""
    return f"iter_{step - 1:07d}"


def render(value: Any, placeholders: dict[str, Any]) -> Any:
    """``value`` with each string's placeholders filled in, through dicts and lists."""
    if isinstance(value, str):
        try:
            return value.format_map(placeholders)
        except (KeyError, IndexError, ValueError) as exc:
            raise DojoConfigError(
                f"TrainConfig.eval can't fill in {value!r}: {exc!r}. Placeholders are "
                f"{', '.join('{' + name + '}' for name in placeholders)}; write a literal "
                "brace as {{ or }}."
            ) from exc
    if isinstance(value, dict):
        return {key: render(item, placeholders) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [render(item, placeholders) for item in value]
    return value


def _placeholders(training_run_id: str, step: int) -> dict[str, Any]:
    return {
        "training_run_id": training_run_id,
        "step": step,
        "checkpoint": checkpoint_name(step),
    }


def _release(config: ModalEval) -> Any:
    """The deployed eval, looked up as whoever launches the run."""
    try:
        import modal_evals
    except ImportError:
        raise DojoConfigError(
            "TrainConfig.eval needs the modal-evals SDK installed in this environment. "
            "Contact us to get access to this SDK."
        ) from None
    return modal_evals.Eval.from_id(config.eval_id)


def _setting(recipe: Any, name: str) -> Any:
    """A recipe setting as the framework gets it: ``extra_config``'s value when it sets one, else the field's."""
    return recipe._escape_hatch_values().get(name, getattr(recipe, name, None))


def _first_step(recipe: Any) -> int:
    """The step training starts after: ``start_rollout_id``, or 0 for a run that starts fresh."""
    start = _setting(recipe, "start_rollout_id")
    if start is None and _setting(recipe, "load"):
        raise DojoConfigError(
            "TrainConfig.eval submits a run for each due checkpoint at launch, but a run "
            "that continues from recipe.load starts at the iteration stored there, which "
            "isn't known until it runs. Set recipe.start_rollout_id."
        )
    return start or 0


def validate(train_config: TrainConfig) -> None:
    """Fail before launch if the eval can't run as configured."""
    config = train_config.eval
    assert config is not None
    recipe = train_config.recipe
    interval = _setting(recipe, "save_interval")
    if not interval:
        raise DojoConfigError(
            f"TrainConfig.eval evaluates the checkpoint saved every {config.every_n_steps} "
            "steps, but the recipe saves one only when training ends. Set "
            "recipe.save_interval to a divisor of every_n_steps."
        )
    if config.every_n_steps % interval:
        raise DojoConfigError(
            f"TrainConfig.eval every_n_steps={config.every_n_steps} isn't a multiple of "
            f"recipe.save_interval={interval}, so no checkpoint is saved on those steps."
        )
    num_rollout = _setting(recipe, "num_rollout")
    if recipe.effective_num_epoch() is not None or not num_rollout:
        raise DojoConfigError(
            "TrainConfig.eval submits a run for each due checkpoint at launch, so it needs "
            "the run's length in steps: set recipe.num_rollout rather than num_epoch."
        )
    # Training saves only the steps after the one it starts from.
    first = _first_step(recipe)
    if num_rollout // config.every_n_steps * config.every_n_steps <= first:
        raise DojoConfigError(
            f"TrainConfig.eval every_n_steps={config.every_n_steps} has no step between "
            f"the run's start, step {first}, and its end, step {num_rollout}, so no "
            "checkpoint would be evaluated."
        )
    if getattr(config.recipe, "min_containers", 0):
        raise DojoConfigError(
            "TrainConfig.eval's serving recipe must keep no container warm "
            "(min_containers=0): nothing stops a checkpoint's server, which scales to zero."
        )
    sample = _placeholders("run", config.every_n_steps)
    for params in (config.solver_params, config.scorer_params, config.source):
        render(params, sample)
    _release(config)


def _runs_dashboard() -> str:
    """Where Modal's dashboard shows the eval runs of the environment the run launches in."""
    import modal

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    environment = modal.Environment.from_context()
    environment.hydrate()
    return f"https://modal.com/evaluations/{workspace.name}/{environment.name}"


def start(train_config: TrainConfig, training_run_id: str) -> None:
    """Submit a run of the eval for each due checkpoint and record it on the training run."""
    from modal_dojo.common.run import TrainingRun

    config = train_config.eval
    assert config is not None
    release = _release(config)
    dashboard = _runs_dashboard()
    # The run records its model only when training ends.
    serving = modal.Dict.from_name(SERVING_DICT, create_if_missing=True)
    serving[training_run_id] = {
        "model": train_config.model,
        "recipe": config.recipe,
        "unauthenticated": config.unauthenticated,
    }
    records = []
    try:
        num_rollout = _setting(train_config.recipe, "num_rollout")
        every = config.every_n_steps
        # The due steps after the one training starts from, since it saves only those.
        after = (_first_step(train_config.recipe) // every + 1) * every
        for step in range(after, num_rollout + 1, every):
            placeholders = _placeholders(training_run_id, step)
            submitted = release(source=render(config.source, placeholders)).run.spawn(
                solver_params=render(config.solver_params, placeholders),
                scorer_params=render(config.scorer_params, placeholders),
                name=f"{training_run_id} step {step}",
                idempotency_key=f"{training_run_id}-step-{step}",
            )
            records.append(
                {
                    "checkpoint": checkpoint_name(step),
                    "step": step,
                    "eval_id": config.eval_id,
                    "job_id": submitted.job_id,
                    "url": f"{dashboard}/{submitted.job_id}",
                }
            )
    finally:
        # Save once, even if the launch fails partway. Training is already running, and a handle on the run
        # that loaded a partial list writes it back over the rest each time it saves.
        if records:
            run = TrainingRun.from_id(training_run_id)
            run.metadata = {**(run.metadata or {}), METADATA_KEY: records}
            run.save()


def current(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each record with its current ``status`` and ``cards``, or an ``error``."""
    read = []
    for record in records:
        record = dict(record)
        try:
            # The SDK can't read runs back, so ask its CLI.
            shown = subprocess.run(
                [sys.executable, "-m", "modal_evals.cli", "job", record["job_id"]],
                capture_output=True,
                text=True,
            )
            try:
                summary = json.loads(shown.stdout)
            except ValueError:
                raise RuntimeError(
                    f"modal-evals job {record['job_id']} exited {shown.returncode}: "
                    f"{shown.stderr.strip()[-500:]}"
                ) from None
            record["status"] = str(summary.get("status") or "unknown")
            record["cards"] = summary.get("cards") or {}
        except Exception as exc:  # noqa: BLE001 - one unreadable job shouldn't hide the others
            record["status"] = "unknown"
            record["error"] = f"{type(exc).__name__}: {exc}"[:500]
        read.append(record)
    return read


def save_results(training_run_id: str, records: list[dict[str, Any]]) -> None:
    """Save the status and cards of each record that was read, for the dashboard.

    The dashboard can't read Modal Evals itself, so it shows what was saved here.
    They're kept apart from the run's metadata, which the training run's own
    handle writes back over as it saves.
    """
    read = {
        record["job_id"]: {"status": record["status"], "cards": record["cards"]}
        for record in records
        if "error" not in record
    }
    if not read:
        return
    try:
        saved = vol_get(MetadataStore.CHECKPOINT_EVAL_RESULTS, training_run_id)
    except KeyError:
        saved = {}
    jobs = saved.get("jobs") if isinstance(saved, dict) else None
    vol_put(
        MetadataStore.CHECKPOINT_EVAL_RESULTS,
        training_run_id,
        {"jobs": {**(jobs if isinstance(jobs, dict) else {}), **read}},
    )


def with_saved_results(records: list[Any], saved: Any) -> list[Any]:
    """``records`` with each job's last saved ``status`` and ``cards``."""
    jobs = saved.get("jobs") if isinstance(saved, dict) else None
    if not isinstance(jobs, dict):
        return records
    merged = []
    for record in records:
        result = jobs.get(record.get("job_id")) if isinstance(record, dict) else None
        merged.append({**record, **result} if isinstance(result, dict) else record)
    return merged


def _saved_checkpoint(
    training_run_id: str,
    step: int,
    poll_seconds: float,
    heartbeat: Callable[[], None],
) -> tuple[TrainingRun, Checkpoint]:
    """The run and its checkpoint at ``step``, once saved, calling ``heartbeat`` on each poll."""
    from modal_dojo.common.run import TrainingRun

    while True:
        heartbeat()
        run = TrainingRun.from_id(training_run_id)
        # Read before listing, so a checkpoint saved as the run ends still counts.
        ended = run.done()
        for checkpoint in run.checkpoints():
            # Checkpoint names count steps from zero.
            if parse_torch_dist_iteration(checkpoint.name) == step - 1:
                return run, checkpoint
        if ended:
            raise RuntimeError(
                f"Training run {training_run_id} ended without saving the checkpoint of step {step}"
            )
        time.sleep(poll_seconds)


def serve_checkpoint(
    training_run_id: str, step: int, *, poll_seconds: float = 60.0
) -> CustomDeployment:
    """In an eval's solver: wait for the run's checkpoint at ``step``, serve it, and return the server.

    A run's cases share one server per checkpoint. The solver's Function needs
    ``restrict_modal_access=False``.
    """
    from modal_dojo.common.deployment import CustomDeployment
    from modal_dojo.deploy_recipes.sglang_recipe import SglangRecipe

    serving = modal.Dict.from_name(SERVING_DICT, create_if_missing=True)
    settings = serving.get(training_run_id)
    if settings is None:
        raise RuntimeError(
            f"Training run {training_run_id} wasn't launched with TrainConfig.eval in this environment"
        )
    key = f"{training_run_id}/{step}"
    while True:
        if serving.put(key, {"claimed_at": time.time()}, skip_if_exists=True):
            try:
                # Only the claimant watches for the checkpoint, so a run's many cases don't all list its Volume.
                run, checkpoint = _saved_checkpoint(
                    training_run_id,
                    step,
                    poll_seconds,
                    heartbeat=lambda: serving.put(key, {"claimed_at": time.time()}),
                )
                recipe = settings["recipe"] or (
                    SglangRecipe.from_training_run(
                        run, startup_timeout=SERVER_STARTUP_TIMEOUT_S
                    )
                    if run.image_id
                    else SglangRecipe(startup_timeout=SERVER_STARTUP_TIMEOUT_S)
                )
                deployment = CustomDeployment.launch(
                    settings["model"],
                    checkpoint,
                    recipe=recipe,
                    # One App per checkpoint, so none replaces another.
                    app_name=f"eval-{training_run_id}-{step}",
                    unauthenticated=settings["unauthenticated"],
                    # The eval's runner can't name the adapter in its requests.
                    adapter_by_default=True,
                )
                deployment.wait_until_ready(timeout=recipe.startup_timeout)
            except BaseException:
                serving.pop(key, None)
                raise
            serving[key] = deployment
            return deployment
        saved = serving.get(key)
        if isinstance(saved, CustomDeployment):
            saved.wait_until_ready()
            return saved
        if (
            saved is not None
            and time.time() - saved["claimed_at"] > SERVE_CLAIM_TIMEOUT_S
        ):
            serving.pop(key, None)
            continue
        time.sleep(poll_seconds)
