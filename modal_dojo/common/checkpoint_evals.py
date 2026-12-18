"""Run a Modal eval on a training run's checkpoints, every N steps.

The launcher submits one run of the eval for each due checkpoint once training
has saved it, as whoever launched the run: while ``train()`` or
``TrainingRun.wait()`` waits on the run, and when ``TrainingRun.evaluations()``
is called. Nothing in the run's containers can start an eval, and no eval runs
before its checkpoint exists.

An eval that takes an inference target, such as Modal's managed Harbor eval,
is given a server Dojo deploys for the checkpoint as it submits the run. Any
other eval serves the checkpoint from its solver with ``serve_checkpoint``.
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
# Each run's eval and serving settings, and each checkpoint's server shared by a run's solvers.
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
    """Run a Modal eval on a training run's checkpoints, every N steps.

    Each run of the eval is submitted once training saves its checkpoint, while
    ``train()`` or ``TrainingRun.wait()`` waits on the training run, or when
    ``TrainingRun.evaluations()`` is called.

    Args:
        eval_id:
            The eval, in the environment the run launches in: a release ID,
            ``el-...``, as ``modal-evals deploy`` prints it, or a name, such as
            ``harbor``, for its latest release when the run launches.
        every_n_steps:
            Evaluate each checkpoint saved on a step that is a multiple of this.
            It must be a multiple of the recipe's ``save_interval``, so that a
            checkpoint exists on each of those steps.
        solver_params:
            The eval's solver parameters. Strings may name the placeholders
            ``{training_run_id}``, ``{step}`` and ``{checkpoint}``. An eval that
            takes an inference target is given the checkpoint's server in that
            parameter; any other eval learns which checkpoint to serve with
            ``serve_checkpoint`` from these placeholders.
        scorer_params:
            The eval's scorer parameters, with the same placeholders.
        source:
            Configuration of the eval's case provider, with the same placeholders.
        recipe:
            ``SglangRecipe`` or ``VllmRecipe`` each checkpoint is served with.
            Defaults to ``SglangRecipe.from_training_run`` for a run that
            recorded its image, and to ``SglangRecipe()`` otherwise. It must
            keep no container warm, since nothing stops the servers.
        api_key_secret:
            For an eval that takes an inference target: name of a Modal Secret
            holding ``DOJO_API_KEY``. Each checkpoint's server then accepts only
            requests that send that key as a Bearer token, which the eval does.
        unauthenticated:
            Serve each checkpoint without any authentication. For an eval that
            takes an inference target, set this or ``api_key_secret``. For any
            other eval, without it the eval's solver needs ``MODAL_KEY`` and
            ``MODAL_SECRET`` set to send Modal proxy credentials.
    """

    eval_id: str
    every_n_steps: int = Field(ge=1)
    solver_params: dict[str, Any] = Field(default_factory=dict)
    scorer_params: dict[str, Any] | None = None
    source: dict[str, Any] | None = None
    recipe: Any = None
    api_key_secret: str | None = None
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


def _modal_evals() -> Any:
    try:
        import modal_evals
    except ImportError:
        raise DojoConfigError(
            "TrainConfig.eval needs the modal-evals SDK installed in this environment. "
            "Contact us to get access to this SDK."
        ) from None
    return modal_evals


def _release(eval_id: str) -> Any:
    """The deployed eval, looked up by release ID or name as whoever launches the run."""
    modal_evals = _modal_evals()
    if eval_id.startswith("el-"):
        return modal_evals.Eval.from_id(eval_id)
    return modal_evals.Eval.from_name(eval_id)


def _target_param(release: Any) -> str | None:
    """The release's inference-target parameter, which Dojo fills in with each checkpoint's server."""
    # The SDK has no public way to read a release's parameters.
    from google.protobuf.json_format import MessageToDict

    try:
        from modal_evals.targets import inference_target_params
    except ImportError:
        # An SDK from before inference targets: its evals serve their own checkpoints.
        return None
    from modal_evals.client import FlashEvalClient
    from modal_evals.modal_client import synchronizer
    from modal_evals.proto import flash_eval_api_pb2 as api

    async def schema() -> dict[str, Any]:
        async with FlashEvalClient.open(release._server) as client:
            detail = await client.get_release(
                api.GetEvaluationReleaseRequest(
                    environment_id=release._environment_id,
                    release_id=release.release_id,
                )
            )
        return MessageToDict(detail.release.definition.params_schema)

    params = inference_target_params(synchronizer.create_blocking(schema)())
    if len(params) > 1:
        raise DojoConfigError(
            f"TrainConfig.eval {release.release_id} takes {len(params)} inference targets "
            f"({', '.join(params)}); Dojo can fill in only one."
        )
    return params[0] if params else None


def _setting(recipe: Any, name: str) -> Any:
    """A recipe setting as the framework gets it: ``extra_config``'s value when it sets one, else the field's."""
    return recipe._escape_hatch_values().get(name, getattr(recipe, name, None))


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
    first = _setting(recipe, "start_rollout_id") or 0
    if (
        recipe.effective_num_epoch() is None
        and num_rollout
        and num_rollout // config.every_n_steps * config.every_n_steps <= first
    ):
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
    if config.api_key_secret is not None and config.unauthenticated:
        raise DojoConfigError(
            "TrainConfig.eval sets both api_key_secret and unauthenticated: with an API "
            "key, each checkpoint's server accepts only requests that send it."
        )
    sample = _placeholders("run", config.every_n_steps)
    for params in (config.solver_params, config.scorer_params, config.source):
        render(params, sample)
    target = _target_param(_release(config.eval_id))
    if target is None:
        if config.api_key_secret is not None:
            raise DojoConfigError(
                f"TrainConfig.eval {config.eval_id} takes no inference target, so its "
                "solver serves each checkpoint with serve_checkpoint, which can't use "
                "api_key_secret. Use unauthenticated, or Modal proxy credentials."
            )
        return
    if target in config.solver_params:
        raise DojoConfigError(
            f"TrainConfig.eval sets solver_params[{target!r}], but Dojo fills in that "
            "inference target with each checkpoint's server. Leave it out."
        )
    if config.api_key_secret is None and not config.unauthenticated:
        raise DojoConfigError(
            f"TrainConfig.eval {config.eval_id} reaches each checkpoint's server through "
            f"its {target!r} parameter, which can't send Modal proxy credentials. Set "
            "api_key_secret to the name of a Modal Secret holding DOJO_API_KEY, or "
            "unauthenticated=True."
        )
    if config.api_key_secret is not None:
        from modal_dojo.remote.serving import API_KEY_ENV

        try:
            modal.Secret.from_name(
                config.api_key_secret, required_keys=[API_KEY_ENV]
            ).hydrate()
        except modal.exception.NotFoundError as exc:
            raise DojoConfigError(
                f"TrainConfig.eval api_key_secret: {exc}. Create it with `modal secret "
                f"create {config.api_key_secret} {API_KEY_ENV}=<key>`."
            ) from exc


def _runs_dashboard() -> str:
    """Where Modal's dashboard shows the eval runs of the environment the run launches in."""
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    environment = modal.Environment.from_context()
    environment.hydrate()
    return f"https://modal.com/evaluations/{workspace.name}/{environment.name}"


def start(train_config: TrainConfig, training_run_id: str) -> None:
    """Record how to evaluate the run's checkpoints, for whoever submits each run as it's saved."""
    config = train_config.eval
    assert config is not None
    release = _release(config.eval_id)
    serving = modal.Dict.from_name(SERVING_DICT, create_if_missing=True)
    serving[training_run_id] = {
        # The run records its model only when training ends.
        "model": train_config.model,
        "recipe": config.recipe,
        "unauthenticated": config.unauthenticated,
        "api_key_secret": config.api_key_secret,
        "eval": {
            # Pinned, so every checkpoint is evaluated by the same release.
            "release_id": release.release_id,
            "target_param": _target_param(release),
            "every_n_steps": config.every_n_steps,
            # Training saves only the steps after the one it starts from.
            "after_step": _setting(train_config.recipe, "start_rollout_id") or 0,
            "solver_params": config.solver_params,
            "scorer_params": config.scorer_params,
            "source": config.source,
            "dashboard": _runs_dashboard(),
        },
    }
    print(
        f"Modal eval {release.release_id} will run on each checkpoint saved every "
        f"{config.every_n_steps} steps, submitted once it's saved while train() or "
        "TrainingRun.wait() waits on the run, or when TrainingRun.evaluations() is called."
    )


def _settings(training_run_id: str) -> dict[str, Any] | None:
    """The run's settings, if it was launched with an eval submitted as checkpoints are saved."""
    try:
        settings = modal.Dict.from_name(SERVING_DICT).get(training_run_id)
    except modal.exception.NotFoundError:
        return None
    if not isinstance(settings, dict) or "eval" not in settings:
        return None
    return settings


def saved_results(training_run_id: str) -> dict[str, Any]:
    """The run's submitted eval records and its jobs' last read results."""
    try:
        saved = vol_get(MetadataStore.CHECKPOINT_EVAL_RESULTS, training_run_id)
    except KeyError:
        return {}
    return saved if isinstance(saved, dict) else {}


def _serving_recipe(settings: dict[str, Any], run: TrainingRun) -> Any:
    from modal_dojo.deploy_recipes.sglang_recipe import SglangRecipe

    if settings["recipe"] is not None:
        return settings["recipe"]
    if run.image_id:
        return SglangRecipe.from_training_run(
            run, startup_timeout=SERVER_STARTUP_TIMEOUT_S
        )
    return SglangRecipe(startup_timeout=SERVER_STARTUP_TIMEOUT_S)


def _launch_server(
    training_run_id: str,
    step: int,
    checkpoint: Checkpoint,
    settings: dict[str, Any],
    run: TrainingRun,
    *,
    api_key_secret: str | None = None,
) -> CustomDeployment:
    from modal_dojo.common.deployment import CustomDeployment

    return CustomDeployment.launch(
        settings["model"],
        checkpoint,
        recipe=_serving_recipe(settings, run),
        # One App per checkpoint, so none replaces another.
        app_name=f"eval-{training_run_id}-{step}",
        # A server with an API key checks it itself.
        unauthenticated=settings["unauthenticated"] or api_key_secret is not None,
        # The eval's runner can't name the adapter in its requests.
        adapter_by_default=True,
        api_key_secret=api_key_secret,
    )


def _spawn(
    release: Any, *, readiness_timeout_seconds: int | None, **request: Any
) -> Any:
    if readiness_timeout_seconds is None:
        return release.run.spawn(**request)
    # The public spawn can't set how long the eval waits for the server to start.
    from modal_evals.invocation import job_request, spawn_blocking

    return spawn_blocking(
        release,
        job_request(
            release_id=release.release_id,
            source=release._source,
            readiness_timeout_seconds=readiness_timeout_seconds,
            **request,
        ),
    )


def _submit(
    training_run_id: str,
    step: int,
    checkpoint: Checkpoint,
    settings: dict[str, Any],
    run: TrainingRun,
) -> dict[str, Any]:
    """Submit the eval's run on the checkpoint at ``step``, serving it first if the eval takes a target."""
    evaluation = settings["eval"]
    placeholders = _placeholders(training_run_id, step)
    solver_params = render(evaluation["solver_params"], placeholders)
    target_param = evaluation["target_param"]
    if target_param is not None:
        from modal_dojo.remote.serving import API_KEY_ENV

        modal_evals = _modal_evals()
        secret = settings["api_key_secret"]
        server = _launch_server(
            training_run_id, step, checkpoint, settings, run, api_key_secret=secret
        )
        solver_params[target_param] = modal_evals.CustomTarget(
            base_url=f"{server.url.rstrip('/')}/v1",
            # The server applies the checkpoint's adapter, if any, to requests for the base name.
            model=server.served_model_name,
            api_key=(
                modal_evals.SecretKey(secret_name=secret, key=API_KEY_ENV)
                if secret
                else None
            ),
        ).model_dump(mode="json")
    release = _release(evaluation["release_id"])
    submitted = _spawn(
        release(source=render(evaluation["source"], placeholders)),
        solver_params=solver_params,
        scorer_params=render(evaluation["scorer_params"], placeholders),
        name=f"{training_run_id} step {step}",
        idempotency_key=f"{training_run_id}-step-{step}",
        # The server starts cold once the run is submitted.
        readiness_timeout_seconds=(
            SERVER_STARTUP_TIMEOUT_S if target_param is not None else None
        ),
    )
    return {
        "checkpoint": checkpoint.name,
        "step": step,
        "eval_id": evaluation["release_id"],
        "job_id": submitted.job_id,
        "url": f"{evaluation['dashboard']}/{submitted.job_id}",
    }


# A step whose submission fails this many times, such as a checkpoint that can't be served, is left out.
SUBMIT_ATTEMPTS = 5
_warned_no_settings: set[str] = set()


def submit_due(training_run_id: str) -> None:
    """Submit the eval's run on each due checkpoint the run has saved, unless one was submitted.

    A step that fails to submit is tried again on the next call, up to
    ``SUBMIT_ATTEMPTS`` times. Two launchers submitting the same step submit one
    run: its idempotency key is the step's.
    """
    from modal_dojo.common.run import TrainingRun

    settings = _settings(training_run_id)
    if settings is None:
        if training_run_id not in _warned_no_settings:
            _warned_no_settings.add(training_run_id)
            print(
                f"WARNING: run {training_run_id}'s checkpoints will not be evaluated: "
                f"its eval settings aren't in the {SERVING_DICT!r} Modal Dict (launch "
                "couldn't record them, or they expired: entries do after 7 days unread)."
            )
        return
    evaluation = settings["eval"]
    saved = saved_results(training_run_id)
    submitted = saved.get("submitted") or {}
    failures = saved.get("failures") or {}
    run = TrainingRun.from_id(training_run_id)
    for checkpoint in run.checkpoints():
        iteration = parse_torch_dist_iteration(checkpoint.name)
        if iteration is None:
            continue
        # Checkpoint names count steps from zero.
        step = iteration + 1
        if (
            step % evaluation["every_n_steps"]
            or step <= evaluation["after_step"]
            or str(step) in submitted
            or failures.get(str(step), 0) >= SUBMIT_ATTEMPTS
        ):
            continue
        try:
            record = _submit(training_run_id, step, checkpoint, settings, run)
        except Exception as exc:  # noqa: BLE001 - retried on a later call
            failures[str(step)] = failures.get(str(step), 0) + 1
            then = (
                "and will be retried"
                if failures[str(step)] < SUBMIT_ATTEMPTS
                else f"after {SUBMIT_ATTEMPTS} attempts, and won't be retried"
            )
            print(
                f"WARNING: the Modal eval of {training_run_id} step {step} wasn't "
                f"submitted, {then}: {type(exc).__name__}: {exc}"
            )
            _save(training_run_id, "failures", failures)
            continue
        print(
            f"Submitted the Modal eval of {training_run_id} step {step}: {record['url']}"
        )
        submitted[str(step)] = record
        _save(training_run_id, "submitted", submitted)


def _save(training_run_id: str, key: str, values: dict[str, Any]) -> None:
    """Merge ``values`` into the run's results store under ``key``.

    Saved as each step is tried, and apart from the run's metadata, which the
    training run's own handle writes back over as it saves.
    """
    saved = saved_results(training_run_id)
    vol_put(
        MetadataStore.CHECKPOINT_EVAL_RESULTS,
        training_run_id,
        {**saved, key: {**(saved.get(key) or {}), **values}},
    )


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
    saved = saved_results(training_run_id)
    jobs = saved.get("jobs")
    vol_put(
        MetadataStore.CHECKPOINT_EVAL_RESULTS,
        training_run_id,
        {**saved, "jobs": {**(jobs if isinstance(jobs, dict) else {}), **read}},
    )


def with_saved_results(records: list[Any], saved: Any) -> list[Any]:
    """The run's eval records, oldest first, each with its job's last saved ``status`` and ``cards``.

    ``records`` are those a run launched by an older Dojo recorded in its
    metadata; a newer run's are saved, as each is submitted, in ``saved``.
    """
    if not isinstance(saved, dict):
        return records
    submitted = saved.get("submitted")
    if isinstance(submitted, dict):
        records = [*records, *sorted(submitted.values(), key=lambda r: r["step"])]
    jobs = saved.get("jobs")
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

    For an eval that takes no inference target. A run's cases share one server
    per checkpoint. The solver's Function needs ``restrict_modal_access=False``.
    """
    from modal_dojo.common.deployment import CustomDeployment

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
                deployment = _launch_server(
                    training_run_id, step, checkpoint, settings, run
                )
                deployment.wait_until_ready(timeout=deployment.recipe.startup_timeout)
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
