from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from modal_dojo.common import GPUType
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.launcher_utils import REDACTED
from modal_dojo.deploy_recipes.base import BaseDeployRecipe, DeployRecipeType

if TYPE_CHECKING:
    from modal_dojo.common.run import TrainingRun

# Miles' ``sglang_config`` is its own engine-layout YAML, not SGLang's ``--config``.
_NOT_SERVER_ARGS = frozenset({"sglang_config"})


@dataclass
class SglangRecipe(BaseDeployRecipe):
    """SGLang server settings.

    Args:
        gpu:
            GPU type for server containers.
        tp:
            Tensor-parallel degree and GPU count. Defaults to one.
        dp:
            Attention data-parallel degree passed as ``--attn-dp-size``. Requires
            SGLang v0.5.22 or newer.
        context_length:
            Maximum context length. The model default applies when unset.
        mem_fraction_static:
            Fraction of GPU memory reserved for model weights and the KV cache.
            SGLang chooses it when unset.
        chunked_prefill_size:
            Chunked-prefill token budget.
        max_running_requests:
            Maximum concurrent requests per worker.
        sglang_image:
            SGLang container image: a registry reference, or a Modal image ID
            (``im-...``) such as a training run's ``image_id``.
        rollout_server_args:
            SGLang ``ServerArgs`` values keyed by field name, such as a training
            run's rollout-engine settings. The server passes the ones its SGLang
            accepts and drops the rest; explicit settings above and
            ``extra_server_args`` win over them.
        extra_server_args:
            Additional ``sglang.launch_server`` arguments. Use an empty string for
            flag-only arguments.
        env_vars:
            Environment variables merged over the base Hugging Face cache environment.
        install_transformers_from_git:
            Install Transformers from GitHub in the image. Disable this if
            ``sglang_image`` already registers the model architecture because
            duplicate registrations can crash the server.
        environment_name:
            Modal deployment environment.
        deploy_strategy:
            Modal deployment strategy.
        startup_timeout:
            Maximum time in seconds for container startup and the SGLang readiness
            check.
        min_containers:
            Containers kept running with no traffic. One keeps a slow-starting
            model warm between evaluations; scale it back to zero when done.
        scaledown_window:
            Seconds an idle container waits before it scales down.
    """

    _recipe_type: DeployRecipeType = field(default=DeployRecipeType.SGLANG, init=False)

    gpu: GPUType = "H100"
    tp: int | None = None
    dp: int | None = None
    context_length: int | None = None
    mem_fraction_static: float | None = None
    chunked_prefill_size: int | None = None
    max_running_requests: int | None = None
    sglang_image: str = (
        "lmsysorg/sglang:v0.5.22@sha256:"
        "e3a4f06001a29542fc4a8638536d9ffc5eb9c9942b08603c09b19a56eae4a1ae"
    )
    rollout_server_args: dict[str, Any] | None = None
    extra_server_args: dict[str, str] | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    install_transformers_from_git: bool = True
    environment_name: str | None = None
    deploy_strategy: str = "rolling"
    startup_timeout: int = 20 * 60
    min_containers: int = 0
    scaledown_window: int = 10 * 60

    @classmethod
    def from_training_run(cls, run: TrainingRun, **overrides: Any) -> SglangRecipe:
        """Serve on the image, GPUs and SGLang settings the run's rollout engines used.

        A checkpoint served this way runs the SGLang build it was trained
        against, which matters for adapters only that build can load. Keyword
        arguments override any setting, such as a longer ``context_length`` or
        ``sglang_image`` for a run that predates ``TrainingRun.image_id``.
        Recorded runtime environment variables are restored, with ``env_vars``
        overriding individual keys. For older runs, pass ``env_vars`` explicitly.

        Raises:
            DojoConfigError: The run recorded no image and none was passed.
        """
        recipe = run.config.get("recipe") if isinstance(run.config, dict) else None
        recipe = recipe if isinstance(recipe, dict) else {}
        settings: dict[str, Any] = {
            "sglang_image": run.image_id,
            # The training image already ships the Transformers its SGLang needs.
            "install_transformers_from_git": False,
            "env_vars": {
                key: value
                for key, value in (recipe.get("environment") or {}).items()
                if value != REDACTED
            },
            "rollout_server_args": {
                key.removeprefix("sglang_"): value
                for key, value in recipe.items()
                if key.startswith("sglang_")
                and key not in _NOT_SERVER_ARGS
                and value is not None
            },
        }
        # Miles' rollout engines run DeepSeek V4.1 with full prefill unless the recipe
        # turns bounded replay on. Serve the same way: with a LoRA adapter, SGLang's
        # bounded replay fails its first prefill.
        settings["rollout_server_args"].setdefault(
            "enable_decoder_swa_bounded_replay", False
        )
        if recipe.get("gpu_type"):
            settings["gpu"] = recipe["gpu_type"]
        if recipe.get("rollout_num_gpus_per_engine"):
            settings["tp"] = int(recipe["rollout_num_gpus_per_engine"])
        settings["env_vars"].update(overrides.pop("env_vars", {}) or {})
        settings.update(overrides)
        if not settings["sglang_image"]:
            raise DojoConfigError(
                f"Training run {run.training_run_id!r} recorded no image_id. "
                "Pass sglang_image= the image its rollout engines ran."
            )
        return cls(**settings)

    def server_args(self, *, served_model_name: str) -> dict[str, str]:
        """Build SGLang launch arguments.

        Returns:
            Launch arguments keyed by flag name.
        """
        args: dict[str, str] = {"--served-model-name": served_model_name}
        if self.context_length is not None:
            args["--context-length"] = str(self.context_length)
        if self.mem_fraction_static is not None:
            args["--mem-fraction-static"] = str(self.mem_fraction_static)
        if self.chunked_prefill_size is not None:
            args["--chunked-prefill-size"] = str(self.chunked_prefill_size)
        if self.max_running_requests is not None:
            args["--max-running-requests"] = str(self.max_running_requests)
        if self.extra_server_args:
            args.update(self.extra_server_args)
        return args
