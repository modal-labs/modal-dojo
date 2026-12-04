"""Text GRPO for Qwen4-35B-A3B on one node with four H200s."""

from dataclasses import field
from typing import ClassVar

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen4_35B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen4_35B_Miles_Recipe(MilesRecipe):
    """Qwen4-35B-A3B text RL with two colocated TP2/EP2 rollout engines."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen4_35B
    sft_supported: ClassVar[bool] = False

    docker_image: str = (
        "radixark/miles:dev-202612040052@sha256:"
        "8c647246ee33534a38d5cb9e86c70d69d8229e147d928539fa1a2142721d56a5"
    )
    # Both overlays are needed for checkpoint loading and train/rollout parity.
    # https://github.com/radixark/miles/pull/5141
    # https://github.com/sgl-project/sglang/pull/55220
    miles_git_ref: str | None = "83898e5c09258a151e2507d9fcd9b66edf66fa5a"
    sglang_git_ref: str | None = "758b13658f59e67c7f85679a9602e8e42ff7ef4e"
    image_run_commands: list[str] = field(
        default_factory=lambda: ["python -m pip install tiktoken==0.14.0"]
    )
    miles_model_name: str = "qwen4-35B-A3B"
    model_name: str = "qwen4_exp"
    custom_model_provider_path: str = (
        "miles_plugins.models.qwen3_8_next.model_provider."
        "get_qwen3_8_next_model_provider"
    )
    linear_attention_backend: str = "flashqla"

    gpu_type: str = "H200"
    actor_num_gpus_per_node: int = 4
    expert_model_parallel_size: int = 4
    sequence_parallel: bool = True
    rollout_num_gpus_per_engine: int = 2
    sglang_ep_size: int | None = 2
    # CPU optimizer state and the rollout engines' host embeddings coexist.
    memory: int | tuple[int, int] | None = (1024 * 1024, 1536 * 1024)
    train_function_kwargs: dict[str, int] = field(
        default_factory=lambda: {"ephemeral_disk": 512 * 1024}
    )

    megatron_to_hf_mode: str = "raw"
    ref_load: str = "/checkpoints/Qwen4-35B-A3B_torch_dist_tp2pp1"
    conversion_tensor_model_parallel_size: int | None = 2
    conversion_pipeline_model_parallel_size: int | None = 1
    convert_ephemeral_disk_mb: int | None = 512 * 1024
    no_save_optim: bool = True
    no_load_optim: bool = True

    rollout_batch_size: int = 4
    n_samples_per_prompt: int = 8
    global_batch_size: int = 32
    rollout_temperature: float = 0.8
    rm_type: str | None = "math"
    balance_data: bool = True
    use_rollout_routing_replay: bool = True
    apply_chat_template_kwargs: str | dict = field(
        default_factory=lambda: {"enable_thinking": True}
    )

    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    micro_batch_size: MicroBatchSize | None = 1
    max_tokens_per_gpu: MicroBatchSize = 8192
    optimizer_cpu_offload: bool = True
    overlap_cpu_optimizer_d2h_h2d: bool = True
    use_precision_aware_optimizer: bool = True
    offload_train_target: str = "disk"
    offload_train_disk_dir: str = "/root/train_offload"
    train_memory_margin_bytes: int = 3 * 1024**3
    update_weight_buffer_size: int | None = 1024**3
    distributed_timeout_minutes: int = 60
    rollout_health_check_interval: int = 300
    rollout_health_check_timeout: int = 300

    sglang_linear_attn_prefill_backend: str = "flashinfer"
    sglang_moe_runner_backend: str | None = "triton"
    sglang_chunked_prefill_size: int = 8192
    sglang_disable_radix_cache: bool = True
    sglang_mem_fraction_static: float = 0.7
    router_health_success_threshold: int = 1
    router_health_check_interval_secs: int = 15
    router_health_failure_threshold: int = 40
    environment: dict[str, str] = field(
        default_factory=lambda: {
            **MilesRecipe().environment,
            "CONVERT_LOCAL_STAGING": "1",
            "HF_MODULES_CACHE": "/tmp/qwen4-hf-modules",
            "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
            "SGLANG_DISABLE_MULTIMEM_AG": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
        }
    )
