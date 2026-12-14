"""Qwen4-35B-A3B LoRA on Miles, fully async, with 131k and 256k contexts."""

from dataclasses import field
from pathlib import Path
from typing import ClassVar

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen4_35B
from modal_dojo.common.patches import encode_patch
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe

_PATCH_DIR = (
    Path(__file__).resolve().parents[2] / "frameworks/miles/modal_helpers/patches"
)


def _image_commands(*extra: str) -> list[str]:
    return [
        "python -m pip install tiktoken==0.14.0",
        *[
            f"echo {encode_patch(name, _PATCH_DIR)} | base64 -d | python3"
            for name in (
                "patch_qwen4_qsa_indexer_chunk",
                "patch_qwen4_qsa_bitmap_int64",
                "patch_qwen4_mhc_release",
                "patch_qwen4_qsa_selection_cache",
                *extra,
            )
        ],
    ]


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen4_35B_Miles_LoRA_Recipe(MilesRecipe):
    """Qwen4-35B-A3B rank-16 native LoRA, fully async, 131k context on 16 H200s."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen4_35B

    docker_image: str = (
        "radixark/miles:dev-202612040052@sha256:"
        "8c647246ee33534a38d5cb9e86c70d69d8229e147d928539fa1a2142721d56a5"
    )
    miles_git_ref: str | None = "849f27ca0b3114626cc68a4cecd118e9b6ae0ac9"
    sglang_git_ref: str | None = "b6ea05e25b602367fae0f99c4974052d1523b8d1"
    image_run_commands: list[str] = field(default_factory=_image_commands)
    environment: dict[str, str] = field(
        default_factory=lambda: {
            **MilesRecipe().environment,
            "CONVERT_LOCAL_STAGING": "1",
            "HF_MODULES_CACHE": "/tmp/qwen4-hf-modules",
            "SGLANG_HEALTH_CHECK_TIMEOUT": "120",
            "SGLANG_DISABLE_MULTIMEM_AG": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    miles_model_name: str = "qwen4-35B-A3B"
    model_name: str = "qwen4_exp"
    custom_model_provider_path: str = (
        "miles_plugins.models.qwen3_8_next.model_provider."
        "get_qwen3_8_next_model_provider"
    )
    linear_attention_backend: str = "flashqla"

    gpu_type: str = "H200"
    memory: int | tuple[int, int] | None = (1024 * 1024, 1536 * 1024)
    train_function_kwargs: dict[str, int] = field(
        default_factory=lambda: {"ephemeral_disk": 512 * 1024}
    )
    colocate: bool = False
    actor_num_gpus_per_node: int = 8
    rollout_num_gpus: int | None = 8
    rollout_num_gpus_per_engine: int = 2
    tensor_model_parallel_size: int = 2
    expert_model_parallel_size: int = 4
    sequence_parallel: bool = True

    megatron_to_hf_mode: str = "raw"
    ref_load: str = "/checkpoints/Qwen4-35B-A3B_torch_dist_tp2pp1"
    conversion_tensor_model_parallel_size: int | None = 2
    conversion_pipeline_model_parallel_size: int | None = 1
    convert_ephemeral_disk_mb: int | None = 512 * 1024
    no_save_optim: bool = True
    no_load_optim: bool = True

    async_mode: bool = True
    fully_async: bool = True
    async_max_concurrent_samples: int = 80
    max_weight_staleness: int = 3

    lora_rank: int | None = 16
    lora_alpha: int | None = 32
    lora_dropout: float | None = 0.0
    target_modules: str | None = "attn,mlp"
    experts_shared_outer_loras: bool = True
    lora_base_cpu_backup: bool = True
    no_gradient_accumulation_fusion: bool = True
    check_lora_weight_equal: bool = True

    rollout_batch_size: int = 4
    n_samples_per_prompt: int = 8
    global_batch_size: int = 32
    rollout_temperature: float = 0.8
    rollout_max_prompt_len: int = 98304
    rollout_max_response_len: int = 32768
    rm_type: str | None = "math"
    balance_data: bool = True
    use_rollout_routing_replay: bool = True
    apply_chat_template_kwargs: str | dict = field(
        default_factory=lambda: {"enable_thinking": True}
    )
    lr: float = 1e-5
    use_tis: bool = True
    skip_actor_forward_only: bool = True

    micro_batch_size: MicroBatchSize | None = 1
    max_seq_len: int = 131072
    seq_length: int = 131072
    max_tokens_per_gpu: MicroBatchSize = 131072
    log_probs_backend: str = "fused"
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    offload_train_target: str = "cpu"
    offload_train_disk_dir: str = "/root/train_offload"
    train_memory_margin_bytes: int = 0
    update_weight_buffer_size: int | None = 1024**3
    distributed_timeout_minutes: int = 60
    rollout_health_check_interval: int = 300
    rollout_health_check_timeout: int = 300

    sglang_context_length: int = 131072
    sglang_ep_size: int | None = 2
    sglang_linear_attn_prefill_backend: str = "flashinfer"
    sglang_moe_runner_backend: str | None = "triton"
    sglang_chunked_prefill_size: int = 8192
    sglang_disable_radix_cache: bool = True
    sglang_mem_fraction_static: float = 0.7
    sglang_lora_backend: str | None = "triton"
    sglang_lora_strict_loading: bool = True
    sglang_max_lora_rank: int = 16
    router_health_success_threshold: int = 1
    router_health_check_interval_secs: int = 15
    router_health_failure_threshold: int = 40


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen4_35B_Miles_LoRA_256k_Recipe(Qwen4_35B_Miles_LoRA_Recipe):
    """The same recipe with a 262k context."""

    image_run_commands: list[str] = field(
        default_factory=lambda: _image_commands(
            "patch_glm_5_3_flash_checkpoint_cpu", "patch_qwen4_ple_backward_chunk"
        )
    )

    max_seq_len: int = 262144
    rollout_max_prompt_len: int = 229376
    seq_length: int = 262144
    max_tokens_per_gpu: MicroBatchSize = 262144
    sglang_context_length: int = 262144
    log_probs_backend: str = "fused_lm_head"
