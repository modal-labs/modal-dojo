"""Inkling 2 Mini full fine-tune for agentic coding rollouts."""

from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict, model_validator
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig
from modal_dojo.common.models.inkling_2_mini import Inkling_2_Mini
from modal_dojo.common.patches import encode_patch
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


_PATCH_DIR = (
    Path(__file__).resolve().parents[2] / "frameworks/miles/modal_helpers/patches"
)
_BF16_PATH = (
    f"/root/.cache/huggingface/dojo/Inkling-2-Mini/{Inkling_2_Mini.revision}/bf16"
)


def _image_commands() -> list[str]:
    return [
        f"echo {encode_patch('patch_inkling2_mini_long_context', _PATCH_DIR)}"
        " | base64 -d | python3"
    ]


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Inkling_2_Mini_64k_Recipe(MilesRecipe):
    """Full-parameter GRPO, 65,536-token episodes, 1 node × 8 B300 GPUs."""

    model_config_class: ClassVar[type[ModelConfig]] = Inkling_2_Mini
    _TRAINER_SHARES_EXPANDABLE_SEGMENTS: ClassVar[bool] = True
    _SKIP_FIELDS: ClassVar[frozenset[str]] = MilesRecipe._SKIP_FIELDS | {
        "attention_dropout",
        "hidden_dropout",
        "attention_softmax_in_fp32",
        "accumulate_allreduce_grads_in_fp32",
        "expert_tensor_parallel_size",
        "megatron_to_hf_mode",
    }
    docker_image: str = (
        "radixark/miles:inkling-2-mini@sha256:"
        "fd701e76034c497b2c9d14fed51dc54c7f98a75daf4b8ba32a03cfc69990fb17"
    )
    train_backend: str = "torchtitan"
    titan_model_name: str = "inkling2"
    titan_model_flavor: str = "looped"
    model_name: str = "inkling2"
    megatron_to_hf_mode: str = ""
    source_hf_checkpoint: str = Inkling_2_Mini.model_name
    hf_checkpoint: str = _BF16_PATH

    gpu_type: str = "B300"
    actor_num_gpus_per_node: int = 8
    num_gpus_per_node: int = 8
    expert_model_parallel_size: int = 8
    memory: int | tuple[int, int] | None = (256 * 1024, 768 * 1024)
    cpu: float | tuple[float, float] | None = 32.0
    download_cpu: float | None = 16.0
    download_memory: int | None = 128 * 1024
    train_function_kwargs: dict[str, Any] = field(
        default_factory=lambda: {"ephemeral_disk": 1024 * 1024}
    )
    max_retries: int = 0

    rollout_batch_size: int = 8
    n_samples_per_prompt: int = 8
    global_batch_size: int = 64
    use_dynamic_batch_size: bool = False
    micro_batch_size: MicroBatchSize = 1
    max_tokens_per_gpu: MicroBatchSize = 65536
    balance_data: bool = True
    gradient_checkpointing: bool = False
    update_weight_buffer_size: int | None = 512 * 1024 * 1024
    train_env_vars: dict | str | None = field(
        default_factory=lambda: {
            "PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.8",
            "INKLING2_ATTENTION_BUCKET": "65536",
            "INKLING2_RESIDUAL_CHUNK": "8192",
        }
    )

    sglang_attention_backend: str | None = "fa4"
    sglang_bf16_gemm_backend: str = "torch"
    sglang_page_size: int = 128
    sglang_mem_fraction_static: float = 0.7
    sglang_context_length: int = 65536
    sglang_max_running_requests: int | None = 8
    sglang_server_concurrency: int | None = 8
    sglang_chunked_prefill_size: int = 4096
    max_seq_len: int = 65536
    rollout_max_prompt_len: int = 16384
    rollout_max_response_len: int = 49152
    eval_max_response_len: int = 49152
    seq_length: int = 65536
    capture_trace: bool = True
    tito_model: str = "inkling"
    use_session_server: str = "v1"
    image_run_commands: list[str] = field(default_factory=_image_commands)
    environment: dict[str, str] = field(
        default_factory=lambda: {
            "PYTHONPATH": "/root/miles:/root/Megatron-LM",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "NCCL_NVLS_ENABLE": "0",
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
        }
    )

    @model_validator(mode="after")
    def _validate(self) -> "Inkling_2_Mini_64k_Recipe":
        overrides = self._escape_hatch_values()

        def value(name, default=None):
            return overrides.get(name, getattr(self, name, default))

        if value("train_backend") != "torchtitan" or value("lora_rank") is not None:
            raise ValueError("Inkling 2 Mini trains full-parameter through TorchTitan")
        for name in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
        ):
            if value(name) != 1:
                raise ValueError(f"Inkling 2 Mini requires {name}=1")
        if value("loss_type") != "policy_loss" or value("qkv_format") != "thd":
            raise ValueError("Inkling 2 Mini requires packed thd policy_loss")
        if value("use_dynamic_batch_size") or value("micro_batch_size") != 1:
            raise ValueError("Inkling 2 Mini trains one trajectory per microbatch")
        required = _image_commands()
        extra = [c for c in self.image_run_commands or [] if c not in required]
        object.__setattr__(self, "image_run_commands", [*required, *extra])
        return self

    def post_process_model(self) -> None:
        from modal_dojo.frameworks.miles.inkling2_mini_long_context import prepare_bf16

        if self.hf_checkpoint == _BF16_PATH:
            prepare_bf16(
                Inkling_2_Mini.model_name, Inkling_2_Mini.revision, self.hf_checkpoint
            )


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Inkling_2_Mini_256k_Recipe(Inkling_2_Mini_64k_Recipe):
    """Full-parameter GRPO, 262,144-token episodes, 1 node × 8 B300 GPUs."""

    n_samples_per_prompt: int = 4
    global_batch_size: int = 32
    train_env_vars: dict | str | None = field(
        default_factory=lambda: {
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "INKLING2_ATTENTION_BUCKET": "32768",
            "INKLING2_RESIDUAL_CHUNK": "8192",
        }
    )
    sglang_max_running_requests: int | None = 4
    sglang_server_concurrency: int | None = 4
    max_tokens_per_gpu: MicroBatchSize = 262144
    max_seq_len: int = 262144
    seq_length: int = 262144
    sglang_context_length: int = 262144
    rollout_max_response_len: int = 245760
    eval_max_response_len: int = 245760
