from dataclasses import field
from typing import ClassVar, Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen3_6_27B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen3_6_27B_Recipe(MilesRecipe):
    """Qwen3.6-27B recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen3_6_27B
    miles_model_name: str = "qwen3.6-27B"
    loss_mask_type: Literal["qwen", "qwen3", "qwen3_5", "distill_qwen"] = "qwen3_5"
    memory: int | tuple[int, int] | None = (128, 2_097_152)
    hf_checkpoint: str = "Qwen/Qwen3.6-27B"
    ref_load: str = "/checkpoints/Qwen3.6-27B_torch_dist_tp1pp1"
    megatron_to_hf_mode: str = "raw"
    train_function_kwargs: dict[str, int] = field(
        default_factory=lambda: {"ephemeral_disk": 1_048_576}
    )
    gpu_type: str = "B300"
    max_tokens_per_gpu: MicroBatchSize = 8192
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    calculate_per_token_loss: bool = True
    balance_data: bool = True
    optimizer_cpu_offload: bool = True
    overlap_cpu_optimizer_d2h_h2d: bool = True
    use_precision_aware_optimizer: bool = True
    sglang_mamba_radix_cache_strategy: str | None = "extra_buffer"
    attention_backend: str = "flash"
    eps_clip_high: float | None = None
