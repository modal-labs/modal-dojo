from typing import ClassVar

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen3_8B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen3_8B_Recipe(MilesRecipe):
    """Qwen3-8B recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen3_8B
    miles_model_name: str = "qwen3-8B"
    megatron_to_hf_mode: str = "raw"
    optimizer_cpu_offload: bool = True
    overlap_cpu_optimizer_d2h_h2d: bool = True
    use_precision_aware_optimizer: bool = True
    sglang_mem_fraction_static: float = 0.72
    max_tokens_per_gpu: MicroBatchSize = 6144
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    lr: float = 5e-7
