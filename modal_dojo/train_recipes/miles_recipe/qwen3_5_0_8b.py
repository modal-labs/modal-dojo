from typing import ClassVar, Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen3_5_0_8B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen3_5_0_8B_Recipe(MilesRecipe):
    """Qwen3.5-0.8B recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen3_5_0_8B
    miles_model_name: str = "qwen3.5-0.8B"
    megatron_to_hf_mode: str = "raw"
    loss_mask_type: Literal["qwen", "qwen3", "qwen3_5", "distill_qwen"] = "qwen3_5"
    sglang_mem_fraction_static: float = 0.78
    attention_backend: str = "flash"
    max_tokens_per_gpu: MicroBatchSize = 12288
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    lr: float = 5e-7
