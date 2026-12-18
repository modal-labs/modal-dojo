from typing import ClassVar

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen3_4B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen3_4B_Recipe(MilesRecipe):
    """Qwen3-4B recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen3_4B
    miles_model_name: str = "qwen3-4B"
    megatron_to_hf_mode: str = "raw"
    max_tokens_per_gpu: MicroBatchSize = 8192
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    lr: float = 5e-7
