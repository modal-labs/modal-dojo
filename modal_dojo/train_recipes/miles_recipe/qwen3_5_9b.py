from typing import ClassVar, Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import ModelConfig, Qwen3_5_9B
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Qwen3_5_9B_Recipe(MilesRecipe):
    """Qwen3.5-9B recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = Qwen3_5_9B
    miles_model_name: str = "qwen3.5-9B"
    megatron_to_hf_mode: str = "raw"
    loss_mask_type: Literal["qwen", "qwen3", "qwen3_5", "distill_qwen"] = "qwen3_5"
    colocate: bool = False
    async_mode: bool = True
    actor_num_gpus_per_node: int = 2
    rollout_num_gpus: int | None = 2
    rollout_num_gpus_per_engine: int = 2
    tensor_model_parallel_size: int = 2
    rollout_batch_size: int = 32
    global_batch_size: int = 64
    use_distributed_optimizer: bool = True
    optimizer_cpu_offload: bool = True
    overlap_cpu_optimizer_d2h_h2d: bool = True
    use_precision_aware_optimizer: bool = True
    sglang_mem_fraction_static: float = 0.6
    attention_backend: str = "flash"
    max_tokens_per_gpu: MicroBatchSize = 12288
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    lr: float = 5e-7
