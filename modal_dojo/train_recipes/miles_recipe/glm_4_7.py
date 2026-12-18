from dataclasses import field
from typing import ClassVar

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from modal_dojo.common.models import GLM_4_7, ModelConfig
from modal_dojo.train_recipes.base import MicroBatchSize
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe


@dataclass(config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class GLM_4_7_Recipe(MilesRecipe):
    """GLM-4.7 recipe."""

    model_config_class: ClassVar[type[ModelConfig]] = GLM_4_7
    sft_supported: ClassVar[bool] = False
    miles_model_name: str = "glm4.5-355B-A32B"
    megatron_to_hf_mode: str = "raw"
    gpu_type: str = "B300"
    memory: int | tuple[int, int] | None = (1600 * 1024, 2560 * 1024)
    train_function_kwargs: dict[str, int] = field(
        default_factory=lambda: {"ephemeral_disk": 2 * 1024 * 1024}
    )
    hf_checkpoint: str = "zai-org/GLM-4.7"
    colocate: bool = False
    actor_num_nodes: int = 4
    actor_num_gpus_per_node: int = 8
    rollout_num_gpus: int | None = 8
    tensor_model_parallel_size: int = 8
    sequence_parallel: bool = True
    rollout_num_gpus_per_engine: int = 8
    sglang_mem_fraction_static: float = 0.7
    no_save_optim: bool = True
    no_load_optim: bool = True
    max_tokens_per_gpu: MicroBatchSize = 8192
    recompute_granularity: str | None = "full"
    recompute_method: str | None = "uniform"
    recompute_num_layers: int | None = 1
    pipeline_model_parallel_size: int = 2
    expert_model_parallel_size: int = 8
    attention_backend: str = "flash"
    advantage_estimator: str = "gspo"
    eps_clip: float = 1e-4
    eps_clip_high: float = 2e-4
    use_tis: bool = True
    use_distributed_optimizer: bool = True
    optimizer_cpu_offload: bool = True
    overlap_cpu_optimizer_d2h_h2d: bool = True
    use_precision_aware_optimizer: bool = True
    sglang_enable_dp_attention: bool = True
    sglang_dp_size: int | None = 2
    sglang_ep_size: int | None = 8
    sglang_enable_dp_lm_head: bool = True
    sglang_moe_dense_tp_size: int = 1
    sglang_attention_backend: str | None = "triton"
    sglang_moe_runner_backend: str | None = "flashinfer_trtllm_routed"
    sglang_disable_flashinfer_autotune: bool = True
    sglang_disable_cuda_graph: bool = True
    balance_data: bool = True
    skip_eval_before_train: bool = True

    def __post_init__(self) -> None:
        if self.rollout_stop_token_ids is None:
            object.__setattr__(self, "rollout_stop_token_ids", [151329, 151336, 151338])
