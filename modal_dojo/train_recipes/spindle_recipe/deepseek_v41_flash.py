"""DeepSeek-V4.1-Flash SpindleRecipe presets."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from modal_dojo.common.dataset import DatasetConfig

from .recipe import SpindleRecipe


def deepseek_v41_flash_1017_lora_32k(
    dataset: DatasetConfig, reward_fn: Callable[[str, Any], float], **config
) -> SpindleRecipe:
    """Rank-32 LoRA GRPO at 32K context with ``DeepSeek_V4_1_Flash_LoRA_Recipe``'s defaults.

    ``batch_size`` and ``group_size`` set prompts per step and samples per prompt.
    Other keywords override ``rl_train.Config`` fields or ``SpindleRecipe`` options.
    """
    # chz and tinker-cookbook come with the optional spindle extra.
    import chz
    from tinker_cookbook.rl import train as rl_train

    from modal_dojo.tinker import rl_dataset_builder

    model_name = config.pop("model_name", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
    renderer_name = config.pop("renderer_name", "deepseekv4_1")
    recipe_keys = inspect.signature(SpindleRecipe).parameters.keys() - chz.chz_fields(
        rl_train.Config
    )
    recipe_options = {"context_length": 32768}
    recipe_options.update(
        (name, config.pop(name)) for name in list(config) if name in recipe_keys
    )
    train_config = rl_train.Config(
        **{
            "model_name": model_name,
            "renderer_name": renderer_name,
            "recipe_name": "deepseek_v41_flash_1017_lora_32k",
            "log_path": "/tmp/deepseek_v41_flash_1017_lora_32k",
            "dataset_builder": rl_dataset_builder(
                dataset,
                model_name=model_name,
                renderer_name=renderer_name,
                batch_size=config.pop("batch_size", 8),
                group_size=config.pop("group_size", 4),
                reward_fn=reward_fn,
            ),
            "lora_rank": 32,
            "learning_rate": 1e-4,
            "max_tokens": 28672,
            # Miles' PPO clip (eps_clip 0.2, eps_clip_high 0.28).
            "loss_fn": "ppo",
            "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
            **config,
        }
    )
    return SpindleRecipe(train_config, **recipe_options)
