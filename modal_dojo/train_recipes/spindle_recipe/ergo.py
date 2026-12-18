"""Amazon Ergo SpindleRecipe presets."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from modal_dojo.common.dataset import DatasetConfig

from .recipe import SpindleRecipe


def ergo_lora_256k(
    dataset: DatasetConfig, reward_fn: Callable[[str, Any], float], **config
) -> SpindleRecipe:
    """Rank-32 LoRA RL at 256K context, sampling the next steps while one trains.

    ``batch_size`` and ``group_size`` set prompts per step and samples per prompt.
    Other keywords override ``rl_train.Config`` fields or ``SpindleRecipe`` options.
    """
    # chz and tinker-cookbook come with the optional spindle extra.
    import chz
    from tinker_cookbook.rl import train as rl_train

    from modal_dojo.frameworks.spindle.ergo import MODEL_NAME, RENDERER_NAME
    from modal_dojo.tinker import rl_dataset_builder

    model_name = config.pop("model_name", MODEL_NAME)
    renderer_name = config.pop("renderer_name", RENDERER_NAME)
    batch_size = config.pop("batch_size", 8)
    recipe_keys = inspect.signature(SpindleRecipe).parameters.keys() - chz.chz_fields(
        rl_train.Config
    )
    recipe_options = {"context_length": 262144}
    recipe_options.update(
        (name, config.pop(name)) for name in list(config) if name in recipe_keys
    )
    train_config = rl_train.Config(
        **{
            "model_name": model_name,
            "renderer_name": renderer_name,
            "recipe_name": "ergo_lora_256k",
            "log_path": "/tmp/ergo_lora_256k",
            "dataset_builder": rl_dataset_builder(
                dataset,
                model_name=model_name,
                renderer_name=renderer_name,
                batch_size=batch_size,
                group_size=config.pop("group_size", 8),
                reward_fn=reward_fn,
            ),
            "lora_rank": 32,
            "learning_rate": 1e-5,
            # Leaves 16K of the context for the prompt.
            "max_tokens": 245760,
            "loss_fn": "ppo",
            "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
            "async_config": rl_train.AsyncConfig(
                max_steps_off_policy=3, groups_per_batch=batch_size
            ),
            **config,
        }
    )
    return SpindleRecipe(train_config, **recipe_options)
