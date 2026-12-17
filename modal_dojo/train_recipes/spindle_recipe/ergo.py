"""Amazon Ergo LoRA RL on Spindle."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from modal_dojo.common.dataset import DatasetConfig
from modal_dojo.train_recipes.spindle_recipe.recipe import SpindleRecipe


def ergo_lora_256k(
    dataset: DatasetConfig, reward_fn: Callable[[str, Any], float], **config
) -> SpindleRecipe:
    """Rank-32 LoRA RL on a 256K Amazon Ergo Spindle backend.

    Sampling and training overlap: each step trains on 8 groups of 8 samples,
    drawn from weights at most 3 steps old. ``config`` overrides
    tinker-cookbook ``rl_train.Config`` fields and ``SpindleRecipe`` options.
    """
    # chz and tinker-cookbook come with modal-dojo[spindle], which this package doesn't require.
    import chz
    from tinker_cookbook.rl.train import AsyncConfig, Config

    from modal_dojo.frameworks.spindle.ergo import MODEL_NAME, RENDERER_NAME
    from modal_dojo.tinker import rl_dataset_builder

    model_name = config.pop("model_name", MODEL_NAME)
    renderer_name = config.pop("renderer_name", RENDERER_NAME)
    batch_size = config.pop("batch_size", 8)
    group_size = config.pop("group_size", 8)
    recipe_keys = inspect.signature(SpindleRecipe).parameters.keys() - chz.chz_fields(
        Config
    )
    recipe_options = {"context_length": 262144}
    recipe_options.update(
        (name, config.pop(name)) for name in list(config) if name in recipe_keys
    )
    defaults = {
        "recipe_name": "dojo_ergo_lora_256k",
        "lora_rank": 32,
        "learning_rate": 1e-5,
        # Leaves 16K of the context for the prompt.
        "max_tokens": 245760,
        "loss_fn": "ppo",
        "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
        "async_config": AsyncConfig(
            max_steps_off_policy=3, groups_per_batch=batch_size
        ),
        "log_path": "/tmp/spindle-recipe",
    }
    return SpindleRecipe(
        Config(
            **{
                **defaults,
                **config,
                "model_name": model_name,
                "renderer_name": renderer_name,
                "dataset_builder": rl_dataset_builder(
                    dataset,
                    model_name=model_name,
                    renderer_name=renderer_name,
                    batch_size=batch_size,
                    group_size=group_size,
                    reward_fn=reward_fn,
                ),
            }
        ),
        **recipe_options,
    )
