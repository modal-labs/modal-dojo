"""Inkling-2-Mini full-parameter RL on Spindle."""

from __future__ import annotations

from typing import Any, Callable

from modal_dojo.common.dataset import DatasetConfig
from modal_dojo.train_recipes.spindle_recipe.recipe import SpindleRecipe

MODEL_NAME = "thinkingmachines/Inkling-2-Mini"
RENDERER_NAME = "tml_v0"


def inkling_2_mini_fft_64k(
    dataset: DatasetConfig, reward_fn: Callable[[str, Any], float], **config
) -> SpindleRecipe:
    """Full-parameter RL on a 64K Inkling-2-Mini Spindle backend.

    Defaults match ``Inkling_2_Mini_64k_Recipe``. ``config`` overrides any
    tinker-cookbook ``rl_train.Config`` field; ``rollout`` overrides the
    sampler pool, which keeps one warm replica per prompt in the batch.
    """
    # tinker-cookbook comes with modal-dojo[spindle], which this package doesn't require.
    from tinker_cookbook.rl.train import Config

    from modal_dojo.tinker import rl_dataset_builder

    model_name = config.pop("model_name", MODEL_NAME)
    renderer_name = config.pop("renderer_name", RENDERER_NAME)
    batch_size = config.pop("batch_size", 8)
    group_size = config.pop("group_size", 8)
    rollout = config.pop(
        "rollout",
        {
            "min_containers": batch_size,
            "max_containers": batch_size,
            "scaledown_window": 1800,
        },
    )
    defaults = {
        "recipe_name": "dojo_inkling_2_mini_fft_64k",
        "learning_rate": 1e-6,
        "max_tokens": 49152,
        "loss_fn": "ppo",
        "loss_fn_config": {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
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
        context_length=65536,
        parameterization="full",
        rollout=rollout,
    )
