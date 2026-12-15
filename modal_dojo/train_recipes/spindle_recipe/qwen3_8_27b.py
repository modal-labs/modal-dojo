"""Qwen3.8-27B rank-16 LoRA RL at a 131k context on Spindle."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from modal_dojo.common.dataset import DatasetConfig
from modal_dojo.train_recipes.spindle_recipe.recipe import SpindleRecipe

MODEL_NAME = "Qwen/Qwen3.8-27B"


def qwen3_8_27b_lora_128k(
    dataset: DatasetConfig, reward_fn: Callable[[str, Any], float], **config
) -> SpindleRecipe:
    """Qwen3.8-27B rank-16 LoRA RL, sized like ``Qwen3_8_27B_Miles_LoRA_Recipe``.

    Each step samples 8 responses for each of 4 prompts, up to 32,768 tokens
    each, and trains with learning rate 1e-4 and PPO clipping at 0.8 and 1.28.
    ``config`` overrides any tinker-cookbook ``rl_train.Config`` field.
    """
    # tinker-cookbook comes with the optional spindle extra.
    from tinker_cookbook.rl import train as rl_train

    from modal_dojo.tinker import rl_dataset_builder

    renderer_name = config.get("renderer_name", "qwen3_8_xhigh_reasoning")
    defaults = dict(
        model_name=MODEL_NAME,
        renderer_name=renderer_name,
        recipe_name="dojo_spindle_qwen3_8_27b_lora_128k",
        log_path="/tmp/spindle-recipe",
        lora_rank=16,
        learning_rate=1e-4,
        max_tokens=32768,
        loss_fn="ppo",
        loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.28},
        dataset_builder=rl_dataset_builder(
            dataset,
            model_name=MODEL_NAME,
            renderer_name=renderer_name,
            batch_size=4,
            group_size=8,
            reward_fn=reward_fn,
        ),
    )
    return SpindleRecipe(
        rl_train.Config(**{**defaults, **config}), context_length=131072
    )
