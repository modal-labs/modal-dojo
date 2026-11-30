import json

import pytest

from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe
from modal_dojo.train_recipes.slime_recipe.recipe import SlimeRecipe


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
def test_kernel_cache_sets_the_triton_cache_env_vars(recipe_cls):
    assert recipe_cls()._fields().get("train_env_vars") is None
    env = recipe_cls(kernel_cache=True, gpu_type="H200")._fields()["train_env_vars"]
    assert env == {
        "TRITON_CACHE_DIR": "/checkpoints/.kernel-cache/h200/triton",
        "TRITON_CACHE_AUTOTUNING": "1",
    }
    args = recipe_cls(kernel_cache=True).cli_args()
    assert "--kernel-cache" not in args
    assert "TRITON_CACHE_DIR" in json.loads(args[args.index("--train-env-vars") + 1])


@pytest.mark.parametrize("recipe_cls", [SlimeRecipe, MilesRecipe])
@pytest.mark.parametrize(
    "given",
    [
        {"TRITON_CACHE_DIR": "/tmp/t", "A": "1"},
        '{"TRITON_CACHE_DIR": "/tmp/t", "A": "1"}',
    ],
)
def test_given_train_env_vars_win(recipe_cls, given):
    env = recipe_cls(kernel_cache=True, train_env_vars=given)._fields()[
        "train_env_vars"
    ]
    assert env == {
        "TRITON_CACHE_DIR": "/tmp/t",
        "TRITON_CACHE_AUTOTUNING": "1",
        "A": "1",
    }
