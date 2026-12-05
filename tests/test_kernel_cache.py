from modal_dojo.common import launcher_helpers as shared
from modal_dojo.train_recipes.slime_recipe.recipe import SlimeRecipe


def test_kernel_cache_mounts_the_triton_cache_volume(monkeypatch):
    monkeypatch.setattr(shared.Volume, "from_name", lambda name, **_: name)
    _, _, volumes = shared.create_training_volumes(None, volume_prefix="run")
    assert "/root/.triton/cache" not in volumes
    _, _, volumes = shared.create_training_volumes(
        None, volume_prefix="run", kernel_cache=True
    )
    assert volumes["/root/.triton/cache"] == "triton-cache"


def test_kernel_cache_keeps_triton_on_the_volume():
    assert shared.training_environment(SlimeRecipe()) == SlimeRecipe().environment
    recipe = SlimeRecipe(kernel_cache=True)
    assert shared.training_environment(recipe) == {
        **SlimeRecipe().environment,
        "TRITON_CACHE_DIR": "/root/.triton/cache",
        "TRITON_CACHE_AUTOTUNING": "1",
    }
    assert "--kernel-cache" not in recipe.cli_args()


def test_recipe_environment_wins():
    recipe = SlimeRecipe(
        kernel_cache=True, environment={"TRITON_CACHE_AUTOTUNING": "0"}
    )
    assert shared.training_environment(recipe) == {
        "TRITON_CACHE_DIR": "/root/.triton/cache",
        "TRITON_CACHE_AUTOTUNING": "0",
    }
