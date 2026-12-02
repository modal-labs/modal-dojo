import pytest

from modal_dojo import (
    DeepSeek_V4_1_Flash_LoRA_Recipe,
    GLM_5_3_Flash_LoRA_256k_Recipe,
    GLM_5_3_Flash_LoRA_Recipe,
    Kimi_K3_LoRA_64k_Recipe,
    Qwen3_5_4B_Miles_Recipe,
    Qwen3_8_27B_Miles_LoRA_Recipe,
)
from modal_dojo.common import launcher_helpers as shared
from modal_dojo.frameworks.miles import launcher
from modal_dojo.train_recipes.miles_recipe.recipe import MilesRecipe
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


def test_miles_sends_trainer_caches_to_the_sglang_cache():
    assert (
        launcher._kernel_cache_environment(MilesRecipe()) == MilesRecipe().environment
    )
    recipe = MilesRecipe(
        kernel_cache=True, environment={"TILELANG_CACHE_DIR": "/tmp/tilelang"}
    )
    assert launcher._kernel_cache_environment(recipe) == {
        "TRITON_CACHE_DIR": "/root/.cache/sglang/triton",
        "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/sglang/inductor",
        "TILELANG_CACHE_DIR": "/tmp/tilelang",
        "TRITON_CACHE_AUTOTUNING": "1",
    }
    assert "--kernel-cache" not in recipe.cli_args()


def test_sglang_cache_volume_is_named_after_the_image_tag(monkeypatch):
    monkeypatch.setattr(launcher.Volume, "from_name", lambda name, **_: name)
    image = "modalresearch/miles:dojo-dev-202609251434-1@sha256:57d2"
    assert (
        launcher._sglang_cache_volume(image) == "sglang-cache-dojo-dev-202609251434-1"
    )


@pytest.mark.parametrize(
    "recipe_cls",
    [
        Kimi_K3_LoRA_64k_Recipe,
        GLM_5_3_Flash_LoRA_Recipe,
        GLM_5_3_Flash_LoRA_256k_Recipe,
        DeepSeek_V4_1_Flash_LoRA_Recipe,
        Qwen3_5_4B_Miles_Recipe,
        Qwen3_8_27B_Miles_LoRA_Recipe,
    ],
)
def test_recipes_use_the_kernel_cache_setting(recipe_cls):
    recipe = recipe_cls()
    assert recipe.kernel_cache
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TILELANG_CACHE_DIR"):
        assert key not in recipe.environment


def test_image_files_are_restored_onto_the_volume(tmp_path, monkeypatch):
    image, volume = tmp_path / "image", tmp_path / "volume"
    image.mkdir()
    (image / "kernels.lock").write_text("lock")
    (volume / "triton").mkdir(parents=True)
    monkeypatch.setattr(launcher, "_SGLANG_IMAGE_CACHE", str(image))
    monkeypatch.setattr(launcher, "SGLANG_CACHE_PATH", volume)
    launcher._restore_image_sglang_cache()
    assert (volume / "kernels.lock").read_text() == "lock"
    assert (volume / "triton").is_dir()
