"""Unit tests for Modal-native Stitch integration in Miles recipes and launcher."""

from __future__ import annotations

import modal
import pytest

from modal_dojo.common.errors import DojoConfigError
from modal_dojo.frameworks.miles import stitch
from modal_dojo.train_recipes.miles_recipe.qwen3_8_27b import (
    Qwen3_8_27B_Miles_LoRA_Recipe,
)
from modal_dojo.train_recipes.miles_recipe.recipe import (
    _DEFAULT_MILES_DOCKER_IMAGE,
    MilesRecipe,
)


def test_extra_config_and_trainer_env_for_gpu_delta_and_disk_lora():
    gpu_delta = stitch.extra_config(
        "https://ctrl.us-east.modal.run",
        "/data/run-1/versions",
        transfer_mode="gpu-delta",
    )
    assert gpu_delta == {
        "rollout_external_url": "https://ctrl.us-east.modal.run",
        "update_weight_transfer_mode": "gpu-delta",
        "update_weight_disk_dir": "/data/run-1/versions",
        "custom_update_weight_post_write_path": "stitch.trainer.commit_versions",
    }
    assert "rollout_external_control_url" not in gpu_delta

    disk_lora = stitch.extra_config(
        "https://ctrl.us-east.modal.run",
        "/data/run-1/versions",
        transfer_mode="disk-lora",
    )
    assert disk_lora == {
        "rollout_external_url": "https://ctrl.us-east.modal.run",
        "update_weight_transfer_mode": "disk-lora",
        "update_weight_disk_dir": stitch.DISK_LORA_STAGING_DIR,
        "custom_update_weight_post_write_path": "stitch.trainer.upload_versions",
    }

    env = stitch.trainer_env(
        "my-data-vol",
        versions="/data/run-1/versions",
        versions_mount="/data",
        transfer_mode="disk-lora",
        environ={
            "MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-stitch.ws-stitch",
            "MODAL_KEY": "wk-customer",
            "MODAL_SECRET": "ws-customer",
        },
    )
    assert env == {
        "MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-stitch.ws-stitch",
        "STITCH_VERSIONS_VOLUME": "my-data-vol",
        "STITCH_VERSIONS_PREFIX": "run-1/versions",
    }

    fallback = stitch.trainer_env(
        "my-data-vol",
        versions="/data/run-1/versions",
        versions_mount="/data",
        transfer_mode="gpu-delta",
        environ={"MODAL_KEY": "wk-dojo", "MODAL_SECRET": "ws-dojo"},
    )
    assert fallback == {
        "MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-dojo.ws-dojo",
        "STITCH_VERSIONS_VOLUME": "my-data-vol",
    }


def test_proxy_auth_secrets_avoids_modal_key_collision_and_fails_fast(monkeypatch):
    monkeypatch.setattr(modal.Secret, "from_dict", staticmethod(lambda d: d))
    for var in (
        "MILES_ROLLOUT_EXTERNAL_API_KEY",
        "MODAL_PROXY_TOKEN",
        "MODAL_PROXY_TOKEN_ID",
        "MODAL_PROXY_TOKEN_SECRET",
        "MODAL_KEY",
        "MODAL_SECRET",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Explicit MILES_ROLLOUT_EXTERNAL_API_KEY wins.
    monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "wk-direct.ws-direct")
    monkeypatch.setenv("MODAL_PROXY_TOKEN", "wk-official.ws-official")
    monkeypatch.setenv("MODAL_KEY", "wk-dojo")
    monkeypatch.setenv("MODAL_SECRET", "ws-dojo")
    assert stitch.proxy_auth_secrets() == [
        {"MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-direct.ws-direct"}
    ]

    # 2. Official Modal proxy token env vars work without clobbering MODAL_KEY.
    monkeypatch.delenv("MILES_ROLLOUT_EXTERNAL_API_KEY")
    assert stitch.proxy_auth_secrets() == [
        {"MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-official.ws-official"}
    ]

    monkeypatch.delenv("MODAL_PROXY_TOKEN")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-id")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-sec")
    assert stitch.proxy_auth_secrets() == [
        {"MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-id.ws-sec"}
    ]

    # 3. Dojo proxy auth is injected strictly as MILES_ROLLOUT_EXTERNAL_API_KEY.
    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID")
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET")
    monkeypatch.setattr("modal_dojo.common.config.load_proxy_auth", lambda: True)
    result = stitch.proxy_auth_secrets()
    assert result == [{"MILES_ROLLOUT_EXTERNAL_API_KEY": "wk-dojo.ws-dojo"}]
    assert "MODAL_KEY" not in result[0]

    # 4. Missing proxy auth fails fast with Dojo's setup instruction.
    monkeypatch.delenv("MODAL_KEY")
    monkeypatch.delenv("MODAL_SECRET")
    monkeypatch.setattr("modal_dojo.common.config.load_proxy_auth", lambda: False)
    with pytest.raises(DojoConfigError, match="modal-dojo set-proxy-auth"):
        stitch.proxy_auth_secrets()


def test_miles_recipe_stitch_validation_and_qwen3_8_27b_migration():
    recipe = Qwen3_8_27B_Miles_LoRA_Recipe()
    assert recipe.stitch is True
    assert recipe.colocate is False
    assert recipe.docker_image == stitch.DEFAULT_DOCKER_IMAGE
    assert recipe.miles_git_ref == stitch.DEFAULT_MILES_GIT_REF
    assert recipe.sglang_git_ref == stitch.DEFAULT_SGLANG_GIT_REF
    assert stitch.weight_transfer_mode(recipe) == "disk-lora"
    assert recipe.gpu_allocation.total_gpus == 8
    assert recipe.gpu_allocation.total_nodes == 1
    assert recipe.gpu_allocation.rollout_engines == 2

    # Non-Stitch default recipe stays on Dojo's default docker without overlays.
    plain = MilesRecipe()
    assert plain.stitch is False
    assert plain.docker_image == _DEFAULT_MILES_DOCKER_IMAGE
    assert plain.miles_git_ref is None
    assert plain.sglang_git_ref is None

    # Enabling Stitch on default docker auto-populates Stitch's matched bundle.
    auto = MilesRecipe(
        colocate=False,
        stitch=True,
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
    )
    assert auto.docker_image == stitch.DEFAULT_DOCKER_IMAGE
    assert auto.miles_git_ref == stitch.DEFAULT_MILES_GIT_REF
    assert auto.sglang_git_ref == stitch.DEFAULT_SGLANG_GIT_REF

    # local_miles overrides miles_git_ref while still getting Stitch's image + sglang ref.
    local = MilesRecipe(
        colocate=False,
        stitch=True,
        local_miles="/tmp/miles",
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
    )
    assert local.docker_image == stitch.DEFAULT_DOCKER_IMAGE
    assert local.miles_git_ref is None
    assert local.sglang_git_ref == stitch.DEFAULT_SGLANG_GIT_REF

    # Explicit custom docker + explicit refs are preserved verbatim.
    custom = MilesRecipe(
        colocate=False,
        stitch=True,
        docker_image="radixark/miles:custom-test",
        miles_git_ref="modal-projects/miles@custom-miles",
        sglang_git_ref="modal-projects/sglang@custom-sglang",
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
    )
    assert custom.docker_image == "radixark/miles:custom-test"
    assert custom.miles_git_ref == "modal-projects/miles@custom-miles"
    assert custom.sglang_git_ref == "modal-projects/sglang@custom-sglang"

    # Custom/older docker without explicit compatible refs fails fast.
    with pytest.raises(DojoConfigError, match="custom docker_image"):
        MilesRecipe(
            colocate=False,
            stitch=True,
            docker_image="modalresearch/miles:older-image",
            actor_num_gpus_per_node=4,
            rollout_num_gpus=4,
            rollout_num_gpus_per_engine=4,
        )

    with pytest.raises(DojoConfigError, match="colocate=False"):
        MilesRecipe(colocate=True, stitch=True)

    with pytest.raises(DojoConfigError, match="eval_interval"):
        MilesRecipe(
            colocate=False,
            stitch=True,
            eval_interval=5,
            actor_num_gpus_per_node=4,
            rollout_num_gpus=4,
            rollout_num_gpus_per_engine=4,
        )

    with pytest.raises(DojoConfigError, match="stitch_max_engines"):
        MilesRecipe(
            colocate=False,
            stitch=True,
            stitch_autoscale=True,
            stitch_max_engines=1,
            actor_num_gpus_per_node=8,
            rollout_num_gpus=8,
            rollout_num_gpus_per_engine=4,
        )
