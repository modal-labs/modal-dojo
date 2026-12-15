"""Unit tests for Modal-native Stitch integration in Miles recipes and launcher."""

from __future__ import annotations

import sys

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


def test_stitch_v100_flag_and_env_adaptations():
    # Non-Stitch pre-1.0 pinned recipes remain untouched.
    legacy = MilesRecipe(
        docker_image="radixark/miles:dev-202609151226",
        sglang_disable_cuda_graph=True,
        sglang_enable_dp_attention=True,
        sglang_dp_size=4,
        sglang_cuda_graph_bs=[1, 2],
        sglang_tool_call_parser="qwen25",
    )
    legacy_cli = legacy.cli_args()
    assert "--sglang-disable-cuda-graph" in legacy_cli
    assert "--sglang-disable-decode-cuda-graph" not in legacy_cli
    assert "--sglang-enable-dp-attention" in legacy_cli
    assert "--sglang-dp-size" in legacy_cli
    assert "--sglang-cuda-graph-bs" in legacy_cli

    # Stitch recipes run SGLang v1.0.0 + Miles #5130 and translate removed flags/envs.
    v100 = MilesRecipe(
        colocate=False,
        stitch=True,
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
        sglang_disable_cuda_graph=True,
        sglang_enable_dp_attention=True,
        sglang_dp_size=4,
        sglang_cuda_graph_bs=[1, 2, 4],
        sglang_tool_call_parser="qwen25",
        sglang_attention_backend="nsa",
        environment={
            **MilesRecipe().environment,
            "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
            "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "shared",
        },
    )
    cli = v100.cli_args()
    assert "--sglang-disable-cuda-graph" not in cli
    assert stitch.adapt_v100_extra_config({"rollout_max_context_len": 65536}) == {
        "max_seq_len": 65536
    }
    qwen_cli = Qwen3_8_27B_Miles_LoRA_Recipe().cli_args()
    assert "--rollout-max-context-len" not in qwen_cli
    assert qwen_cli[qwen_cli.index("--max-seq-len") + 1] == "131072"
    assert "--sglang-disable-decode-cuda-graph" in cli
    assert "--sglang-disable-prefill-cuda-graph" in cli
    assert "--sglang-enable-dp-attention" not in cli
    assert "--sglang-dp-size" not in cli
    assert cli[cli.index("--sglang-attn-dp-size") + 1] == "4"
    assert "--sglang-cuda-graph-bs" not in cli
    cg_idx = cli.index("--sglang-cuda-graph-bs-decode")
    assert cli[cg_idx + 1 : cg_idx + 4] == ["1", "2", "4"]
    assert cli[cli.index("--sglang-tool-call-parser") + 1] == "qwen"
    assert cli[cli.index("--sglang-attention-backend") + 1] == "dsa"
    assert (
        cli[cli.index("--sglang-engram-config") + 1]
        == '{"placement": "cpu", "replication": "per_node"}'
    )

    sanitized = stitch.sanitize_v100_env(v100.environment)
    assert "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE" not in sanitized
    assert "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT" not in sanitized
    assert sanitized["PYTHONPATH"] == "/root/Megatron-LM/"

    # Multi-node engine (>8 GPUs) cannot share a per-node memfd for Engram CPU tables.
    wide = MilesRecipe(
        colocate=False,
        stitch=True,
        actor_num_gpus_per_node=8,
        rollout_num_gpus=16,
        rollout_num_gpus_per_engine=16,
        environment={
            **MilesRecipe().environment,
            "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "1",
            "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": "shared",
        },
    )
    wide_cli = wide.cli_args()
    assert (
        wide_cli[wide_cli.index("--sglang-engram-config") + 1]
        == '{"placement": "cpu", "replication": "none"}'
    )

    # Disabled host table env var is stripped and emits no --sglang-engram-config.
    gpu_engram = MilesRecipe(
        colocate=False,
        stitch=True,
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
        environment={
            **MilesRecipe().environment,
            "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": "0",
        },
    )
    assert "--sglang-engram-config" not in gpu_engram.cli_args()
    assert "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE" not in stitch.sanitize_v100_env(
        gpu_engram.environment
    )

    # sglang_dp_size > 1 without sglang_enable_dp_attention fails fast on Stitch.
    with pytest.raises(DojoConfigError, match="sglang_attn_dp_size"):
        MilesRecipe(
            colocate=False,
            stitch=True,
            actor_num_gpus_per_node=4,
            rollout_num_gpus=4,
            rollout_num_gpus_per_engine=4,
            sglang_dp_size=4,
        )

    # extra_config adaptation translates deprecated keys before YAML serialization.
    adapted = stitch.adapt_v100_extra_config(
        {
            "sglang_disable_cuda_graph": True,
            "sglang_enable_dp_attention": True,
            "sglang_dp_size": 4,
            "sglang_tool_call_parser": "glm45",
            "sglang_attention_backend": "compressed",
            "sglang_moe_a2a_backend": "flashinfer",
        }
    )
    assert adapted == {
        "sglang_disable_decode_cuda_graph": True,
        "sglang_disable_prefill_cuda_graph": True,
        "sglang_attn_dp_size": 4,
        "sglang_tool_call_parser": "glm",
        "sglang_attention_backend": "dsv4",
        "sglang_moe_a2a_backend": "flashinfer_nvlink_one_sided",
    }


@pytest.mark.parametrize("takes_reachable_host", [True, False])
def test_engine_plan_runs_on_miles_with_and_without_reachable_host(
    monkeypatch, takes_reachable_host
):
    import types

    seen = {}

    def compute_new(args, *, host, reachable_host, **kwargs):
        seen.update(host=host, reachable_host=reachable_host)
        return {"host": host}

    def compute_old(args, *, host, **kwargs):
        # Older Miles has no such parameter: it must not be sent one.
        assert "reachable_host" not in kwargs
        seen.update(host=host)
        return {"host": host}

    args = types.SimpleNamespace(
        rollout_num_gpus_per_engine=8,
        sglang=types.SimpleNamespace(base_args={"tp_size": 8, "pp_size": 1}),
        fully_async=False,
    )
    modules = {
        "miles": types.ModuleType("miles"),
        "miles.backends": types.ModuleType("miles.backends"),
        "miles.backends.sglang_utils": types.ModuleType("miles.backends.sglang_utils"),
        "miles.backends.sglang_utils.server_args_utils": types.SimpleNamespace(
            server_args_to_argv=lambda server: ["--host", server["host"]]
        ),
        "miles.backends.sglang_utils.sglang_engine": types.SimpleNamespace(
            _compute_server_args=compute_new if takes_reachable_host else compute_old,
            compute_health_check_timeout_seconds=lambda pp_size: 30,
        ),
        "miles.ray": types.ModuleType("miles.ray"),
        "miles.ray.specs": types.ModuleType("miles.ray.specs"),
        "miles.ray.specs.inference": types.SimpleNamespace(
            compute_inference_engine_env_vars=lambda args, **kwargs: {"A": "1"}
        ),
        "miles.utils": types.ModuleType("miles.utils"),
        "miles.utils.arguments": types.SimpleNamespace(parse_args=lambda: args),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "argv", list(sys.argv))

    _, engine_env, gpus = stitch._launch_from_miles(
        ["--rollout-num-gpus-per-engine", "8"]
    )

    assert (engine_env, gpus) == ({"A": "1"}, 8)
    expected = {"host": "127.0.0.1"}
    if takes_reachable_host:
        expected["reachable_host"] = "127.0.0.1"
    assert seen == expected
