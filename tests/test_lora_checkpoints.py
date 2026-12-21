"""LoRA checkpoints: listing, PEFT conversion reuse, and serving on the base model."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from types import ModuleType
from unittest.mock import MagicMock, patch

import modal
import pytest

from modal_dojo import CustomDeployment
from modal_dojo.common import checkpoint as checkpoint_mod
from modal_dojo.common.checkpoint import (
    Checkpoint,
    CheckpointType,
    convert_megatron_checkpoint_to_hf,
    convert_native_lora_checkpoint_to_peft,
)
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.framework import Framework
from modal_dojo.common.models import ModelConfig
from modal_dojo.common.run import TrainingRun, set_checkpoint_location
from modal_dojo.common.train import _megatron_load_dir
from modal_dojo.deploy_recipes.sglang_recipe import SglangRecipe
from modal_dojo.deploy_recipes.sglang_recipe.serve_sglang import (
    build_sglang_serve_app,
)
from modal_dojo.deploy_recipes.vllm_recipe import VllmRecipe
from modal_dojo.frameworks.miles.modal_helpers import beam_checkpoint
from modal_dojo.remote import serving

_SHARD_SIZE = 100


@dataclass
class _Entry:
    path: str
    size: int = 0
    mtime: float = 1.0
    is_directory: bool = False

    def is_dir(self) -> bool:
        return self.is_directory


class FakeCheckpointVolume:
    """A recursive listing plus readable files, like ``modal.Volume``."""

    def __init__(self, entries: list[_Entry], files: dict[str, bytes]) -> None:
        self.entries = entries
        self.files = files

    def iterdir(self, path: str, *, recursive: bool = False):
        assert recursive
        prefix = f"{path.rstrip('/')}/"
        return [entry for entry in self.entries if entry.path.startswith(prefix)]

    def read_file(self, path: str):
        if path not in self.files:
            raise FileNotFoundError(path)
        return [self.files[path]]


def _manifest(world_size: int = 2) -> dict:
    return {
        "world_size": world_size,
        "iteration": 2,
        "files": {
            f"adapter/{prefix}{rank}.pt": _SHARD_SIZE
            for rank in range(world_size)
            for prefix in ("adapter_megatron_rank", "training_state_rank")
        },
    }


def _lora_iter(name: str, *, shard_size: int = _SHARD_SIZE) -> tuple[list, dict]:
    root = f"run-1/{name}"
    entries = [
        _Entry(root, is_directory=True),
        _Entry(f"{root}/adapter", is_directory=True),
        _Entry(f"{root}/{beam_checkpoint.MARKER}", size=10),
        _Entry(f"{root}/adapter/META.json", size=10),
    ] + [
        _Entry(f"{root}/{file}", size=shard_size if i == 0 else _SHARD_SIZE)
        for i, file in enumerate(_manifest()["files"])
    ]
    return entries, {
        f"{root}/{beam_checkpoint.MARKER}": json.dumps(_manifest()).encode()
    }


def _run(monkeypatch, entries: list, files: dict) -> TrainingRun:
    files = {"run-1/latest_checkpointed_iteration.txt": b"2\n", **files}
    volume = FakeCheckpointVolume(entries, files)
    monkeypatch.setattr(checkpoint_mod.Volume, "from_name", lambda *a, **k: volume)
    run = TrainingRun(
        training_run_id="run-1",
        framework=Framework.MILES,
        config={},
        app_name="miles",
        source_model=ModelConfig(model_name="org/base", model_path="/hf/base"),
    )
    set_checkpoint_location(
        run,
        checkpoint_dir="/checkpoints/run-1",
        checkpoints_volume_name="miles-checkpoints",
        checkpoints_mount_path="/checkpoints",
    )
    return run


def test_run_lists_a_complete_lora_adapter(monkeypatch, fake_volume) -> None:
    entries, files = _lora_iter("iter_0000002")
    run = _run(monkeypatch, entries, files)

    [checkpoint] = run.checkpoints()

    assert checkpoint.checkpoint_type is CheckpointType.lora
    assert checkpoint.name == "iter_0000002"
    assert checkpoint.path == "/checkpoints/run-1/iter_0000002/adapter"
    assert checkpoint.checkpoints_volume_name == "miles-checkpoints"
    # An adapter is served on its base model, so run.model keeps the base.
    assert run.model.model_path == "/hf/base"


@pytest.mark.parametrize(
    "case",
    ["short_shard", "no_marker", "past_tracker"],
)
def test_run_hides_incomplete_lora_adapters(monkeypatch, fake_volume, case) -> None:
    name = "iter_0000003" if case == "past_tracker" else "iter_0000002"
    entries, files = _lora_iter(
        name, shard_size=_SHARD_SIZE - 1 if case == "short_shard" else _SHARD_SIZE
    )
    if case == "no_marker":
        entries = [e for e in entries if not e.path.endswith(beam_checkpoint.MARKER)]
        files = {}
    run = _run(monkeypatch, entries, files)

    assert run.checkpoints() == []


def test_adapter_completeness_is_shared_with_resume(tmp_path) -> None:
    root = tmp_path / "iter_0000002"
    (root / "adapter").mkdir(parents=True)
    for name, size in _manifest()["files"].items():
        (root / name).write_bytes(b"x" * size)
    (root / beam_checkpoint.MARKER).write_text(json.dumps(_manifest()))
    assert beam_checkpoint.complete_checkpoint(str(root))

    (root / "adapter/adapter_megatron_rank1.pt").write_bytes(b"x")
    assert not beam_checkpoint.complete_checkpoint(str(root))
    assert not beam_checkpoint.adapter_files_complete(_manifest(), {})


def _lora_checkpoint() -> Checkpoint:
    return Checkpoint(
        checkpoint_type=CheckpointType.lora,
        name="iter_0000002",
        path="/checkpoints/run-1/iter_0000002/adapter",
        timestamp=1.0,
        training_run_id="run-1",
        checkpoints_volume_name="miles-checkpoints",
        checkpoints_mount_path="/checkpoints",
    )


def test_conversion_is_reused_once_its_marker_exists(monkeypatch) -> None:
    marker = f"run-1/iter_0000002/adapter_hf/{checkpoint_mod._CONVERT_COMPLETE_MARKER}"
    monkeypatch.setattr(
        checkpoint_mod.Volume,
        "from_name",
        lambda *a, **k: FakeCheckpointVolume([], {marker: b""}),
    )
    monkeypatch.setattr(
        modal, "App", MagicMock(side_effect=AssertionError("converted again"))
    )

    path = convert_native_lora_checkpoint_to_peft(
        _lora_checkpoint().path, ModelConfig(model_name="org/base"), "miles-checkpoints"
    )

    assert path == "/checkpoints/run-1/iter_0000002/adapter_hf"


def test_conversion_runs_without_its_marker(monkeypatch) -> None:
    monkeypatch.setattr(
        checkpoint_mod.Volume, "from_name", lambda *a, **k: FakeCheckpointVolume([], {})
    )
    monkeypatch.setattr(checkpoint_mod, "dojo_volume", lambda name: name)
    monkeypatch.setattr(modal, "App", MagicMock(side_effect=RuntimeError("convert")))

    with pytest.raises(RuntimeError, match="convert"):
        convert_native_lora_checkpoint_to_peft(
            _lora_checkpoint().path,
            ModelConfig(model_name="org/base"),
            "miles-checkpoints",
        )


def _launch_lora(recipe=None, checkpoint=None) -> tuple[CustomDeployment, dict]:
    captured: dict = {}
    fake_app = MagicMock()
    fake_app.app_id = "ap-test"

    def _capture_build(**kwargs):
        captured.update(kwargs)
        return fake_app

    with (
        patch(
            "modal_dojo.common.deployment.convert_native_lora_checkpoint_to_peft",
            return_value="/checkpoints/run-1/iter_0000002/adapter_hf",
        ) as convert,
        patch(
            "modal_dojo.deploy_recipes.sglang_recipe.serve_sglang.build_sglang_serve_app",
            side_effect=_capture_build,
        ),
        patch(
            "modal_dojo.common.deployment._run_coro",
            return_value="https://example.modal.run",
        ),
    ):
        deployment = CustomDeployment.launch(
            ModelConfig(model_name="org/base", model_path="/hf/base"),
            checkpoint or _lora_checkpoint(),
            recipe=recipe or SglangRecipe(),
        )
    captured["converted"] = convert.called
    return deployment, captured


def test_launch_serves_the_adapter_on_its_base_model() -> None:
    deployment, captured = _launch_lora()

    assert captured["model_path"] == "/hf/base"
    assert captured["lora_adapter"] == (
        "iter_0000002",
        "/checkpoints/run-1/iter_0000002/adapter_hf",
    )
    assert captured["checkpoints_volume"] == "miles-checkpoints"
    assert captured["checkpoints_mount_path"] == "/checkpoints"
    # Its own app, so the base model's "base-serve" deployment is untouched.
    assert captured["app_name"].startswith("base-")
    assert captured["app_name"] != "base-serve"
    assert deployment.served_model_name == "base"
    assert deployment.request_model == "base:iter_0000002"


def test_launch_refuses_a_lora_checkpoint_without_sglang() -> None:
    with pytest.raises(DojoConfigError, match="SglangRecipe"):
        _launch_lora(VllmRecipe())


def test_chat_requests_the_adapter(monkeypatch) -> None:
    from modal_dojo.common import deployment as deployment_module

    body = {}

    def post(url, *, json, timeout, headers):
        body.update(json)
        response = MagicMock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        return response

    import requests

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(deployment_module, "_modal_proxy_auth_headers", dict)
    deployment = CustomDeployment.model_construct(
        deployment_id="test",
        served_model_name="base",
        adapter_name="iter_0000002",
        url="https://example.test",
    )

    deployment.chat([{"role": "user", "content": "hi"}])

    assert body["model"] == "base:iter_0000002"


def test_sglang_app_loads_the_adapter_and_warms_it(monkeypatch) -> None:
    captured: dict = {}

    class FakeApp:
        def __init__(self, *_args, **_kwargs):
            pass

        def server(self, **kwargs):
            captured.update(kwargs)
            return lambda cls: cls

    with (
        patch("modal.App", FakeApp),
        patch("modal.Image"),
        patch("modal.Volume"),
        patch("modal_dojo.common.hf_secrets", return_value=[]),
    ):
        build_sglang_serve_app(
            recipe=SglangRecipe(min_containers=1, scaledown_window=1200),
            app_name="base-lora-serve",
            model_path="/hf/base",
            served_model_name="base",
            checkpoints_volume="miles-checkpoints",
            checkpoints_mount_path="/checkpoints",
            lora_adapter=("iter_0000002", "/checkpoints/run-1/iter_0000002/adapter_hf"),
        )

    spec = json.loads(captured["env"][serving.SERVE_SPEC_ENV])
    assert spec["server_args"]["--enable-lora"] == ""
    assert spec["server_args"]["--lora-paths"] == (
        "iter_0000002=/checkpoints/run-1/iter_0000002/adapter_hf"
    )
    assert spec["request_model"] == "base:iter_0000002"
    assert captured["min_containers"] == 1
    assert captured["scaledown_window"] == 1200


def test_lora_checkpoints_are_not_full_weights() -> None:
    with pytest.raises(DojoConfigError, match=r"CustomDeployment\.launch"):
        convert_megatron_checkpoint_to_hf(
            _lora_checkpoint(), ModelConfig(model_name="org/base")
        )
    with pytest.raises(DojoConfigError, match="lora_adapter_path"):
        _megatron_load_dir(_lora_checkpoint())


def test_an_exported_peft_adapter_is_served_as_is() -> None:
    checkpoint = Checkpoint.from_volume(
        "exported-checkpoints", "run-7/iter_0000199/adapter"
    )

    assert checkpoint.checkpoint_type is CheckpointType.peft
    assert checkpoint.name == "iter_0000199"
    assert checkpoint.path == "/checkpoints/run-7/iter_0000199/adapter"

    deployment, captured = _launch_lora(checkpoint=checkpoint)

    assert captured["converted"] is False
    assert captured["lora_adapter"] == (
        "iter_0000199",
        "/checkpoints/run-7/iter_0000199/adapter",
    )
    assert captured["checkpoints_volume"] == "exported-checkpoints"
    assert deployment.request_model == "base:iter_0000199"


@pytest.mark.parametrize("path", ["", "/", "../outside", "run/../../outside"])
def test_from_volume_stays_on_the_volume(path: str) -> None:
    with pytest.raises(DojoConfigError):
        Checkpoint.from_volume("exported-checkpoints", path)


def test_adapter_names_that_break_sglang_routing_are_refused() -> None:
    checkpoint = Checkpoint.from_volume("vol", "run/adapter", name="a:b")
    with pytest.raises(DojoConfigError, match="adapter name"):
        _launch_lora(checkpoint=checkpoint)


def _trained_run(image_id: str = "im-rollout") -> TrainingRun:
    return TrainingRun(
        training_run_id="run-1",
        framework=Framework.MILES,
        image_id=image_id,
        config={
            "recipe": {
                "gpu_type": "H200",
                "rollout_num_gpus_per_engine": 8,
                "sglang_lora_backend": "triton",
                "sglang_max_lora_rank": 32,
                "sglang_context_length": 32768,
                "sglang_server_concurrency": None,
                "sglang_config": {"engines": 2},
                "lora_rank": 32,
            }
        },
    )


def test_recipe_from_training_run_uses_its_image_gpus_and_sglang_settings() -> None:
    recipe = SglangRecipe.from_training_run(_trained_run(), context_length=65536)

    assert recipe.sglang_image == "im-rollout"
    assert recipe.install_transformers_from_git is False
    assert recipe.gpu == "H200"
    assert recipe.tp == 8
    # Unset values and Miles' own engine-layout YAML are not server arguments.
    assert recipe.rollout_server_args == {
        "lora_backend": "triton",
        "max_lora_rank": 32,
        "context_length": 32768,
        # Full prefill, as Miles' rollout engines run it.
        "enable_decoder_swa_bounded_replay": False,
    }
    # An explicit setting overrides the run's.
    assert recipe.server_args(served_model_name="base")["--context-length"] == "65536"


def test_recipe_from_a_run_without_an_image_needs_one() -> None:
    with pytest.raises(DojoConfigError, match="sglang_image"):
        SglangRecipe.from_training_run(_trained_run(image_id=""))
    recipe = SglangRecipe.from_training_run(
        _trained_run(image_id=""), sglang_image="im-old"
    )
    assert recipe.sglang_image == "im-old"


def test_rollout_settings_this_sglang_accepts_become_flags() -> None:
    from modal_dojo.deploy_recipes.sglang_recipe._sglang_endpoint import (
        build_server_cmd,
        merge_rollout_server_args,
    )

    merged, dropped = merge_rollout_server_args(
        {"--context-length": "65536"},
        {
            "lora_backend": "triton",
            "lora_strict_loading": True,
            "enable_dp_lm_head": False,
            "cuda_graph_bs": [1, 2, 4],
            "context_length": 32768,
            "router_policy": "round_robin",
        },
        accepted={
            "lora_backend",
            "lora_strict_loading",
            "enable_dp_lm_head",
            "cuda_graph_bs",
            "context_length",
        },
    )

    assert merged == {
        "--lora-backend": "triton",
        "--lora-strict-loading": "",
        "--cuda-graph-bs": ["1", "2", "4"],
        "--context-length": "65536",
    }
    assert dropped == ["router_policy"]
    cmd = build_server_cmd(model_path="/hf/base", extra_server_args=merged)
    index = cmd.index("--cuda-graph-bs")
    assert cmd[index : index + 4] == ["--cuda-graph-bs", "1", "2", "4"]


def test_server_arg_names_come_from_sglangs_cli_parser() -> None:
    from modal_dojo.deploy_recipes.sglang_recipe._sglang_endpoint import (
        server_arg_names,
    )

    class StructServerArgs:
        """Like ServerArgs in SGLang builds where it is a msgspec Struct, not a dataclass."""

        @staticmethod
        def add_cli_args(parser) -> None:
            parser.add_argument("--lora-use-virtual-experts", action="store_true")
            parser.add_argument("--tp-size", type=int)

    assert server_arg_names(StructServerArgs) == {
        "lora_use_virtual_experts",
        "tp_size",
    }


def test_sglang_app_serves_on_a_modal_image_id() -> None:
    captured: dict = {}
    run = _trained_run()
    run.config["recipe"]["environment"] = {"SGLANG_DSV4_FP4_DEQUANT": "1"}

    class FakeApp:
        def __init__(self, *_args, **_kwargs):
            pass

        def server(self, **kwargs):
            captured.update(kwargs)
            return lambda cls: cls

    with (
        patch("modal.App", FakeApp),
        patch("modal.Image") as image,
        patch("modal.Volume"),
        patch("modal_dojo.common.hf_secrets", return_value=[]),
    ):
        build_sglang_serve_app(
            recipe=SglangRecipe.from_training_run(run),
            app_name="base-serve",
            model_path="/hf/base",
            served_model_name="base",
        )

    image.from_id.assert_called_once_with("im-rollout")
    image.from_registry.assert_not_called()
    image_env = image.from_id.return_value.entrypoint.return_value.run_commands.return_value.env.call_args.args[
        0
    ]
    assert image_env["SGLANG_DSV4_FP4_DEQUANT"] == "1"
    spec = json.loads(captured["env"][serving.SERVE_SPEC_ENV])
    assert spec["rollout_server_args"]["lora_backend"] == "triton"


def test_run_image_id_is_the_built_image() -> None:
    from modal_dojo.common.run_image import remember_run_image, run_image_id

    app, built, unbuilt = object.__new__(modal.App), MagicMock(), object()
    built.object_id = "im-built"
    remember_run_image(app, built)
    assert run_image_id(app) == "im-built"
    remember_run_image(app, unbuilt)
    assert run_image_id(app) == ""
    assert run_image_id(object.__new__(modal.App)) == ""


@pytest.mark.parametrize("dp", [None, 1])
def test_sglang_start_honors_dp_override_and_warms_adapter(monkeypatch, dp):
    from modal_dojo.deploy_recipes.sglang_recipe import _sglang_endpoint as endpoint

    class ServerArgs:
        @staticmethod
        def add_cli_args(parser):
            parser.add_argument("--context-length", type=int)
            parser.add_argument("--lora-backend")
            parser.add_argument("--attn-dp-size", type=int)

    server_args = ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = ServerArgs
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
    run = _trained_run()
    run.config["recipe"].update(
        sglang_attn_dp_size=8, sglang_router_policy="round_robin"
    )
    recipe = SglangRecipe.from_training_run(run, tp=4, dp=dp, context_length=65536)
    monkeypatch.setenv(
        serving.SERVE_SPEC_ENV,
        json.dumps(
            {
                "model_path": "org/base",
                "served_model_name": "base",
                "request_model": "base:adapter",
                "port": 8000,
                "tp": recipe.tp,
                "dp": recipe.dp,
                "startup_timeout": 1200,
                "server_args": recipe.server_args(served_model_name="base"),
                "rollout_server_args": recipe.rollout_server_args,
            }
        ),
    )
    with (
        patch.object(endpoint, "start_server") as start,
        patch.object(endpoint, "wait_for_server_ready") as ready,
        patch.object(endpoint, "warmup_chat_completions") as warmup,
    ):
        server = serving.SGLangEndpoint()
        serving.SGLangEndpoint.__dict__["start"]._get_raw_f()(server)

    cmd = start.call_args.args[0]
    assert cmd.count("--attn-dp-size") == 1
    assert cmd[cmd.index("--attn-dp-size") + 1] == str(8 if dp is None else dp)
    assert recipe.rollout_server_args["attn_dp_size"] == 8
    assert cmd[cmd.index("--context-length") + 1] == "65536"
    assert cmd[cmd.index("--lora-backend") + 1] == "triton"
    assert "--router-policy" not in cmd
    ready.assert_called_once_with(start.return_value, port=8000, timeout=1200.0)
    assert warmup.call_args.kwargs["payload"]["model"] == "base:adapter"


def test_training_environment_survives_run_serialization(fake_volume):
    from modal_dojo import TrainConfig
    from modal_dojo.common.dataset import HuggingFaceDataset
    from modal_dojo.common.launcher_utils import REDACTED
    from modal_dojo.common.models.deepseek_v41_flash import DeepSeek_V4_1_Flash_LoRA
    from modal_dojo.train_recipes.miles_recipe.deepseek_v41_flash_lora import (
        DeepSeek_V4_1_Flash_LoRA_Recipe,
    )

    training_recipe = DeepSeek_V4_1_Flash_LoRA_Recipe()
    training_recipe.environment["HF_TOKEN"] = "test-secret"
    config = TrainConfig(
        model=DeepSeek_V4_1_Flash_LoRA(),
        dataset=HuggingFaceDataset(
            hf_repo="test/dataset",
            input_column="prompt",
            input_format="text",
        ),
        recipe=training_recipe,
    )
    run = TrainingRun(
        training_run_id="env-roundtrip",
        framework=Framework.MILES,
        image_id="im-rollout",
        config=config._build_config_summary("env-roundtrip"),
    )
    run.save()
    restored = TrainingRun.from_id(run.training_run_id)
    assert restored.config["recipe"]["environment"]["HF_TOKEN"] == REDACTED
    assert "test-secret" not in restored.model_dump_json()

    recipe = SglangRecipe.from_training_run(restored)
    assert recipe.env_vars["SGLANG_DSV4_FP4_DEQUANT"] == "1"
    assert recipe.env_vars["CUDA_MODULE_LOADING"] == "EAGER"
    assert "HF_TOKEN" not in recipe.env_vars

    overridden = SglangRecipe.from_training_run(
        restored,
        env_vars={"CUDA_MODULE_LOADING": "LAZY", "CUSTOM_ENV": "yes"},
    )
    assert overridden.env_vars["SGLANG_DSV4_FP4_DEQUANT"] == "1"
    assert overridden.env_vars["CUDA_MODULE_LOADING"] == "LAZY"
    assert overridden.env_vars["CUSTOM_ENV"] == "yes"
    assert restored.config["recipe"]["environment"]["CUDA_MODULE_LOADING"] == "EAGER"


def test_older_runs_can_supply_serving_environment():
    run = _trained_run()
    assert SglangRecipe.from_training_run(run).env_vars == {}
    assert SglangRecipe.from_training_run(
        run, env_vars={"SGLANG_DSV4_FP4_DEQUANT": "1"}
    ).env_vars == {
        "SGLANG_DSV4_FP4_DEQUANT": "1",
    }


def test_adapter_app_names_distinguish_volumes_and_are_stable():
    first, _ = _launch_lora(
        checkpoint=Checkpoint.from_volume("volume-a", "export/adapter")
    )
    second, _ = _launch_lora(
        checkpoint=Checkpoint.from_volume("volume-b", "export/adapter")
    )
    repeated, _ = _launch_lora(
        checkpoint=Checkpoint.from_volume("volume-a", "export/adapter")
    )
    another, _ = _launch_lora(
        checkpoint=Checkpoint.from_volume("volume-a", "other/adapter")
    )

    assert first.app_name != second.app_name
    assert first.app_name == repeated.app_name
    assert first.app_name != another.app_name
