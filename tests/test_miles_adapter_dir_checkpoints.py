"""Miles adapter directories saved with no PEFT export: listing, and conversion on the run's image."""

from __future__ import annotations

import runpy
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import modal
import pytest

from modal_dojo.common import checkpoint as checkpoint_mod
from modal_dojo.common.checkpoint import (
    CheckpointType,
    convert_native_lora_checkpoint_to_peft,
)
from modal_dojo.common.framework import Framework
from modal_dojo.common.models import ModelConfig
from modal_dojo.common.run import TrainingRun, set_checkpoint_location
from modal_dojo.remote import checkpoint_convert

_COMMIT = ".adapter.0123456789abcdef"
_PEFT = ("adapter_config.json", "adapter_model.safetensors")


@dataclass
class _Entry:
    path: str
    size: int = 0
    mtime: float = 1.0
    kind: str = "FILE"
    type: SimpleNamespace = field(init=False)

    def __post_init__(self) -> None:
        self.type = SimpleNamespace(name=self.kind)


class _FakeVolume:
    def __init__(self, entries: list[_Entry]) -> None:
        self.entries = entries

    def iterdir(self, path: str, *, recursive: bool = False):
        prefix = f"{path.rstrip('/')}/"
        return [entry for entry in self.entries if entry.path.startswith(prefix)]

    def read_file(self, path: str):
        raise FileNotFoundError(path)


def _adapter_iter(
    *, committed: bool = True, peft: bool = False, physical: str = _COMMIT
) -> list[_Entry]:
    root = "run-1/iter_0000001"
    files = ["adapter_parametrization.json", "training_state.json"]
    files += list(_PEFT) if peft else []
    entries = [
        _Entry(root, kind="DIRECTORY"),
        _Entry(f"{root}/{physical}", kind="DIRECTORY"),
        _Entry(f"{root}/{physical}/adapter_state", kind="DIRECTORY"),
        _Entry(f"{root}/{physical}/adapter_state/__0_0.distcp", size=10),
        *(_Entry(f"{root}/{physical}/{name}", size=10) for name in files),
    ]
    if committed:
        entries.append(_Entry(f"{root}/adapter", size=25, kind="SYMLINK"))
    return entries


def _run(monkeypatch, entries: list[_Entry]) -> TrainingRun:
    volume = _FakeVolume(entries)
    monkeypatch.setattr(checkpoint_mod.Volume, "from_name", lambda *a, **k: volume)
    run = TrainingRun(
        training_run_id="run-1",
        framework=Framework.MILES,
        config={},
        app_name="miles",
        source_model=ModelConfig(model_name="Qwen/Qwen3.5-4B"),
    )
    set_checkpoint_location(
        run,
        checkpoint_dir="/checkpoints/run-1",
        checkpoints_volume_name="miles-checkpoints",
        checkpoints_mount_path="/checkpoints",
    )
    return run


def test_an_adapter_dir_without_a_peft_export_is_listed_for_conversion(
    monkeypatch, fake_volume
) -> None:
    [checkpoint] = _run(monkeypatch, _adapter_iter()).checkpoints()

    assert checkpoint.checkpoint_type is CheckpointType.lora
    assert checkpoint.path == "/checkpoints/run-1/iter_0000001/adapter"


def test_an_adapter_dir_with_a_peft_export_is_still_served_as_is(
    monkeypatch, fake_volume
) -> None:
    [checkpoint] = _run(monkeypatch, _adapter_iter(peft=True)).checkpoints()

    assert checkpoint.checkpoint_type is CheckpointType.peft


@pytest.mark.parametrize(
    "entries",
    [
        _adapter_iter(committed=False),
        _adapter_iter(physical=f"{_COMMIT}.deleting"),
    ],
    ids=["uncommitted", "retired"],
)
def test_an_adapter_dir_miles_has_not_committed_is_not_listed(
    monkeypatch, fake_volume, entries
) -> None:
    assert _run(monkeypatch, entries).checkpoints() == []


def _convert(monkeypatch, tmp_path, *, parametrization: bool, miles: bool) -> str:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    if parametrization:
        (adapter / checkpoint_convert.ADAPTER_DIR_PARAMETRIZATION).write_text("{}")
    output = tmp_path / "adapter_hf"
    output.mkdir()
    checkout = tmp_path / "miles"
    if miles:
        checkout.mkdir()
    monkeypatch.setattr(checkpoint_convert, "MILES_CHECKOUT", str(checkout))
    monkeypatch.setattr(modal.Volume, "from_name", MagicMock())
    monkeypatch.setattr(checkpoint_convert, "_resolve_hf_path", lambda *a: "/hf/base")
    run = MagicMock()
    monkeypatch.setattr("subprocess.run", run)

    checkpoint_convert.convert_native_lora_to_peft(
        str(adapter), str(output), "Qwen/Qwen3.5-4B", None, "miles-checkpoints"
    )

    assert (output / checkpoint_convert.CONVERT_COMPLETE_MARKER).exists()
    return run.call_args.args[0][-1]


def test_an_adapter_dir_converts_with_miles_on_the_runs_image(
    monkeypatch, tmp_path
) -> None:
    cmd = _convert(monkeypatch, tmp_path, parametrization=True, miles=True)

    assert f"cd {tmp_path / 'miles'} && PYTHONPATH=" in cmd
    assert "convert_adapter_dir_to_peft.py" in cmd
    assert "--origin-hf-dir /hf/base" in cmd


def test_an_adapter_dir_needs_the_image_that_saved_it(monkeypatch, tmp_path) -> None:
    with pytest.raises(RuntimeError, match="image of the run that saved it"):
        _convert(monkeypatch, tmp_path, parametrization=True, miles=False)


def test_legacy_rank_shards_keep_dojos_converter(monkeypatch, tmp_path) -> None:
    cmd = _convert(monkeypatch, tmp_path, parametrization=False, miles=False)

    assert cmd.startswith(f"python {checkpoint_convert.NATIVE_LORA_CONVERTER_PATH} ")


def _stored_run(framework: Framework, image_id: str) -> TrainingRun:
    return TrainingRun(
        training_run_id="run-1",
        framework=framework,
        config={},
        image_id=image_id,
    )


@pytest.mark.parametrize(
    ("framework", "image_id", "expected"),
    [
        (Framework.MILES, "im-run", "im-run"),
        (Framework.MILES, "", None),
        (Framework.SLIME, "im-run", None),
    ],
)
def test_only_a_miles_run_that_recorded_its_image_converts_on_it(
    monkeypatch, framework, image_id, expected
) -> None:
    monkeypatch.setattr(
        TrainingRun,
        "from_id",
        classmethod(lambda cls, _: _stored_run(framework, image_id)),
    )
    monkeypatch.setattr(modal.Image, "from_id", lambda image_id: image_id)

    assert checkpoint_mod._miles_run_image("run-1") == expected


def test_conversion_runs_on_the_runs_image(monkeypatch) -> None:
    monkeypatch.setattr(
        checkpoint_mod.Volume, "from_name", lambda *a, **k: _FakeVolume([])
    )
    run_image = MagicMock()
    monkeypatch.setattr(checkpoint_mod, "_miles_run_image", lambda run_id: run_image)
    app = MagicMock()
    monkeypatch.setattr(modal, "App", app)

    convert_native_lora_checkpoint_to_peft(
        "/checkpoints/run-1/iter_0000001/adapter",
        ModelConfig(model_name="Qwen/Qwen3.5-4B"),
        "miles-checkpoints",
        training_run_id="run-1",
    )

    image = app.return_value.function.call_args.kwargs["image"]
    assert image is (
        run_image.add_local_file.return_value.add_local_python_source.return_value
    )


@pytest.mark.parametrize("plain", [True, False], ids=["peft", "sampler"])
def test_the_helper_writes_peft_where_it_exists_and_otherwise_the_sampler_adapter(
    monkeypatch, tmp_path, plain
) -> None:
    written = {}

    def writer(kind):
        def write(directory, weights, parametrization, targets, **kwargs):
            written.update(kind=kind, directory=directory, weights=weights, **kwargs)

        return write

    reader = MagicMock()
    reader.return_value.source.parametrization = "parametrization"
    reader.return_value.read_weights.return_value = {"layers.0.q_proj.lora_A": 1}
    modules = {
        "miles.backends.training_utils.checkpoint.adapter.adapter_exports": {
            "has_plain_peft_form": lambda parametrization, targets: plain,
            "write_peft_adapter": writer("peft"),
            "write_sampler_adapter": writer("sampler"),
        },
        "miles.backends.training_utils.checkpoint.adapter.readers": {
            "MilesAdapterDirReader": reader,
        },
        "miles.utils.lora.hf_lora_targets": {
            "get_hf_lora_targets": lambda config: config["model_type"],
        },
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert",
            "--input-dir",
            str(tmp_path / "adapter"),
            "--output-dir",
            str(tmp_path / "adapter_hf"),
            "--origin-hf-dir",
            str(tmp_path),
        ],
    )

    runpy.run_module(
        "modal_dojo.frameworks.miles.modal_helpers.convert_adapter_dir_to_peft",
        run_name="__main__",
    )

    assert reader.call_args.args == (tmp_path / "adapter", "qwen3_5")
    assert written == {
        "kind": "peft" if plain else "sampler",
        "directory": tmp_path / "adapter_hf",
        "weights": {"layers.0.q_proj.lora_A": 1},
        "lora_dropout": 0.0,
    }


def _hub_cache(monkeypatch, tmp_path, snapshots: list[str]) -> str:
    """A Hub cache holding ``org/base``'s snapshots and no ``refs/``."""
    import huggingface_hub
    import huggingface_hub.constants

    root = tmp_path / "models--org--base" / "snapshots"
    for name in snapshots:
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _no_refs)
    return str(root)


def _no_refs(*args, **kwargs):
    from huggingface_hub.errors import LocalEntryNotFoundError

    raise LocalEntryNotFoundError("no refs/main")


def test_a_cache_without_refs_resolves_to_its_only_snapshot(
    monkeypatch, tmp_path
) -> None:
    root = _hub_cache(monkeypatch, tmp_path, ["abc123"])

    assert checkpoint_convert._resolve_hf_path("org/base", None) == f"{root}/abc123"


@pytest.mark.parametrize(
    ("snapshots", "revision"),
    [(["abc123", "def456"], None), ([], None), (["abc123"], "abc123")],
    ids=["ambiguous", "missing", "pinned"],
)
def test_a_cache_without_refs_never_guesses(
    monkeypatch, tmp_path, snapshots, revision
) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    _hub_cache(monkeypatch, tmp_path, snapshots)

    with pytest.raises(LocalEntryNotFoundError):
        checkpoint_convert._resolve_hf_path("org/base", revision)
