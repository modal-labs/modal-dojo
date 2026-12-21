"""Converting checkpoints in Megatron's current torch_dist format, and Miles runs' checkpoints."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import types

import pytest

from modal_dojo.common import checkpoint as checkpoint_mod
from modal_dojo.common.framework import Framework
from modal_dojo.remote import checkpoint_convert
from modal_dojo.remote.checkpoint_convert import (
    add_missing_from_origin,
    legacy_input_dir,
)

# The conversion image has torch and safetensors; Dojo's development environment needn't.
torch_only = pytest.mark.skipif(
    not all(importlib.util.find_spec(name) for name in ("torch", "safetensors")),
    reason="needs torch and safetensors",
)


def _save_current_format(directory: str, monkeypatch) -> None:
    """A checkpoint as Megatron's current torch_dist format saves it: no common.pt, the common
    state pickled into the checkpoint, its args an object of a class only training has."""
    import torch
    import torch.distributed.checkpoint as dcp

    module = types.ModuleType("training_only")
    module.Recorded = type("Recorded", (), {"__module__": "training_only"})
    monkeypatch.setitem(sys.modules, "training_only", module)
    args = module.Recorded()
    args.num_layers = 2
    args.scope = module.Recorded()
    common = io.BytesIO()
    torch.save([{"args": args, "iteration": 1}], common)
    common.seek(0)
    dcp.save(
        {checkpoint_convert.COMMON_STATE_KEY: common, "weight": torch.ones(2)},
        checkpoint_id=directory,
        no_dist=True,
    )
    monkeypatch.delitem(sys.modules, "training_only")


def test_a_legacy_checkpoint_converts_as_is(tmp_path) -> None:
    (tmp_path / "common.pt").write_bytes(b"")

    assert legacy_input_dir(str(tmp_path), str(tmp_path / "staged"), "unused") == str(
        tmp_path
    )
    assert not (tmp_path / "staged").exists()


@torch_only
def test_a_current_checkpoint_is_staged_with_its_args(tmp_path, monkeypatch) -> None:
    import torch

    checkpoint, origin = tmp_path / "iter_0000001", tmp_path / "origin"
    _save_current_format(str(checkpoint), monkeypatch)
    origin.mkdir()
    (origin / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 7}}))

    staged = legacy_input_dir(str(checkpoint), str(tmp_path / "staged"), str(origin))

    assert staged == str(tmp_path / "staged")
    assert sorted(os.listdir(checkpoint)) == sorted(
        name for name in os.listdir(staged) if name != "common.pt"
    )
    assert os.path.islink(os.path.join(staged, ".metadata"))
    args = torch.load(os.path.join(staged, "common.pt"), weights_only=False)["args"]
    assert isinstance(args, argparse.Namespace)
    assert (args.num_layers, args.scope, args.vocab_size) == (2, None, 7)
    assert not os.path.exists(checkpoint / "common.pt")


@torch_only
def test_tensors_the_checkpoint_lacks_come_from_the_origin(tmp_path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    origin, output = tmp_path / "origin", tmp_path / "output"
    origin.mkdir()
    output.mkdir()
    save_file(
        {"lm.weight": torch.zeros(2), "visual.weight": torch.full((3,), 5.0)},
        str(origin / "model.safetensors"),
    )
    save_file(
        {"lm.weight": torch.ones(2)}, str(output / "model-00000-of-00001.safetensors")
    )
    (output / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {"lm.weight": "model-00000-of-00001.safetensors"},
            }
        )
    )

    add_missing_from_origin(str(output), str(origin))

    weight_map = json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert weight_map == {
        "lm.weight": "model-00000-of-00001.safetensors",
        "visual.weight": "model-from-origin.safetensors",
    }
    with safe_open(str(output / "model-from-origin.safetensors"), "pt") as handle:
        assert handle.keys() == ["visual.weight"]
        assert torch.equal(handle.get_tensor("visual.weight"), torch.full((3,), 5.0))


@pytest.mark.parametrize(
    ("framework", "image_id", "expected"),
    [
        (Framework.MILES, "im-training", ("im-training", "miles")),
        (Framework.MILES, "", ("slime-base", "slime")),
        (Framework.SLIME, "im-training", ("slime-base", "slime")),
        (None, "", ("slime-base", "slime")),
    ],
)
def test_a_miles_run_converts_on_its_own_image(
    monkeypatch, framework, image_id, expected
) -> None:
    class Image:
        def __init__(self, name: str) -> None:
            self.name = name

        def add_local_python_source(self, *packages, copy: bool) -> Image:
            assert packages == ("modal_dojo",) and copy
            return self

    def from_id(run_id: str):
        if framework is None:
            raise KeyError(run_id)
        return types.SimpleNamespace(framework=framework, image_id=image_id)

    monkeypatch.setattr(checkpoint_mod.TrainingRun, "from_id", staticmethod(from_id))
    monkeypatch.setattr(checkpoint_mod.modal.Image, "from_id", staticmethod(Image))
    monkeypatch.setattr(
        "modal_dojo.frameworks.slime.launcher._build_slime_base_image",
        lambda: Image("slime-base"),
    )

    image, chosen = checkpoint_mod._converter(
        types.SimpleNamespace(training_run_id="run")
    )

    assert (image.name, chosen) == expected
