from __future__ import annotations

import pytest

from modal_dojo.frameworks.slime.modal_helpers.patches import (
    patch_packed_weight_broadcast as patcher,
)

_SOURCE = (
    patcher.OLD_IMPORT
    + "\n\ndef update_weights_from_distributed(\n"
    + "    group, weight_version, rollout_engines, converted_named_tensors, load_format=None\n"
    + "):\n"
    + patcher.OLD_REFS
    + "            names=[name for name, _ in converted_named_tensors],\n"
    + patcher.OLD_FORMAT
    + "\n"
    + patcher.OLD_BROADCAST
    + "    return refs\n"
)


def test_patch_packs_the_broadcast_and_is_idempotent(tmp_path) -> None:
    target = tmp_path / "update_weight_from_distributed.py"
    target.write_text(_SOURCE)

    assert patcher._patch_file(target) is True
    patched = target.read_text()
    for _, new in patcher.REPLACEMENTS:
        assert new in patched
    assert patcher.OLD_BROADCAST not in patched

    assert patcher._patch_file(target) is False
    assert target.read_text() == patched


def test_changed_source_fails(tmp_path) -> None:
    target = tmp_path / "update_weight_from_distributed.py"
    changed = _SOURCE.replace("load_format=load_format", "load_format=None")
    target.write_text(changed)

    with pytest.raises(RuntimeError, match="expected one match"):
        patcher._patch_file(target)
    assert target.read_text() == changed
