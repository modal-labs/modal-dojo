from __future__ import annotations

import pytest

from modal_dojo.frameworks.miles.modal_helpers.patches import (
    patch_replay_padding_stride as patcher,
)

_SOURCE = (
    "class BaseReplayManager:\n"
    + patcher.OLD_METHOD
    + "        manager = self\n\n        def new_topk_fn(scores, topk):\n"
    + patcher.OLD_FILL
    + "            return top_indices\n\n        return new_topk_fn\n"
)


def test_patch_strides_padding_and_is_idempotent(tmp_path) -> None:
    target = tmp_path / "replay_base.py"
    target.write_text(_SOURCE)

    assert patcher._patch_file(target) is True
    patched = target.read_text()
    assert patcher.MARKER in patched
    assert patcher.NEW_FILL in patched
    assert patcher.OLD_FILL not in patched

    assert patcher._patch_file(target) is False
    assert target.read_text() == patched


def test_changed_source_fails(tmp_path) -> None:
    target = tmp_path / "replay_base.py"
    changed = _SOURCE.replace("if all_invalid.any():", "if True:")
    target.write_text(changed)

    with pytest.raises(RuntimeError, match="expected one match"):
        patcher._patch_file(target)
    assert target.read_text() == changed
