from __future__ import annotations

import pytest

from modal_dojo.frameworks.slime.modal_helpers.patches import (
    patch_te_flash_attention_sm103 as patcher,
)

_SOURCE = (
    "    if use_flash_attention_2 and (\n"
    "        head_dim_qk > 192\n"
    f"        {patcher.OLD}\n"
    "    ):\n"
    "        use_flash_attention_2 = False\n"
)


def test_patch_admits_sm103_and_is_idempotent(tmp_path) -> None:
    target = tmp_path / "utils.py"
    target.write_text(_SOURCE)

    assert patcher._patch_file(target) is True
    patched = target.read_text()
    assert patcher.NEW in patched
    assert patcher.OLD not in patched

    assert patcher._patch_file(target) is False
    assert target.read_text() == patched


def test_changed_source_fails(tmp_path) -> None:
    target = tmp_path / "utils.py"
    changed = _SOURCE.replace("(12, 0)", "(12, 1)")
    target.write_text(changed)

    with pytest.raises(RuntimeError, match="expected one match"):
        patcher._patch_file(target)
    assert target.read_text() == changed
