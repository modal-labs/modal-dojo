from __future__ import annotations

from modal_dojo.frameworks.miles.modal_helpers.patches import (
    patch_vlm_critic_value_head as patcher,
)


def test_patch_moves_value_head_and_hides_nested_head(tmp_path) -> None:
    provider = tmp_path / "model_provider.py"
    checkpoint = tmp_path / "checkpoint.py"
    provider.write_text(patcher.PROVIDER_ANCHOR + patcher.PROVIDER_ANCHOR)
    checkpoint.write_text(patcher.HIDE_ANCHOR)

    patcher._patch_file(
        provider,
        patcher.PROVIDER_ANCHOR,
        patcher.PROVIDER_REPLACEMENT,
        count=2,
    )
    patcher._patch_file(
        checkpoint,
        patcher.HIDE_ANCHOR,
        patcher.HIDE_REPLACEMENT,
        count=1,
    )
    patched_provider, patched_checkpoint = provider.read_text(), checkpoint.read_text()

    assert (
        patched_provider.count('getattr(model, "language_model", None) or model') == 2
    )
    assert (
        'for owner in (chunk, getattr(chunk, "language_model", None))'
        in patched_checkpoint
    )

    patcher._patch_file(
        provider,
        patcher.PROVIDER_ANCHOR,
        patcher.PROVIDER_REPLACEMENT,
        count=2,
    )
    assert provider.read_text() == patched_provider
