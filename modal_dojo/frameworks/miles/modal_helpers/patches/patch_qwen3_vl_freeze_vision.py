"""Compat shim: keep Qwen3-VL's vision tower frozen in miles.

Megatron Bridge exposes ``freeze_vision_model`` on the Qwen3-VL provider, but
miles resets every bridge freeze flag before building the model. This image is
only used by ``Qwen3_VL_8B_Recipe``, so restore the vision freeze immediately
after miles applies its bridge runtime config and before the provider is
finalized. The language stack remains trainable.

Run at image build:  python patch_qwen3_vl_freeze_vision.py
"""

import pathlib

_TARGET = pathlib.Path("/root/miles/miles/backends/megatron_utils/model_provider.py")
_ANCHOR = "            setattr(provider, freeze_field, False)\n"
_INSERT = """    for field in ("freeze_vision_model", "freeze_vision_projection"):
        if not hasattr(provider, field):
            raise RuntimeError(f"Qwen3-VL bridge provider does not expose {field}")
    provider.freeze_vision_model = True
    provider.freeze_vision_projection = True
"""
_MARKER = "provider.freeze_vision_projection = True"


def main() -> None:
    if not _TARGET.exists():
        print("compat: miles model provider not found at", _TARGET)
        return
    src = _TARGET.read_text()
    if _MARKER in src:
        print("compat: Qwen3-VL vision freeze already applied")
        return
    if src.count(_ANCHOR) != 1:
        print(
            "compat: WARNING - bridge freeze-reset shape changed; skipping vision freeze"
        )
        return
    _TARGET.write_text(src.replace(_ANCHOR, _ANCHOR + "\n" + _INSERT, 1))
    print("compat: patched miles to freeze the Qwen3-VL vision tower")


if __name__ == "__main__":
    main()
