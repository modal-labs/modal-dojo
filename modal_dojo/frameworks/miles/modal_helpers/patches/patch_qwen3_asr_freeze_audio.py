"""Compat shim: keep Qwen3-ASR's audio tower frozen in miles.

Megatron Bridge exposes ``freeze_audio_model`` on the Qwen3-ASR provider, but
miles does not copy that provider-specific control from its runtime args. This
image is only used by ``Qwen3_ASR_1_7B_Recipe``, so freeze the audio tower
immediately after miles applies its bridge runtime config and before the
provider is finalized. The language stack remains trainable.

Run at image build:  python patch_qwen3_asr_freeze_audio.py
"""

import pathlib

_TARGET = pathlib.Path("/root/miles/miles/backends/megatron_utils/model_provider.py")
_ANCHOR = "    # parallelism / sharding\n"
_INSERT = """    if not hasattr(provider, "freeze_audio_model"):
        raise RuntimeError("Qwen3-ASR bridge provider does not expose freeze_audio_model")
    provider.freeze_audio_model = True

"""
_MARKER = "provider.freeze_audio_model = True"


def main() -> None:
    if not _TARGET.exists():
        print("compat: miles model provider not found at", _TARGET)
        return
    src = _TARGET.read_text()
    if _MARKER in src:
        print("compat: Qwen3-ASR audio freeze already applied")
        return
    if src.count(_ANCHOR) != 1:
        print(
            "compat: WARNING - bridge runtime-config shape changed; skipping audio freeze"
        )
        return
    _TARGET.write_text(src.replace(_ANCHOR, _INSERT + _ANCHOR, 1))
    print("compat: patched miles to freeze the Qwen3-ASR audio tower")


if __name__ == "__main__":
    main()
