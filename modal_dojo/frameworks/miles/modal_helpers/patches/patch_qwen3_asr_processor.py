"""Compat shim: teach miles's load_processor about Qwen3-ASR.

transformers 5.19 has a Qwen3-ASR processor implementation but no AutoProcessor
mapping for it, so ``load_processor`` returns None. sglang ships the composite
processor the rollout engine uses; load it when the checkpoint is Qwen3-ASR.

Idempotent. Run at image build:  python patch_qwen3asr_processor.py
"""

import pathlib

_HELPER = '''

def _try_load_qwen3_asr_processor(name_or_path, **kwargs):
    """Build sglang's composite WhisperFeatureExtractor + tokenizer processor."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(name_or_path, trust_remote_code=True)
    except Exception:
        return None
    if getattr(cfg, "model_type", "") != "qwen3_asr":
        return None
    try:
        from sglang.srt.configs.qwen3_asr import Qwen3ASRProcessor

        return Qwen3ASRProcessor.from_pretrained(name_or_path)
    except Exception:
        return None

'''

_LOAD_ANCHOR = """    if isinstance(proc, PreTrainedTokenizerBase) or not isinstance(proc, ProcessorMixin):
        proc = None

    return proc
"""

_LOAD_REPLACEMENT = """    if isinstance(proc, PreTrainedTokenizerBase) or not isinstance(proc, ProcessorMixin):
        proc = None

    if proc is None:
        proc = _try_load_qwen3_asr_processor(name_or_path, **kwargs)

    return proc
"""


def main() -> None:
    p = pathlib.Path("/root/miles/miles/utils/processing_utils.py")
    if not p.exists():
        print("compat: miles processing_utils not found at", p)
        return
    s = p.read_text()
    if "_try_load_qwen3_asr_processor" in s:
        print("compat: miles processor already patched")
        return
    if "def load_processor(" not in s or _LOAD_ANCHOR not in s:
        print("compat: WARNING — miles load_processor shape changed; skipping")
        return
    s = s.replace("def load_processor(", _HELPER + "def load_processor(", 1)
    s = s.replace(_LOAD_ANCHOR, _LOAD_REPLACEMENT, 1)
    p.write_text(s)
    print("compat: patched miles load_processor for qwen3_asr")


if __name__ == "__main__":
    main()
