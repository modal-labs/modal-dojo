"""Put a VLM critic's value head on the language model in Miles.

Qwen3-VL forwards through ``model.language_model``, so a critic head attached
to the outer wrapper is never used. Hide that head while loading HF policy
weights because its one-output shape has no counterpart in the checkpoint.

Run at image build:  python patch_vlm_critic_value_head.py
"""

from pathlib import Path

MARKER = "PATCHED_VLM_CRITIC_VALUE_HEAD"
PROVIDER = Path("/root/miles/miles/backends/megatron_utils/model_provider.py")
CHECKPOINT = Path("/root/miles/miles/backends/megatron_utils/checkpoint.py")

PROVIDER_ANCHOR = """\
            if post_process and role == "critic":
                model.output_layer = LinearForLastLayer(
                    input_size=model.config.hidden_size, output_size=1, config=model.config
                )
"""
PROVIDER_REPLACEMENT = f"""\
            if post_process and role == "critic":
                # {MARKER}: VLM wrappers run the LM head inside language_model.
                head_owner = getattr(model, "language_model", None) or model
                head_owner.output_layer = LinearForLastLayer(
                    input_size=head_owner.config.hidden_size, output_size=1, config=head_owner.config
                )
"""

HIDE_ANCHOR = """\
    value_heads = [
        (chunk, name, head)
        for chunk in unwrap_model(ddp_model)
        for name, head in chunk.named_children()
        if isinstance(head, LinearForLastLayer)
    ]
"""
HIDE_REPLACEMENT = f"""\
    # {MARKER}: VLM critics carry the value head one level inside language_model.
    value_heads = [
        (owner, name, head)
        for chunk in unwrap_model(ddp_model)
        for owner in (chunk, getattr(chunk, "language_model", None))
        if owner is not None
        for name, head in owner.named_children()
        if isinstance(head, LinearForLastLayer)
    ]
"""


def _patch_file(path: Path, anchor: str, replacement: str, *, count: int) -> None:
    source = path.read_text()
    if MARKER in source:
        print(f"{path.name} already patched for VLM critic value head")
        return
    if source.count(anchor) != count:
        print(f"WARNING: VLM critic value-head anchor not found in {path}; skipped")
        return
    path.write_text(source.replace(anchor, replacement))
    print(f"Patched {path} for VLM critic value head")


def main() -> None:
    if PROVIDER.exists():
        _patch_file(PROVIDER, PROVIDER_ANCHOR, PROVIDER_REPLACEMENT, count=2)
    else:
        print("WARNING: miles model_provider.py not found, skipping patch")
    if CHECKPOINT.exists():
        _patch_file(CHECKPOINT, HIDE_ANCHOR, HIDE_REPLACEMENT, count=1)
    else:
        print("WARNING: miles checkpoint.py not found, skipping patch")


if __name__ == "__main__":
    main()
