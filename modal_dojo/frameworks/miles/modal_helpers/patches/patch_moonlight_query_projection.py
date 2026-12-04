"""Moonlight has a direct query projection and a normalized KV low-rank path.

Megatron e82afba selects a fused norm+linear query projection even when
q_lora_rank is None. That adds a second normalization after input_layernorm
and creates a parameter absent from the Moonlight checkpoint.
"""

from pathlib import Path

TARGET = Path("/root/Megatron-LM/megatron/core/transformer/mla_qk_norm_config.py")
OLD = """        else:
            linear_q_proj_cls = self._mla_fused_linear_or_default(
                self.submodules.linear_q_proj, "linear_q_proj"
            )
"""
NEW = OLD.replace("_mla_fused_linear_or_default", "_non_fused_or_default")


if __name__ == "__main__":
    source = TARGET.read_text()
    if NEW not in source:
        if source.count(OLD) != 1:
            raise RuntimeError("Moonlight MLA query projection selection has changed")
        TARGET.write_text(source.replace(OLD, NEW))
