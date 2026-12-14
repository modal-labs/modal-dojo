"""
image: radixark/miles:dev-202612040052
commit: https://github.com/radixark/miles/pull/5246/commits/849f27ca0b3114626cc68a4cecd118e9b6ae0ac9
files: miles_plugins/models/qwen3_8_next/ops/qsa_indexer.py, ops/attention.py

With full-layer recompute every QSA layer runs its indexer twice per sample on the
same hidden states: once in the no-grad forward and again when the layer is
recomputed for backward. The indexer has no gradient, so keep the selected blocks
from the no-grad forward and reuse them in the recompute. A 64-row probe of the
hidden states guards against reusing a selection for different input.
"""

from pathlib import Path

ROOT = Path("/root/miles/miles_plugins/models/qwen3_8_next/ops")
MARKER = "PATCHED_MODAL_DOJO_QWEN4_QSA_SELECTION_CACHE"

CALL = """        with torch.no_grad():
            selection = self.indexer(indexer_states[:, 0], positions, rotary_pos_emb, cu_seqlens=self._qsa_cu_seqlens)
"""
CALL_NEW = """        self.indexer._qsa_grad_pass = torch.is_grad_enabled()
        with torch.no_grad():
            selection = self.indexer(indexer_states[:, 0], positions, rotary_pos_emb, cu_seqlens=self._qsa_cu_seqlens)
"""

START = "        q, block_k = self.project_qk(hidden_states, positions, rotary_pos_emb, layout=layout)\n"
END = "        offsets = torch.arange(self.compress_ratio, device=block_idx.device)\n"
BEFORE = """        reuse = getattr(self, "_qsa_grad_pass", False)
        probe = hidden_states[:: max(1, hidden_states.shape[0] // 64)].float()
        cached = getattr(self, "_qsa_cached", None)
        self._qsa_cached = None
        block_idx = None
        if reuse and cached is not None and cached[0].shape == probe.shape:
            if torch.allclose(cached[0], probe, rtol=1e-2, atol=1e-2):
                block_idx = cached[1].long()
        del cached
        if block_idx is None:
"""
AFTER = """            if not reuse:
                self._qsa_cached = (probe, block_idx.to(torch.int32))
"""


def patch_attention(source: str) -> str:
    if MARKER in source:
        return source
    if source.count(CALL) != 1:
        raise ValueError("Miles QSA attention indexer call changed")
    return f"# {MARKER}\n" + source.replace(CALL, CALL_NEW, 1)


def patch_indexer(source: str) -> str:
    if MARKER in source:
        return source
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError("Miles QSA indexer forward changed")
    i, j = source.index(START), source.index(END)
    if i > j:
        raise ValueError("Miles QSA indexer forward changed")
    scoring = "".join(
        f"    {line}" if line.strip() else line
        for line in source[i:j].splitlines(keepends=True)
    )
    return f"# {MARKER}\n" + source[:i] + BEFORE + scoring + AFTER + source[j:]


def apply(root: Path = ROOT) -> None:
    for name, patch in (
        ("attention.py", patch_attention),
        ("qsa_indexer.py", patch_indexer),
    ):
        target = root / name
        source = patch(target.read_text())
        compile(source, str(target), "exec")
        target.write_text(source)
    print(f"Patched {root}: reuse the QSA selection in the recompute pass")


if __name__ == "__main__":
    apply()
