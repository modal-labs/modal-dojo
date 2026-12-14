"""
image: radixark/miles:dev-202612040052
commit: https://github.com/radixark/miles/commit/849f27ca0b3114626cc68a4cecd118e9b6ae0ac9
file: miles_plugins/models/qwen3_8_next/ops/qsa_indexer.py::Qwen38NextQSAIndexer.forward

The indexer scores every query token against every compressed key block in one
``[T, T / 4, heads]`` fp32 tensor: about 60 GiB for a 123k-token sample. Score and
select 4,096 queries at a time instead. Each query's top-k is independent of the
others, and the indexer runs without gradients.
TODO: remove when upstream chunks the indexer's block scoring.
"""

from pathlib import Path

TARGET = Path("/root/miles/miles_plugins/models/qwen3_8_next/ops/qsa_indexer.py")
MARKER = "PATCHED_MODAL_DOJO_QSA_INDEXER_CHUNK"
ANCHOR = """        logits = self.score_blocks(q, block_k, positions, layout=layout)

        k = min(self.block_topk, logits.shape[-1])
        block_scores, block_idx = torch.topk(logits, k, dim=-1)
        block_idx = block_idx.masked_fill(block_scores == float("-inf"), -1)
"""
REPLACEMENT = f"""        # {MARKER}
        k = min(self.block_topk, block_k.shape[0])
        blocks = torch.arange(block_k.shape[0], device=q.device).unsqueeze(0)
        block_k = block_k.float()
        chunks = []
        for start in range(0, q.shape[0], 4096):
            rows = slice(start, start + 4096)
            scores = torch.einsum("mhd,nd->mnh", q[rows].float(), block_k)
            logits = torch.relu(scores).sum(dim=-1) / math.sqrt(self.head_dim)
            del scores
            first_invalid = ((positions[rows] + 1) // self.compress_ratio).unsqueeze(1)
            if layout is None:
                valid = blocks < first_invalid
            else:
                lo = layout.token_block_start[rows].unsqueeze(1)
                valid = (blocks >= lo) & (blocks < lo + first_invalid)
            logits.masked_fill_(~valid, float("-inf"))
            block_scores, chunk_idx = torch.topk(logits, k, dim=-1)
            chunks.append(chunk_idx.masked_fill(block_scores == float("-inf"), -1))
            del logits, valid, block_scores
        block_idx = torch.cat(chunks)
"""


def apply(target: Path = TARGET) -> None:
    source = target.read_text()
    if MARKER in source:
        return
    if source.count(ANCHOR) != 1:
        raise RuntimeError(f"{target}: expected one indexer scoring anchor")
    source = source.replace(ANCHOR, REPLACEMENT)
    compile(source, str(target), "exec")
    target.write_text(source)
    print(f"Patched {target}: score QSA indexer blocks 4,096 queries at a time")


if __name__ == "__main__":
    apply()
