"""Spread replayed padding rows across the experts.

image: modalresearch/miles:dojo-v0.1.2
commit: https://github.com/radixark/miles/commit/96afce3694 (radixark/miles#2697)
file: miles/utils/replay_base.py
"""

from __future__ import annotations

from pathlib import Path

TARGET = Path("/root/miles/miles/utils/replay_base.py")
MARKER = "fill = (ordinal.unsqueeze(-1) * topk + ar) % num_scores"

OLD_METHOD = "    def get_topk_fn(self, old_topk_fn, return_probs):\n"
NEW_METHOD = (
    """    @staticmethod
    def fill_replay_padding(top_indices, num_scores):
        all_invalid = (top_indices == -1).all(dim=-1)
        topk = top_indices.shape[1]
        ordinal = all_invalid.to(top_indices.dtype).cumsum(0, dtype=top_indices.dtype) - 1
        ar = torch.arange(topk, device=top_indices.device, dtype=top_indices.dtype)
        fill = (ordinal.unsqueeze(-1) * topk + ar) % num_scores
        return torch.where(all_invalid.unsqueeze(-1), fill, top_indices)

"""
    + OLD_METHOD
)

OLD_FILL = """            # fill padding tokens with arange to avoid invalid reading
            all_invalid = (top_indices == -1).all(dim=-1)
            if all_invalid.any():
                ar = (
                    torch.arange(top_indices.shape[1], device=top_indices.device, dtype=top_indices.dtype)
                    % scores.shape[1]
                )
                top_indices = torch.where(all_invalid.unsqueeze(-1), ar, top_indices)
"""
NEW_FILL = """            top_indices = manager.fill_replay_padding(top_indices, scores.shape[1])
"""

REPLACEMENTS = (
    (OLD_METHOD, NEW_METHOD),
    (OLD_FILL, NEW_FILL),
)


def _patch_file(target: Path) -> bool:
    source = target.read_text()
    if MARKER in source:
        return False
    for old, new in REPLACEMENTS:
        if source.count(old) != 1:
            raise RuntimeError(f"{target}: expected one match for {old!r}")
        source = source.replace(old, new)
    compile(source, str(target), "exec")
    target.write_text(source)
    return True


def main() -> None:
    changed = _patch_file(TARGET)
    print(f"replay padding stride: {'patched' if changed else 'already present'}")


if __name__ == "__main__":
    main()
