"""Let FlashAttention 2 run heads wider than 192 on B300 (compute capability 10.3).

image: slimerl/slime:nightly-dev-20260722a (transformer_engine 2.16.1)
file: transformer_engine/pytorch/attention/dot_product_attention/utils.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

OLD = "and device_compute_capability not in ((8, 0), (9, 0), (10, 0), (12, 0))"
NEW = "and device_compute_capability not in ((8, 0), (9, 0), (10, 0), (10, 3), (12, 0))"


def _patch_file(path: Path) -> bool:
    source = path.read_text()
    if NEW in source:
        return False
    if source.count(OLD) != 1:
        raise RuntimeError(f"{path}: expected one match for {OLD!r}")
    path.write_text(source.replace(OLD, NEW))
    return True


def main() -> None:
    spec = importlib.util.find_spec("transformer_engine")
    package = Path(next(iter(spec.submodule_search_locations)))
    changed = _patch_file(package / "pytorch/attention/dot_product_attention/utils.py")
    print(f"flash attention on sm103: {'patched' if changed else 'already present'}")


if __name__ == "__main__":
    main()
