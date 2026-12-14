"""
image: radixark/miles:dev-202612040052
commit: https://github.com/radixark/miles/commit/849f27ca0b3114626cc68a4cecd118e9b6ae0ac9
file: miles/kernels/attention/qsa/block_sparse_attention.py

The block-sparse kernels index the ``[T, T / 4]`` selection bitmap with a 32-bit
``token * row_stride`` offset, which wraps once ``T * T / 4`` passes 2**31 (about
92.7k tokens) and reads outside the bitmap. Widen the row offset to 64 bits.
TODO: remove when upstream widens the bitmap offset.
"""

from pathlib import Path

TARGET = Path("/root/miles/miles/kernels/attention/qsa/block_sparse_attention.py")
ANCHOR = "SEL + offs_q[:, None] * stride_st + blk,"
REPLACEMENT = "SEL + offs_q[:, None].to(tl.int64) * stride_st + blk,"


def apply(target: Path = TARGET) -> None:
    source = target.read_text()
    if REPLACEMENT in source:
        return
    if source.count(ANCHOR) != 3:
        raise RuntimeError(f"{target}: expected three selection bitmap loads")
    source = source.replace(ANCHOR, REPLACEMENT)
    compile(source, str(target), "exec")
    target.write_text(source)
    print(f"Patched {target}: 64-bit selection bitmap offsets")


if __name__ == "__main__":
    apply()
