"""Broadcast each weight-sync chunk to the engines as one tensor.

image: slimerl/slime:nightly-dev-20260722a
commit: https://github.com/THUDM/slime/commit/f22a2b2226 (THUDM/slime#2516)
file: slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py
"""

from __future__ import annotations

from pathlib import Path

TARGET = Path(
    "/root/slime/slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py"
)
MARKER = "use_flattened_bucket"

OLD_IMPORT = "from ..megatron_to_hf import convert_to_hf\n"
NEW_IMPORT = OLD_IMPORT + "from ..sglang import FlattenedTensorBucket\n"

OLD_FORMAT = """            weight_version=str(weight_version),
            load_format=load_format,
        )
        for engine in rollout_engines
    ]
"""
NEW_FORMAT = """            weight_version=str(weight_version),
            load_format=remote_load_format,
        )
        for engine in rollout_engines
    ]
"""

OLD_REFS = "    refs = [\n        engine.update_weights_from_distributed.remote(\n"
NEW_REFS = (
    """    use_flattened_bucket = (
        bool(converted_named_tensors)
        and load_format is None
        and getattr(FlattenedTensorBucket, "supports_multi_dtypes", False)
    )
    remote_load_format = "flattened_bucket" if use_flattened_bucket else load_format

"""
    + OLD_REFS
)

OLD_BROADCAST = """    handles = []
    for _, param in converted_named_tensors:
        handles.append(dist.broadcast(param.data, 0, group=group, async_op=True))
"""
NEW_BROADCAST = """    handles = []
    if use_flattened_bucket:
        flattened_tensor = FlattenedTensorBucket(named_tensors=list(converted_named_tensors)).get_flattened_tensor()
        handles.append(dist.broadcast(flattened_tensor, 0, group=group, async_op=True))
    else:
        for _, param in converted_named_tensors:
            handles.append(dist.broadcast(param.data, 0, group=group, async_op=True))
"""

REPLACEMENTS = (
    (OLD_IMPORT, NEW_IMPORT),
    (OLD_REFS, NEW_REFS),
    (OLD_FORMAT, NEW_FORMAT),
    (OLD_BROADCAST, NEW_BROADCAST),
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
    print(f"packed weight broadcast: {'patched' if changed else 'already present'}")


if __name__ == "__main__":
    main()
