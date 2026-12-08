from __future__ import annotations

import pytest

from modal_dojo.frameworks.slime.modal_helpers.patches import (
    patch_packed_weight_broadcast as patcher,
)

_SOURCE = """from ..megatron_to_hf import convert_to_hf
from .common import all_gather_param


def update_weights_from_distributed(
    group_name,
    group,
    weight_version,
    rollout_engines,
    converted_named_tensors,
    load_format=None,
):
    refs = [
        engine.update_weights_from_distributed.remote(
            names=[name for name, _ in converted_named_tensors],
            dtypes=[param.dtype for _, param in converted_named_tensors],
            shapes=[param.shape for _, param in converted_named_tensors],
            group_name=group_name,
            weight_version=str(weight_version),
            load_format=load_format,
        )
        for engine in rollout_engines
    ]

    handles = []
    for _, param in converted_named_tensors:
        handles.append(dist.broadcast(param.data, 0, group=group, async_op=True))
    for handle in handles:
        handle.wait()

    return refs
"""


class _Param:
    dtype = "bfloat16"
    shape = (2, 2)

    def __init__(self, name: str) -> None:
        self.data = name


class _Handle:
    def wait(self) -> None:
        pass


class _Dist:
    def __init__(self) -> None:
        self.sent: list[object] = []

    def broadcast(self, tensor, src, group, async_op):
        self.sent.append(tensor)
        return _Handle()


class _Bucket:
    supports_multi_dtypes = True

    def __init__(self, named_tensors) -> None:
        self.names = [name for name, _ in named_tensors]

    def get_flattened_tensor(self):
        return ("flat", *self.names)


class _Remote:
    def __init__(self, calls: list[dict]) -> None:
        self.calls = calls

    def remote(self, **kwargs):
        self.calls.append(kwargs)
        return "ref"


class _Engine:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.update_weights_from_distributed = _Remote(self.calls)


def _load(tmp_path, bucket=_Bucket):
    target = tmp_path / "update_weight_from_distributed.py"
    target.write_text(_SOURCE)
    assert patcher._patch_file(target) is True
    body = "\n".join(
        line
        for line in target.read_text().splitlines()
        if not line.startswith("from .")
    )
    dist = _Dist()
    ns: dict[str, object] = {"dist": dist, "FlattenedTensorBucket": bucket}
    exec(body, ns)
    return ns["update_weights_from_distributed"], dist, target


def test_chunk_goes_out_as_one_broadcast(tmp_path) -> None:
    send, dist, target = _load(tmp_path)
    engine = _Engine()
    tensors = [("a", _Param("a")), ("b", _Param("b"))]

    assert send("g", None, 3, [engine], tensors) == ["ref"]
    assert dist.sent == [("flat", "a", "b")]
    assert engine.calls[0]["load_format"] == "flattened_bucket"
    assert engine.calls[0]["names"] == ["a", "b"]

    patched = target.read_text()
    assert patcher._patch_file(target) is False
    assert target.read_text() == patched


def test_custom_load_format_keeps_one_broadcast_per_tensor(tmp_path) -> None:
    send, dist, _ = _load(tmp_path)
    engine = _Engine()

    send("g", None, 3, [engine], [("a", _Param("a")), ("b", _Param("b"))], "delta")
    assert dist.sent == ["a", "b"]
    assert engine.calls[0]["load_format"] == "delta"


def test_older_sglang_keeps_one_broadcast_per_tensor(tmp_path) -> None:
    class Old(_Bucket):
        supports_multi_dtypes = False

    send, dist, _ = _load(tmp_path, bucket=Old)
    engine = _Engine()

    send("g", None, 3, [engine], [("a", _Param("a"))])
    assert dist.sent == ["a"]
    assert engine.calls[0]["load_format"] is None


def test_changed_source_fails(tmp_path) -> None:
    target = tmp_path / "update_weight_from_distributed.py"
    target.write_text(_SOURCE.replace("load_format=load_format", "load_format=None"))
    with pytest.raises(RuntimeError, match="expected one match"):
        patcher._patch_file(target)
