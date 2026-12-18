"""Checkpoint converters run by ``modal_dojo.common.checkpoint``."""

from __future__ import annotations

import os
import pickle
import types

CONVERT_COMPLETE_MARKER = ".training_gym_convert_complete"
NATIVE_LORA_CONVERTER_PATH = "/root/convert_native_lora_to_peft.py"
# The file Miles writes in an adapter directory, its native-LoRA checkpoint format; legacy saves are
# per-rank ``adapter_megatron_rank*.pt`` shards instead.
ADAPTER_DIR_PARAMETRIZATION = "adapter_parametrization.json"
# Where Miles's images keep its checkout.
MILES_CHECKOUT = "/root/miles"
# Megatron's legacy torch_dist format keeps the checkpoint's common state (its args among it) in
# common.pt, which slime's converter reads. Its current format, which Miles's images save, keeps
# that state as one sharded object inside the checkpoint instead
# (megatron.core.dist_checkpointing.serialization.load_common_state_dict).
COMMON_STATE_FILE = "common.pt"
COMMON_STATE_KEY = "common_state/shard_0_1"


def _resolve_hf_path(model_ref: str, revision: str | None) -> str:
    """The cached snapshot of ``model_ref`` at ``revision``, without going online.

    With no revision, the Hub cache names the snapshot in ``refs/main``. A cache filled without
    it (some of Dojo's are) still has the snapshot: when there's exactly one, that's the model.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    try:
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:  # huggingface_hub < 0.23
        from huggingface_hub.utils import LocalEntryNotFoundError

    if os.path.isabs(model_ref) and os.path.isdir(model_ref):
        return model_ref
    try:
        return snapshot_download(model_ref, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        if revision is not None:
            raise
        snapshots = os.path.join(
            HF_HUB_CACHE, f"models--{model_ref.replace('/', '--')}", "snapshots"
        )
        found = sorted(os.listdir(snapshots)) if os.path.isdir(snapshots) else []
        if len(found) != 1:
            raise LocalEntryNotFoundError(
                f"{model_ref} has no refs/main in the Hub cache and "
                f"{len(found)} snapshots in {snapshots}; pin ModelConfig.revision to one."
            ) from None
        print(
            f"{model_ref} has no refs/main in the Hub cache; using its only snapshot."
        )
        return os.path.join(snapshots, found[0])


def legacy_input_dir(input_dir: str, staging_dir: str, hf_path: str) -> str:
    """``input_dir``, or for a checkpoint in Megatron's current format, ``staging_dir`` laid out
    as its legacy equivalent: links to its files and a common.pt with the checkpoint's args.

    The checkpoint itself is never written to.
    """
    if os.path.exists(os.path.join(input_dir, COMMON_STATE_FILE)):
        return input_dir
    import argparse
    import io

    import torch
    import torch.distributed.checkpoint as dcp

    class RawBytes(dcp.DefaultLoadPlanner):
        """Keeps the pickled state, for _Unpickler, rather than loading it as is."""

        raw = b""

        def load_bytes(self, read_item, value) -> None:
            self.raw = value.read()

    planner = RawBytes(flatten_state_dict=False)
    dcp.load(
        {COMMON_STATE_KEY: io.BytesIO()},
        storage_reader=dcp.FileSystemReader(input_dir),
        planner=planner,
        no_dist=True,
    )
    tolerant = types.ModuleType("pickle")
    tolerant.__dict__.update(vars(pickle), Unpickler=_Unpickler)
    common = io.BytesIO(planner.raw)
    # Some torch versions store the state pickled once more, as Megatron's loader allows for.
    while isinstance(common, io.BytesIO):
        common.seek(0)
        common = torch.load(common, weights_only=False, pickle_module=tolerant)
    common = common[0]
    # Classes of the training image the conversion image lacks (Miles's, say) can't be loaded
    # where the converter reads common.pt, and the conversion reads none of them.
    recorded = vars(common["args"])
    args = {key: _without_missing(value) for key, value in recorded.items()}
    if dropped := sorted(key for key, value in recorded.items() if _has_missing(value)):
        print(f"Clearing args the conversion image can't load: {dropped}")
    # slime's trainer records the tokenizer's vocabulary size, which the converter trims the
    # padded embedding and output layers to; Miles's records none.
    if args.get("vocab_size") is None:
        args["vocab_size"] = _hf_vocab_size(hf_path)
    os.makedirs(staging_dir, exist_ok=True)
    for name in os.listdir(input_dir):
        os.symlink(os.path.join(input_dir, name), os.path.join(staging_dir, name))
    torch.save(
        {"args": argparse.Namespace(**args)},
        os.path.join(staging_dir, COMMON_STATE_FILE),
    )
    return staging_dir


class _Missing:
    """An object of a class this image lacks, read as a stand-in with the object's attributes:
    Miles's args are such an object, a pydantic model."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, tuple) and len(state) == 2:  # (state, slots)
            state = {**(state[0] or {}), **(state[1] or {})}
        if isinstance(state, dict):
            self.__dict__.update(state.get("__dict__", state))


def add_missing_from_origin(output_dir: str, origin_dir: str) -> None:
    """Add the origin's tensors the checkpoint lacks, such as a vision tower training never
    touched, so the converted checkpoint loads as the architecture its config.json names."""
    import json

    from safetensors import safe_open
    from safetensors.torch import save_file

    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    origin = _weight_map(origin_dir)
    missing = sorted(set(origin) - set(index["weight_map"]))
    if not missing:
        return
    tensors = {}
    for file in sorted({origin[name] for name in missing}):
        with safe_open(os.path.join(origin_dir, file), "pt") as handle:
            for name in missing:
                if origin[name] == file:
                    tensors[name] = handle.get_tensor(name)
    shard = "model-from-origin.safetensors"
    save_file(tensors, os.path.join(output_dir, shard), metadata={"format": "pt"})
    index["weight_map"].update(dict.fromkeys(missing, shard))
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"Added {len(missing)} tensors the checkpoint lacks from {origin_dir}")


def _weight_map(hf_dir: str) -> dict[str, str]:
    """Each tensor of a Hugging Face checkpoint, and the safetensors file that holds it."""
    import json

    from safetensors import safe_open

    index = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(os.path.join(hf_dir, "model.safetensors"), "pt") as handle:
        return dict.fromkeys(handle.keys(), "model.safetensors")


def _hf_vocab_size(hf_path: str) -> int:
    import json

    with open(os.path.join(hf_path, "config.json")) as f:
        config = json.load(f)
    return config.get("vocab_size") or config["text_config"]["vocab_size"]


def _has_missing(value) -> bool:
    if isinstance(value, _Missing):
        return True
    if isinstance(value, dict):
        return any(_has_missing(v) for v in value.values())
    return isinstance(value, (list, tuple)) and any(_has_missing(v) for v in value)


def _without_missing(value):
    """``value`` with each _Missing in it, at any depth of lists, tuples and dicts, as None."""
    if isinstance(value, _Missing):
        return None
    if isinstance(value, dict):
        return {k: _without_missing(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_without_missing(v) for v in value)
    return value


class _Unpickler(pickle.Unpickler):
    """Reads a checkpoint's common state, standing in _Missing for classes this image lacks."""

    def find_class(self, module: str, name: str):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _Missing


def convert_megatron_to_hf(
    input_dir: str,
    output_dir: str,
    model_ref: str,
    revision: str | None,
    hf_cache_volume_name: str,
    checkpoints_volume_name: str,
    framework: str = "slime",
) -> str:
    """Convert a Megatron torch-dist checkpoint to a Hugging Face directory, with the converter of
    the ``framework`` that trained it, which runs in its image."""
    import importlib.util
    import shlex
    import subprocess
    import tempfile

    import modal

    checkpoints_volume = modal.Volume.from_name(checkpoints_volume_name)
    modal.Volume.from_name(hf_cache_volume_name).reload()
    checkpoints_volume.reload()

    hf_path = _resolve_hf_path(model_ref, revision)

    helper = f"modal_dojo.frameworks.{framework}.modal_helpers.convert_torch_dist_to_hf"
    spec = importlib.util.find_spec(helper)
    convert_script = spec.origin if spec else None
    if convert_script in (None, ""):
        raise RuntimeError(f"{helper} is missing")
    staging = tempfile.mkdtemp(prefix="torch-dist-")
    input_dir = legacy_input_dir(
        input_dir, os.path.join(staging, "checkpoint"), hf_path
    )
    cmd = (
        f"python {convert_script} "
        f"--input-dir {shlex.quote(input_dir)} "
        f"--output-dir {shlex.quote(output_dir)} "
        f"--origin-hf-dir {shlex.quote(hf_path)} "
        f"--force"
    )
    if framework == "miles":
        # Miles's script removes the embedding's padding only given the vocabulary size, and
        # imports Miles and Megatron from their checkouts.
        cmd = (
            f"cd /root/miles && PYTHONPATH=/root/Megatron-LM:/root/miles {cmd} "
            f"--vocab-size {_hf_vocab_size(hf_path)}"
        )
    print(f"Converting checkpoint for serving: {cmd}")
    subprocess.run(["bash", "-c", cmd], check=True)
    if framework == "miles":
        add_missing_from_origin(output_dir, hf_path)
    with open(os.path.join(output_dir, CONVERT_COMPLETE_MARKER), "w"):
        pass
    checkpoints_volume.commit()
    return output_dir


def convert_native_lora_to_peft(
    input_dir: str,
    output_dir: str,
    model_ref: str,
    revision: str | None,
    checkpoints_volume_name: str,
) -> str:
    """Convert a Miles native-LoRA checkpoint to an adapter SGLang serves.

    An adapter directory converts with Miles's own reader and exports, which needs the training
    run's image; legacy per-rank shards convert with Dojo's converter.
    """
    import importlib.util
    import shlex
    import subprocess

    import modal

    checkpoints_volume = modal.Volume.from_name(checkpoints_volume_name)
    checkpoints_volume.reload()
    hf_path = _resolve_hf_path(model_ref, revision)
    paths = (
        f"--input-dir {shlex.quote(input_dir)} "
        f"--output-dir {shlex.quote(output_dir)} "
        f"--origin-hf-dir {shlex.quote(hf_path)}"
    )
    if os.path.isfile(os.path.join(input_dir, ADAPTER_DIR_PARAMETRIZATION)):
        helper = "modal_dojo.frameworks.miles.modal_helpers.convert_adapter_dir_to_peft"
        spec = importlib.util.find_spec(helper)
        if spec is None or not spec.origin:
            raise RuntimeError(f"{helper} is missing")
        if not os.path.isdir(MILES_CHECKOUT):
            raise RuntimeError(
                f"{input_dir} is a Miles adapter directory, which converts only on the "
                "image of the run that saved it, and this image has no Miles checkout."
            )
        cmd = (
            f"cd {MILES_CHECKOUT} && PYTHONPATH=/root/Megatron-LM:{MILES_CHECKOUT} "
            f"python {shlex.quote(spec.origin)} {paths}"
        )
    else:
        cmd = f"python {NATIVE_LORA_CONVERTER_PATH} {paths}"
    print(f"Converting LoRA adapter for serving: {cmd}")
    subprocess.run(["bash", "-c", cmd], check=True)
    with open(os.path.join(output_dir, CONVERT_COMPLETE_MARKER), "w"):
        pass
    checkpoints_volume.commit()
    return output_dir
