# ── Checkpoint ───────────────────────────────────────────────────────────────

from __future__ import annotations

import json
import os
import posixpath
import re
import time
from dataclasses import dataclass
from enum import Enum

import modal
from modal import Volume
from modal.exception import NotFoundError

from modal_dojo.common.errors import DojoConfigError
from modal_dojo.common.framework import Framework
from modal_dojo.common.models import ModelConfig
from modal_dojo.common.run import TrainingRun
from modal_dojo.common.torch_dist_checkpoint import (
    TORCH_DIST_TRACKER_NAME,
    is_complete_torch_dist_checkpoint,
    parse_torch_dist_iteration,
    parse_torch_dist_tracker,
)
from modal_dojo.deploy_recipes import SglangRecipe, VllmRecipe
from modal_dojo.frameworks.miles.modal_helpers import beam_checkpoint
from modal_dojo.remote import checkpoint_convert

_CHECKPOINTS_MOUNT_FALLBACK = "/checkpoints"
_CONVERT_COMPLETE_MARKER = checkpoint_convert.CONVERT_COMPLETE_MARKER
_HF_CACHE_VOLUME_NAME = "huggingface-cache"
# Miles native-LoRA saves write rank shards to ``iter_*/<this>``.
_LORA_ADAPTER_DIR = "adapter"
# The directory a committed ``adapter`` symlink points to; Miles's retired and staging entries
# carry a suffix after the commit ID.
_COMMITTED_ADAPTER_DIR = re.compile(rf"\.{_LORA_ADAPTER_DIR}\.[0-9a-f]{{16}}")


class CheckpointType(Enum):
    """Whether a checkpoint is Hugging Face weights, Megatron weights or a LoRA adapter."""

    hf = "hf"
    megatron = "megatron"
    # A Miles native-LoRA adapter (``iter_*/adapter``). It is served on its base
    # model; training cannot resume from it through ``resume_from_checkpoint``.
    lora = "lora"
    # A PEFT adapter directory (``adapter_config.json`` and
    # ``adapter_model.safetensors``), served on its base model as is.
    peft = "peft"


@dataclass
class Checkpoint:
    """A complete training checkpoint discovered on a Modal Volume.

    Attributes:
        checkpoint_type: Hugging Face, Megatron or LoRA adapter layout.
        name: Volume directory basename, such as ``iter_0000050``.
        path: Absolute path on the checkpoints volume mount. For a LoRA
            checkpoint, the ``iter_*/adapter`` directory.
        timestamp: POSIX mtime of the checkpoint directory.
        training_run_id: Training run that wrote this checkpoint.
        app_name: Modal app name for the run.
        checkpoints_volume_name: Modal Volume that stores the checkpoint.
        checkpoints_mount_path: Container mount path for that volume.
    """

    checkpoint_type: CheckpointType
    name: str
    path: str
    timestamp: float
    training_run_id: str = ""
    app_name: str = ""
    checkpoints_volume_name: str = ""
    checkpoints_mount_path: str = ""

    @property
    def path_relative_to_volume(self) -> str:
        """Path relative to the checkpoints volume mount."""
        return volume_relative_path(
            self.path, self.checkpoints_mount_path or _CHECKPOINTS_MOUNT_FALLBACK
        )

    @classmethod
    def from_volume(
        cls,
        volume_name: str,
        path: str,
        *,
        checkpoint_type: CheckpointType = CheckpointType.peft,
        name: str = "",
        training_run_id: str = "",
    ) -> Checkpoint:
        """A checkpoint at ``path`` on a Modal Volume that no run lists.

        Use it for an adapter exported outside the Dojo's own layout, such as a
        PEFT adapter written by another pipeline.

        Args:
            volume_name: Modal Volume that holds the checkpoint.
            path: Directory relative to the volume root.
            checkpoint_type: Layout of that directory. Defaults to a PEFT adapter.
            name: Checkpoint name, and the adapter name requests use. Defaults
                to the nearest ``iter_*`` directory in ``path``, else its basename.
            training_run_id: Run that produced it, when known.
        """
        relative = path.strip("/")
        if not relative:
            raise DojoConfigError(
                "Checkpoint path must name a directory on the volume."
            )
        absolute, _ = require_within_volume_mount(
            posixpath.join(_CHECKPOINTS_MOUNT_FALLBACK, relative),
            _CHECKPOINTS_MOUNT_FALLBACK,
        )
        parts = relative.split("/")
        default_name = next(
            (part for part in reversed(parts) if part.startswith("iter_")), parts[-1]
        )
        return cls(
            checkpoint_type=checkpoint_type,
            name=name or default_name,
            path=absolute,
            timestamp=0.0,
            training_run_id=training_run_id,
            checkpoints_volume_name=volume_name,
            checkpoints_mount_path=_CHECKPOINTS_MOUNT_FALLBACK,
        )


def require_within_volume_mount(path: str, mount_path: str) -> tuple[str, str]:
    normalized_path = posixpath.normpath(path)
    normalized_mount = posixpath.normpath(mount_path)
    if not posixpath.isabs(normalized_path) or not posixpath.isabs(normalized_mount):
        raise DojoConfigError(
            f"Path {path!r} and Volume mount {mount_path!r} must be absolute POSIX paths."
        )
    if posixpath.commonpath([normalized_path, normalized_mount]) != normalized_mount:
        raise DojoConfigError(f"Path {path!r} is outside Volume mount {mount_path!r}.")
    return normalized_path, normalized_mount


def volume_relative_path(path: str, mount_path: str) -> str:
    normalized_path, normalized_mount = require_within_volume_mount(path, mount_path)
    relative_path = posixpath.relpath(normalized_path, normalized_mount)
    return "" if relative_path == "." else relative_path


def _is_complete_lora_adapter(
    volume: Volume,
    iter_rel: str,
    children: set[str],
    sizes_on_disk: dict[str, int],
) -> bool:
    """Whether ``iter_rel`` holds an adapter whose completion marker matches the volume."""
    if beam_checkpoint.MARKER not in children or _LORA_ADAPTER_DIR not in children:
        return False
    try:
        raw = b"".join(volume.read_file(f"{iter_rel}/{beam_checkpoint.MARKER}"))
        manifest = json.loads(raw)
    except (FileNotFoundError, NotFoundError, ValueError):
        return False
    return beam_checkpoint.adapter_files_complete(manifest, sizes_on_disk)


def _is_committed_peft_adapter(
    children: set[str], committed: bool, sizes_on_disk: dict[str, int]
) -> bool:
    """Whether an ``iter_*`` directory holds Miles' adapter-volume save: ``adapter``,
    a symlink Miles creates only once the save is complete, to a ``.adapter.<id>``
    directory with a PEFT export."""
    if not committed:
        return False
    return any(
        all(
            sizes_on_disk.get(f"{child}/{name}", 0) > 0
            for name in ("adapter_config.json", "adapter_model.safetensors")
        )
        for child in children
        if child.startswith(f".{_LORA_ADAPTER_DIR}.")
    )


def _is_committed_adapter_dir(
    children: set[str], committed: bool, sizes_on_disk: dict[str, int]
) -> bool:
    """Whether an ``iter_*`` directory holds a committed Miles adapter directory with no PEFT
    export: Miles writes none for an adapter with no plain PEFT form, such as canonical LoRA on
    Qwen3.5's GatedDeltaNet input projections."""
    if not committed:
        return False
    return any(
        sizes_on_disk.get(
            f"{child}/{checkpoint_convert.ADAPTER_DIR_PARAMETRIZATION}", 0
        )
        > 0
        for child in children
        if _COMMITTED_ADAPTER_DIR.fullmatch(child)
    )


def _list_checkpoints(
    checkpoint_dir: str,
    checkpoints_volume_name: str,
    checkpoints_mount_path: str,
    *,
    training_run_id: str = "",
    app_name: str = "",
) -> list[Checkpoint]:
    def _entry_name(entry: object) -> str:
        return getattr(entry, "path", "").rstrip("/").rsplit("/", 1)[-1]

    def _is_dir_entry(entry: object) -> bool:
        is_dir_fn = getattr(entry, "is_dir", None)
        if callable(is_dir_fn):
            return bool(is_dir_fn())
        entry_type = getattr(entry, "type", None)
        if entry_type is None:
            return False
        entry_type_name = getattr(entry_type, "name", "")
        if isinstance(entry_type_name, str):
            return entry_type_name.upper() == "DIRECTORY"
        return False

    def _is_symlink_entry(entry: object) -> bool:
        entry_type_name = getattr(getattr(entry, "type", None), "name", "")
        return isinstance(entry_type_name, str) and entry_type_name.upper() == "SYMLINK"

    checkpoint_dir = checkpoint_dir.rstrip("/")
    if checkpoint_dir == "" or not checkpoints_volume_name:
        return []
    checkpoints_mount_path = checkpoints_mount_path or _CHECKPOINTS_MOUNT_FALLBACK

    rel = volume_relative_path(checkpoint_dir, checkpoints_mount_path)
    volume = Volume.from_name(checkpoints_volume_name, create_if_missing=False)

    try:
        entries = list(volume.iterdir(rel or "/", recursive=True))
    except (FileNotFoundError, NotFoundError):
        return []
    prefix = f"{rel}/" if rel else ""
    top_level = []
    child_names: dict[str, set[str]] = {}
    # File sizes by path under each top-level directory, for LoRA completion checks.
    file_sizes: dict[str, dict[str, int]] = {}
    # Top-level directories whose ``adapter`` is a symlink: Miles' committed adapter saves.
    committed_adapters: set[str] = set()
    for entry in entries:
        parts = entry.path.removeprefix(prefix).split("/")
        if len(parts) == 1:
            top_level.append(entry)
        elif len(parts) == 2:
            child_names.setdefault(parts[0], set()).add(parts[1])
            if parts[1] == _LORA_ADAPTER_DIR and _is_symlink_entry(entry):
                committed_adapters.add(parts[0])
        if len(parts) > 1 and not _is_dir_entry(entry):
            file_sizes.setdefault(parts[0], {})["/".join(parts[1:])] = int(
                getattr(entry, "size", 0) or 0
            )

    tracker_rel = f"{rel}/{TORCH_DIST_TRACKER_NAME}" if rel else TORCH_DIST_TRACKER_NAME
    try:
        raw = b"".join(volume.read_file(tracker_rel))
        tracker_iteration = parse_torch_dist_tracker(raw.decode())
    except (FileNotFoundError, NotFoundError):
        tracker_iteration = None
    checkpoints: list[Checkpoint] = []
    for entry in sorted(
        (entry for entry in top_level if _is_dir_entry(entry)),
        key=_entry_name,
    ):
        name = _entry_name(entry)
        if not name.startswith("iter_") or name.endswith("_hf"):
            continue
        iteration = parse_torch_dist_iteration(name)
        children = child_names.get(name, set())
        if _is_committed_peft_adapter(
            children, name in committed_adapters, file_sizes.get(name, {})
        ):
            # Its symlink marks the save complete, and Miles writes no tracker for it.
            checkpoint_type = CheckpointType.peft
            path = posixpath.join(checkpoint_dir, name, _LORA_ADAPTER_DIR)
        elif _is_committed_adapter_dir(
            children, name in committed_adapters, file_sizes.get(name, {})
        ):
            # No PEFT export: convert_native_lora_checkpoint_to_peft writes the adapter SGLang
            # serves from its adapter state.
            checkpoint_type = CheckpointType.lora
            path = posixpath.join(checkpoint_dir, name, _LORA_ADAPTER_DIR)
        elif (
            tracker_iteration is None
            or iteration is None
            or iteration > tracker_iteration
        ):
            continue
        elif is_complete_torch_dist_checkpoint(children):
            checkpoint_type = CheckpointType.megatron
            path = posixpath.join(checkpoint_dir, name)
        elif _is_complete_lora_adapter(
            volume, f"{prefix}{name}", children, file_sizes.get(name, {})
        ):
            checkpoint_type = CheckpointType.lora
            path = posixpath.join(checkpoint_dir, name, _LORA_ADAPTER_DIR)
        else:
            continue
        checkpoints.append(
            Checkpoint(
                checkpoint_type=checkpoint_type,
                name=name,
                path=path,
                timestamp=float(getattr(entry, "mtime", 0.0)),
                training_run_id=training_run_id,
                app_name=app_name,
                checkpoints_volume_name=checkpoints_volume_name,
                checkpoints_mount_path=checkpoints_mount_path,
            )
        )
    return checkpoints


def _conversion_gpu_spec(
    checkpoint: Checkpoint, recipe: VllmRecipe | SglangRecipe
) -> str:
    run_id = getattr(checkpoint, "training_run_id", "")
    if run_id:
        try:
            training_run = TrainingRun.from_id(run_id)
        except KeyError:
            training_run = None
        if training_run:
            recipe_config = training_run.config.get("recipe", {})
            gpu_type = recipe_config.get("gpu_type")
            n_gpu = recipe_config.get("actor_num_gpus_per_node")
            if gpu_type and n_gpu:
                n_gpu = int(n_gpu)
                return f"{gpu_type}:{n_gpu}" if n_gpu > 1 else str(gpu_type)

    if isinstance(recipe, SglangRecipe):
        gpu = recipe.gpu
        n_gpu = recipe.tp or 1
    else:
        gpu = recipe.gpu
        n_gpu = recipe.n_gpu or 1
    return f"{gpu}:{n_gpu}" if n_gpu > 1 else str(gpu)


def _miles_run_image(training_run_id: str) -> modal.Image | None:
    """The image a Miles training run trained on, if it recorded one."""
    if not training_run_id:
        return None
    try:
        run = TrainingRun.from_id(training_run_id)
    except KeyError:
        return None
    if run.framework is not Framework.MILES or not run.image_id:
        return None
    return modal.Image.from_id(run.image_id)


def _converter(checkpoint: Checkpoint) -> tuple[modal.Image, str]:
    """The image and framework to convert ``checkpoint`` with.

    A Miles run's checkpoint converts on the run's own image, with Miles's converter, which knows
    the weight layouts that image saves (Qwen3.5's linear attention, say); slime's doesn't.
    """
    from modal_dojo.frameworks.slime.launcher import _build_slime_base_image

    image = _miles_run_image(getattr(checkpoint, "training_run_id", ""))
    if image is not None:
        return image.add_local_python_source("modal_dojo", copy=True), "miles"
    image = _build_slime_base_image()
    return image.add_local_python_source("modal_dojo", copy=True), "slime"


def convert_megatron_checkpoint_to_hf(
    checkpoint: Checkpoint,
    model: ModelConfig,
    recipe: VllmRecipe | SglangRecipe | None = None,
) -> Checkpoint:
    """Convert a Megatron checkpoint to Hugging Face format."""
    if checkpoint.checkpoint_type == CheckpointType.hf:
        return checkpoint
    if checkpoint.checkpoint_type in (CheckpointType.lora, CheckpointType.peft):
        # Endpoint.launch reaches here too: Modal Endpoints load full weights only.
        raise DojoConfigError(
            "A LoRA checkpoint is an adapter, not full weights. Serve it on its "
            "base model with CustomDeployment.launch(model, checkpoint)."
        )

    if recipe is None:
        recipe = SglangRecipe()

    checkpoints_volume_name = checkpoint.checkpoints_volume_name
    if checkpoints_volume_name in (None, ""):
        raise DojoConfigError(
            "Cannot convert checkpoint without checkpoints volume metadata."
        )
    checkpoints_mount_path = (
        checkpoint.checkpoints_mount_path or _CHECKPOINTS_MOUNT_FALLBACK
    )
    output_path = f"{checkpoint.path}_hf"
    volume = Volume.from_name(checkpoints_volume_name, create_if_missing=False)
    rel = volume_relative_path(output_path, checkpoints_mount_path)
    marker_rel = (
        f"{rel}/{_CONVERT_COMPLETE_MARKER}" if rel else _CONVERT_COMPLETE_MARKER
    )
    try:
        b"".join(volume.read_file(marker_rel))
    except (FileNotFoundError, NotFoundError):
        pass
    else:
        return Checkpoint(
            checkpoint_type=CheckpointType.hf,
            name=os.path.basename(output_path.rstrip("/")),
            path=output_path,
            timestamp=checkpoint.timestamp,
            training_run_id=checkpoint.training_run_id,
            app_name=checkpoint.app_name,
            checkpoints_volume_name=checkpoints_volume_name,
            checkpoints_mount_path=checkpoints_mount_path,
        )

    model_ref = model.model_name or model.model_path
    if model_ref in (None, ""):
        raise DojoConfigError(
            "Cannot convert a megatron checkpoint without model_name or model_path."
        )

    hf_cache_volume = Volume.from_name(_HF_CACHE_VOLUME_NAME, create_if_missing=True)
    checkpoints_volume = volume
    from modal_dojo.common import hf_secrets

    conversion_app = modal.App("training-gym-checkpoint-convert")
    image, framework = _converter(checkpoint)
    gpu_spec = _conversion_gpu_spec(checkpoint, recipe)

    convert_megatron_to_hf = conversion_app.function(
        image=image,
        gpu=gpu_spec,
        volumes={
            "/root/.cache/huggingface": hf_cache_volume,
            checkpoints_mount_path: checkpoints_volume,
        },
        timeout=4 * 60 * 60,
        secrets=hf_secrets(),
        include_source=False,
        name="convert_megatron_to_hf",
    )(checkpoint_convert.convert_megatron_to_hf)

    with modal.enable_output():
        with conversion_app.run():
            output_path = convert_megatron_to_hf.remote(
                input_dir=checkpoint.path,
                output_dir=output_path,
                model_ref=model_ref,
                revision=model.revision,
                hf_cache_volume_name=_HF_CACHE_VOLUME_NAME,
                checkpoints_volume_name=checkpoints_volume_name,
                framework=framework,
            )

    return Checkpoint(
        checkpoint_type=CheckpointType.hf,
        name=os.path.basename(output_path),
        path=output_path,
        timestamp=time.time(),
        training_run_id=checkpoint.training_run_id,
        app_name=checkpoint.app_name,
        checkpoints_volume_name=checkpoints_volume_name,
        checkpoints_mount_path=checkpoints_mount_path,
    )


def convert_native_lora_checkpoint_to_peft(
    adapter_path: str,
    model: ModelConfig,
    checkpoints_volume_name: str,
    checkpoints_mount_path: str = _CHECKPOINTS_MOUNT_FALLBACK,
    *,
    training_run_id: str = "",
) -> str:
    """Convert a Miles native-LoRA ``iter_*/adapter`` directory to a PEFT adapter at ``<adapter_path>_hf``.

    An adapter directory, the format Miles saves now, converts on the image of the run that saved
    it (``training_run_id``), with Miles's own reader; a legacy one of per-rank shards converts
    with Dojo's converter. A finished conversion is reused: the converter writes a completion
    marker last, and a later call that finds it returns without converting again.
    """
    adapter_path = adapter_path.rstrip("/")
    output_path = f"{adapter_path}_hf"
    marker_rel = (
        f"{volume_relative_path(output_path, checkpoints_mount_path)}/"
        f"{_CONVERT_COMPLETE_MARKER}"
    )
    checkpoints_volume = Volume.from_name(
        checkpoints_volume_name, create_if_missing=False
    )
    try:
        b"".join(checkpoints_volume.read_file(marker_rel))
    except (FileNotFoundError, NotFoundError):
        pass
    else:
        return output_path

    model_ref = model.model_name or model.model_path
    if not model_ref:
        raise DojoConfigError(
            "Cannot convert a LoRA adapter without model_name or model_path."
        )

    hf_cache_volume = Volume.from_name(_HF_CACHE_VOLUME_NAME, create_if_missing=True)
    import importlib.util

    from modal_dojo.common import hf_secrets

    spec = importlib.util.find_spec(
        "modal_dojo.frameworks.miles.modal_helpers.convert_native_lora_to_peft"
    )
    image = _miles_run_image(training_run_id) or (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(
            "torch==2.13.0", index_url="https://download.pytorch.org/whl/cpu"
        )
        .uv_pip_install("numpy==2.5.0", "safetensors==0.8.0", "huggingface-hub==1.21.0")
    )
    image = image.add_local_file(
        spec.origin, checkpoint_convert.NATIVE_LORA_CONVERTER_PATH, copy=True
    ).add_local_python_source("modal_dojo", copy=True)
    conversion_app = modal.App("training-gym-native-lora-convert")

    convert_native_lora_to_peft = conversion_app.function(
        image=image,
        volumes={
            "/root/.cache/huggingface": hf_cache_volume,
            checkpoints_mount_path: checkpoints_volume,
        },
        secrets=hf_secrets(),
        include_source=False,
        # Miles's reader holds the whole adapter in fp32: Inkling-Small's is 24 GB.
        memory=64 * 1024,
        timeout=60 * 60,
        name="convert_native_lora_to_peft",
    )(checkpoint_convert.convert_native_lora_to_peft)

    with modal.enable_output():
        with conversion_app.run():
            return convert_native_lora_to_peft.remote(
                input_dir=adapter_path,
                output_dir=output_path,
                model_ref=model_ref,
                revision=model.revision,
                checkpoints_volume_name=checkpoints_volume_name,
            )
