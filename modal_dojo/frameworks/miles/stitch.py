"""Rollout engines as a Stitch run (https://github.com/modal-projects/stitch), outside the training cluster."""

from __future__ import annotations

import inspect
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from modal_dojo.common.errors import DojoConfigError

PACKAGE_SPEC = (
    "stitch @ git+https://github.com/modal-projects/stitch"
    "@5904c267cac38ff645f0f8914eba1656fd468108"
)
DEFAULT_DOCKER_IMAGE = "radixark/miles:dev-202612170955"
DEFAULT_MILES_GIT_REF = "modal-projects/miles@e7a715988fe640a500d0ad891d09d77ac4fb20be"
DEFAULT_SGLANG_GIT_REF = (
    "modal-projects/sglang@1fe428b5ab9f6e2d9fc306863d007c32ae20a4c7"
)
GPU_DELTA_PROTOCOL_PATH = "miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta"
# Weight deltas use nvCOMP on GPUs; aiohttp zstd replies need backports.zstd on Python <3.14.
NVCOMP_INSTALL = (
    "python3 -m pip install --no-deps nvidia-libnvcomp-cu13==6.0.0.12 "
    "&& python3 -m pip install backports.zstd"
)
# Installs the miles-gpu-delta plugin (registers the sglang.srt.plugins entry point).
MILES_GPU_DELTA_INSTALL = (
    "test ! -d /root/miles/packages/miles-gpu-delta "
    "|| python3 -m pip install --no-deps --no-build-isolation -e /root/miles/packages/miles-gpu-delta"
)
DISK_LORA_STAGING_DIR = "/tmp/stitch-versions"
DEFAULT_PRIORITY_VALUE = "-1000000"
_PRIORITY_COMPATIBLE_POLICIES = frozenset({"fcfs", "lof"})
_PER_ENGINE_FLAGS = (
    "--model-path",
    "--host",
    "--port",
    "--nccl-port",
    "--nnodes",
    "--node-rank",
    "--dist-init-addr",
    "--base-gpu-id",
    "--gpu-id-step",
    "--gated-launch-port",
    "--random-seed",
)


def _extra_value(miles: Any, key: str, default: Any = None) -> Any:
    extra = getattr(miles, "extra_config", None)
    if isinstance(extra, dict) and key in extra:
        return extra[key]
    return getattr(miles, key, default)


def weight_transfer_mode(miles: Any) -> str:
    """Resolve the Miles weight transfer mode for a Stitch run.

    Honors an explicit ``update_weight_transfer_mode``; otherwise defaults to
    ``disk-lora`` for native single-LoRA runs that serve adapters directly and
    ``custom`` (``miles_gpu_delta``) for full-weight or merged-LoRA runs.
    """
    explicit = _extra_value(miles, "update_weight_transfer_mode")
    if explicit:
        return str(explicit)
    lora_rank = _extra_value(miles, "lora_rank")
    merged = bool(_extra_value(miles, "lora_merge_for_rollout", False))
    mode = _extra_value(miles, "megatron_to_hf_mode", "bridge")
    if lora_rank and not merged and mode == "raw":
        return "disk-lora"
    return "custom"


def uses_online_eval(miles: Any, eval_dataset: Any = None) -> bool:
    """True when a Stitch run should launch a scale-to-zero eval pool for ``--eval-external-url``."""
    if _extra_value(miles, "eval_external_url"):
        return False
    if _extra_value(miles, "eval_interval") is None:
        return False
    return bool(
        eval_dataset is not None
        or _extra_value(miles, "eval_prompt_data")
        or _extra_value(miles, "eval_config")
    )


def uses_upload_versions(transfer_mode: str) -> bool:
    """``disk-lora`` stages self-contained adapters locally and pushes via ``batch_upload``."""
    return transfer_mode == "disk-lora"


def pause_mode(miles: Any) -> str:
    """Resolve the SGLang pause mode passed to Stitch's ``SGLangConfig``."""
    return str(_extra_value(miles, "pause_generation_mode") or "in_place")


def extra_config(
    url: str,
    versions: str,
    *,
    transfer_mode: str,
    eval_url: str | None = None,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return Miles ``extra_config`` keys connecting the trainer to a Stitch run."""
    current = existing or {}
    cfg: dict[str, Any] = {
        "rollout_external_url": url,
        "update_weight_transfer_mode": transfer_mode,
    }
    if transfer_mode == "custom":
        cfg["custom_weight_transfer_protocol_path"] = current.get(
            "custom_weight_transfer_protocol_path", GPU_DELTA_PROTOCOL_PATH
        )
    if eval_url:
        cfg["eval_external_url"] = current.get("eval_external_url", eval_url)
    if uses_upload_versions(transfer_mode):
        cfg["update_weight_disk_dir"] = current.get(
            "update_weight_disk_dir", DISK_LORA_STAGING_DIR
        )
        cfg["custom_update_weight_post_write_path"] = current.get(
            "custom_update_weight_post_write_path", "stitch.trainer.upload_versions"
        )
    else:
        cfg["update_weight_disk_dir"] = current.get("update_weight_disk_dir", versions)
        cfg["custom_update_weight_post_write_path"] = current.get(
            "custom_update_weight_post_write_path", "stitch.trainer.commit_versions"
        )
    return cfg


def _resolve_proxy_api_key(
    source: Mapping[str, str], *, include_dojo_env: bool = True
) -> str:
    """Resolve Modal proxy auth as ``wk-<id>.ws-<secret>`` from standard env vars."""
    for var in ("MILES_ROLLOUT_EXTERNAL_API_KEY", "MODAL_PROXY_TOKEN"):
        if token := source.get(var, "").strip():
            return token
    pairs = [("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET")]
    if include_dojo_env:
        pairs.append(("MODAL_KEY", "MODAL_SECRET"))
    for key_var, secret_var in pairs:
        key = source.get(key_var, "").strip()
        secret = source.get(secret_var, "").strip()
        if key and secret:
            return f"{key}.{secret}"
    return ""


def trainer_env(
    versions_volume: str,
    *,
    versions: str,
    versions_mount: str,
    transfer_mode: str,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build Ray runtime env vars needed by Miles and Stitch's post-write hooks."""
    source = os.environ if environ is None else environ
    api_key = _resolve_proxy_api_key(source)
    if not api_key:
        raise DojoConfigError(
            "Missing Stitch proxy auth credentials in training container "
            "(expected MILES_ROLLOUT_EXTERNAL_API_KEY, MODAL_PROXY_TOKEN, "
            "MODAL_PROXY_TOKEN_ID/MODAL_PROXY_TOKEN_SECRET, or MODAL_KEY/MODAL_SECRET)."
        )

    env: dict[str, str] = {
        "MILES_ROLLOUT_EXTERNAL_API_KEY": api_key,
        "STITCH_VERSIONS_VOLUME": versions_volume,
    }
    if uses_upload_versions(transfer_mode):
        prefix = str(PurePosixPath(versions).relative_to(PurePosixPath(versions_mount)))
        env["STITCH_VERSIONS_PREFIX"] = "" if prefix == "." else prefix
    return env


def proxy_auth_secrets() -> list[Any]:
    """Validate and forward Modal proxy auth for Stitch as ``MILES_ROLLOUT_EXTERNAL_API_KEY``.

    Priority:
      1. ``MILES_ROLLOUT_EXTERNAL_API_KEY`` env var.
      2. Official Modal proxy-token env vars (``MODAL_PROXY_TOKEN`` or
         ``MODAL_PROXY_TOKEN_ID``/``MODAL_PROXY_TOKEN_SECRET``).
      3. Dojo proxy auth (``MODAL_KEY``/``MODAL_SECRET`` env or
         ``~/.modal-dojo.toml`` via ``modal-dojo set-proxy-auth``).
    """
    from modal import Secret

    from modal_dojo.common.config import load_proxy_auth

    if api_key := _resolve_proxy_api_key(os.environ, include_dojo_env=False):
        return [Secret.from_dict({"MILES_ROLLOUT_EXTERNAL_API_KEY": api_key})]

    if load_proxy_auth():
        key = os.environ.get("MODAL_KEY", "").strip()
        secret = os.environ.get("MODAL_SECRET", "").strip()
        if key and secret:
            return [
                Secret.from_dict({"MILES_ROLLOUT_EXTERNAL_API_KEY": f"{key}.{secret}"})
            ]

    raise DojoConfigError(
        "Stitch requires a Modal proxy-auth token to authenticate trainer requests "
        "to the rollout pool. Run `modal-dojo set-proxy-auth`, or create one with "
        "`modal workspace proxy-tokens create` and set MODAL_PROXY_TOKEN "
        "(or MODAL_PROXY_TOKEN_ID/MODAL_PROXY_TOKEN_SECRET, MODAL_KEY/MODAL_SECRET, "
        "or MILES_ROLLOUT_EXTERNAL_API_KEY)."
    )


def engine_image(
    miles_image: str,
    fallback_commands: list[str],
    *,
    modal_image_id: str | None = None,
) -> tuple[str, list[str]]:
    """Reuse the trainer's prebuilt Modal Image ID (`im-...`) when available to skip rebuilding."""
    image_id = (
        os.environ.get("MODAL_IMAGE_ID", "").strip()
        if modal_image_id is None
        else modal_image_id.strip()
    )
    if image_id.startswith("im-"):
        return image_id, []
    return miles_image, list(fallback_commands)


def model_args_argv(miles: Any, miles_root: str, model_args_cmd: str) -> list[str]:
    """Expand model architecture flags from either ``miles_model_script`` or ``miles_model_name``."""
    model_script = getattr(miles, "miles_model_script", "") or ""
    if model_script:
        script_path = Path(miles_root) / model_script
        out = subprocess.run(
            [
                "bash",
                "-lc",
                f'source {shlex.quote(str(script_path))} && printf "%s\\0" "${{MODEL_ARGS[@]}}"',
            ],
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        return [token for token in out.decode("utf-8").split("\0") if token]
    if model_args_cmd:
        return subprocess.run(
            shlex.split(model_args_cmd),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout.split()
    return []


def _apply_priority_flags(
    flags: dict[str, str], *, fully_async: bool
) -> dict[str, str]:
    """Enable SGLang request priority scheduling for fully-async runs when policy permits."""
    result = dict(flags)
    if not fully_async:
        return result
    policy = result.get("--schedule-policy")
    if policy is not None and policy not in _PRIORITY_COMPATIBLE_POLICIES:
        return result
    result.setdefault("--enable-priority-scheduling", "")
    result.setdefault("--schedule-policy", "fcfs")
    result.setdefault("--default-priority-value", DEFAULT_PRIORITY_VALUE)
    return result


def engine_launch(
    argv: list[str], env: dict[str, str]
) -> tuple[dict[str, str], dict[str, str], int]:
    """In a child process: building SGLang's arguments reads the GPU, which the trainer keeps."""
    built = subprocess.run(
        ["python3", "-m", __name__, *argv],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    flags, engine_env, gpus = json.loads(built.stdout.splitlines()[-1])
    return flags, engine_env, gpus


def _launch_from_miles(argv: list[str]) -> tuple[dict[str, str], dict[str, str], int]:
    """How Miles launches each rollout engine: its flags, its environment and its GPUs."""
    from miles.backends.sglang_utils.server_args_utils import server_args_to_argv
    from miles.backends.sglang_utils.sglang_engine import (
        _compute_server_args,
        compute_health_check_timeout_seconds,
    )
    from miles.ray.specs.inference import compute_inference_engine_env_vars
    from miles.utils.arguments import parse_args

    sys.argv = ["train_async.py", *argv]
    args = parse_args()
    # An external rollout plans no engines of its own: these are the ones Miles would launch, on
    # rollout_num_gpus_per_engine GPUs with its server args' TP and PP.
    gpus = args.rollout_num_gpus_per_engine
    tp_size, pp_size = (
        args.sglang.base_args["tp_size"],
        args.sglang.base_args["pp_size"],
    )
    # Newer Miles also takes the address clients reach the engine at (its output store's);
    # this plan binds nothing, so it is the bind host.
    reachable = (
        {"reachable_host": "127.0.0.1"}
        if "reachable_host" in inspect.signature(_compute_server_args).parameters
        else {}
    )
    server = _compute_server_args(
        args,
        node_rank=0,
        dist_init_addr=None,
        nccl_port=None,
        host="127.0.0.1",
        **reachable,
        port=0,
        disaggregation_bootstrap_port=None,
        base_gpu_id=0,
        engine_info_bootstrap_port=None,
        sglang_overrides=None,
        num_gpus_per_engine=gpus,
        tp_size=tp_size,
        pp_size=pp_size,
        gated_launch_port=0,
        random_seed=0,
    )
    flags: dict[str, str] = {}
    for token in server_args_to_argv(server):
        if token.startswith("--"):
            flag, flags[token] = token, ""
        else:
            flags[flag] = f"{flags[flag]} {token}".strip()
    flags = {k: v for k, v in flags.items() if k not in _PER_ENGINE_FLAGS}
    flags = _apply_priority_flags(
        flags, fully_async=bool(getattr(args, "fully_async", False))
    )
    engine_env = compute_inference_engine_env_vars(
        args,
        tp_size=tp_size,
        pp_size=pp_size,
        health_check_timeout_seconds=compute_health_check_timeout_seconds(
            pp_size=pp_size
        ),
    )
    return flags, engine_env, gpus


if __name__ == "__main__":
    print(json.dumps(_launch_from_miles(sys.argv[1:])))
