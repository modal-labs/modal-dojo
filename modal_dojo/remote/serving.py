"""Inference servers deployed by ``modal_dojo.deploy_recipes``.

Each class is a Modal server: ``@modal.enter()`` starts the inference engine
as a subprocess and Modal routes HTTP traffic straight to its port. What to
serve is described by a JSON document in ``SERVE_SPEC_ENV``, set on the
function when the app is built.
"""

from __future__ import annotations

import json
import os
from typing import Any

import modal

SERVE_SPEC_ENV = "MODAL_DOJO_SERVE_SPEC"
# The key of a deployment's API key in the Secret named by ``api_key_secret``.
API_KEY_ENV = "DOJO_API_KEY"


def _serve_spec() -> dict[str, Any]:
    return json.loads(os.environ[SERVE_SPEC_ENV])


def api_key_secrets(api_key_secret: str | None) -> list[modal.Secret]:
    """The Secret holding a deployment's API key, as ``API_KEY_ENV``, if it has one."""
    if api_key_secret is None:
        return []
    return [modal.Secret.from_name(api_key_secret, required_keys=[API_KEY_ENV])]


def _api_key(spec: dict[str, Any]) -> str | None:
    """The key requests must send as ``Authorization: Bearer``, if the spec sets ``api_key``."""
    if not spec.get("api_key"):
        return None
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise RuntimeError(f"The deployment's api_key_secret has no {API_KEY_ENV}")
    return key


class Server:
    """vLLM server. Spec keys: ``model_path``, ``served_model_name``,
    ``port``, ``n_gpu``, ``extra_args``, and optionally ``api_key``, to
    require ``API_KEY_ENV``'s value as a Bearer token."""

    @modal.enter()
    def startup(self):
        import subprocess

        spec = _serve_spec()
        model_path = spec["model_path"]

        if model_path.startswith("/") and os.path.isdir(model_path):
            hf_config_path = os.path.join(model_path, "config.json")
            if not os.path.exists(hf_config_path):
                print("[modal-dojo] Converting checkpoint from mt to hf for serving.")

        cmd = [
            "vllm",
            "serve",
            "--uvicorn-log-level=info",
            model_path,
            "--served-model-name",
            spec["served_model_name"],
            "--host",
            "0.0.0.0",
            "--port",
            str(spec["port"]),
            "--tensor-parallel-size",
            str(spec["n_gpu"]),
            *spec["extra_args"],
        ]
        print(*cmd)
        env = os.environ.copy()
        if api_key := _api_key(spec):
            # vLLM reads the key from its environment, which keeps it off the command line.
            env["VLLM_API_KEY"] = api_key
        subprocess.Popen(" ".join(cmd), shell=True, env=env)


class SGLangEndpoint:
    """SGLang server. Spec keys: ``model_path``, ``served_model_name``,
    ``port``, ``tp``, ``dp``, ``server_args``, ``startup_timeout``, and
    optionally ``request_model``, the ``model`` warmup requests send (a LoRA
    deployment's ``<served_model_name>:<adapter>``, so warmup runs the
    adapter's path), ``default_adapter``, an adapter a proxy on ``port``
    applies to requests that select none, with SGLang one port above,
    ``rollout_server_args``, ``ServerArgs`` values
    filtered against this SGLang build's launch flags before ``server_args``
    override them, and ``api_key``, to require ``API_KEY_ENV``'s value as a
    Bearer token."""

    @modal.enter()
    def start(self):
        from modal_dojo.deploy_recipes.sglang_recipe._sglang_endpoint import (
            build_server_cmd,
            merge_rollout_server_args,
            negatable_server_arg_names,
            rewrite_chat_template_kwargs,
            server_arg_names,
            start_server,
            wait_for_server_ready,
            warmup_chat_completions,
        )

        spec = _serve_spec()
        model_path = spec["model_path"]
        default_adapter = spec.get("default_adapter")
        port = spec["port"] + 1 if default_adapter else spec["port"]
        served_model_name = spec.get("request_model") or spec["served_model_name"]

        server_args = spec["server_args"]
        if rollout_args := spec.get("rollout_server_args"):
            from sglang.srt.server_args import (  # pyright: ignore[reportMissingImports]  # sglang is installed only in serving images
                ServerArgs,
            )

            if spec["dp"] is not None:
                # build_server_cmd emits the explicit DP setting separately.
                rollout_args = rollout_args.copy()
                rollout_args.pop("attn_dp_size", None)
            server_args, dropped = merge_rollout_server_args(
                server_args,
                rollout_args,
                server_arg_names(ServerArgs),
                negatable_server_arg_names(ServerArgs),
            )
            if dropped:
                print(f"[modal-dojo] Not SGLang server arguments, skipped: {dropped}")
        args = rewrite_chat_template_kwargs(server_args, model_path=model_path)
        cmd = build_server_cmd(
            model_path=model_path,
            port=port,
            tp=spec["tp"],
            dp=spec["dp"],
            extra_server_args=args,
        )
        api_key = _api_key(spec)
        if api_key:
            # One argument, so a key that starts with "-" isn't read as a flag.
            cmd.append(f"--api-key={api_key}")
        self.proc = start_server(cmd, hide=api_key)
        wait_for_server_ready(
            self.proc,
            port=port,
            timeout=float(spec["startup_timeout"]),
        )
        warmup_chat_completions(
            port=port,
            payload={
                "model": served_model_name,
                "messages": [{"role": "user", "content": "Reply with exactly OK."}],
                "max_tokens": 8,
                "temperature": 0,
            },
            successful_requests=2,
            request_timeout=60.0,
            api_key=api_key,
        )
        if default_adapter:
            from modal_dojo.deploy_recipes.sglang_recipe._lora_proxy import serve

            self.proxy = serve(spec["port"], port, default_adapter)
        print(f"[modal-dojo] SGLang serving {served_model_name} ready.")

    @modal.exit()
    def stop(self):
        from modal_dojo.deploy_recipes.sglang_recipe._sglang_endpoint import (
            stop_server,
        )

        stop_server(getattr(self, "proc", None))
