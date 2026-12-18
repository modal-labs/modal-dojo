"""SGLang server subprocess helpers.

Stateless functions for launching, health-checking, warming up, and
tearing down an SGLang ``launch_server`` subprocess. These are composed
by the ``SGLangEndpoint`` Modal server class in ``serve_sglang.py`` — the
endpoint *is* the Modal class, and these helpers are the plumbing it
drives from ``@modal.enter()`` / ``@modal.exit()``.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Collection, Mapping, Sequence

# Operational flags that always apply, independent of the recipe.
DEFAULT_OPERATIONAL_ARGS: dict[str, str] = {
    "--enable-metrics": "",
    "--decode-log-interval": "1",
    "--enable-cache-report": "",
    "--model-loader-extra-config": '{"enable_multithread_load":true,"num_threads":64}',
}


def server_arg_names(server_args_cls: Any) -> set[str]:
    """Argument names ``sglang.launch_server`` accepts, from SGLang's own CLI parser.

    ``server_args_cls`` is ``sglang.srt.server_args.ServerArgs``. It is a
    dataclass in some SGLang builds and a msgspec ``Struct`` in others, but
    every build registers its flags through ``ServerArgs.add_cli_args``.
    """
    return {action.dest for action in _server_arg_actions(server_args_cls)}


def negatable_server_arg_names(server_args_cls: Any) -> set[str]:
    """Argument names that also take a ``--no-`` flag, such as ``--no-enable-decoder-swa-bounded-replay``."""
    return {
        action.dest
        for action in _server_arg_actions(server_args_cls)
        if any(option.startswith("--no-") for option in action.option_strings)
    }


def _server_arg_actions(server_args_cls: Any) -> list[Any]:
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    server_args_cls.add_cli_args(parser)
    return parser._actions


def rollout_server_flags(
    rollout_args: Mapping[str, Any],
    accepted: Collection[str],
    negatable: Collection[str] = (),
) -> dict[str, str | list[str]]:
    """Launch flags for the ``ServerArgs`` values whose field names are ``accepted``.

    A training run's rollout settings include trainer-only names; the caller
    passes the running SGLang's ``ServerArgs`` field names so those drop out.
    ``True`` becomes a bare flag, ``False`` becomes ``--no-<flag>`` for the
    ``negatable`` names and is otherwise omitted, as is ``None``, lists become
    one argument per item, and dicts become JSON.
    """
    flags: dict[str, str | list[str]] = {}
    for name, value in rollout_args.items():
        if name in negatable and value is False:
            flags["--no-" + name.replace("_", "-")] = ""
            continue
        if name not in accepted or value is None or value is False:
            continue
        flag = "--" + name.replace("_", "-")
        if value is True:
            flags[flag] = ""
        elif isinstance(value, (list, tuple)):
            flags[flag] = [str(item) for item in value]
        elif isinstance(value, dict):
            flags[flag] = json.dumps(value)
        else:
            flags[flag] = str(value)
    return flags


def merge_rollout_server_args(
    server_args: Mapping[str, str | list[str]],
    rollout_args: Mapping[str, Any],
    accepted: Collection[str],
    negatable: Collection[str] = (),
) -> tuple[dict[str, str | list[str]], list[str]]:
    """``server_args`` over the accepted rollout settings, and the names dropped."""
    merged = {**rollout_server_flags(rollout_args, accepted, negatable), **server_args}
    return merged, sorted(set(rollout_args) - set(accepted))


def build_server_cmd(
    *,
    model_path: str,
    port: int = 8000,
    tp: int | None = None,
    dp: int | None = None,
    extra_server_args: Mapping[str, str | list[str]] | None = None,
) -> list[str]:
    """Build the ``sglang.launch_server`` argv."""
    cmd = [
        "python",
        "-m",
        "sglang.launch_server",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--model-path",
        model_path,
    ]
    if tp is not None:
        cmd.extend(["--tp", str(tp)])
    if dp is not None:
        cmd.extend(["--attn-dp-size", str(dp)])

    merged = {**DEFAULT_OPERATIONAL_ARGS, **(extra_server_args or {})}
    for key, value in merged.items():
        if value == "":
            cmd.append(key)
        elif isinstance(value, list):
            cmd.extend([key, *value])
        else:
            cmd.extend([key, value])
    return cmd


def rewrite_chat_template_kwargs(
    extra_server_args: Mapping[str, Any] | None,
    *,
    model_path: str,
) -> dict[str, Any]:
    """Convert ``--chat-template-kwargs`` to ``--chat-template``.

    SGLang doesn't expose ``--chat-template-kwargs`` as a CLI flag
    (it's a per-request API parameter only).  Work around this by
    downloading the model's chat template from its tokenizer config,
    prepending Jinja ``{% set %}`` statements for the requested
    kwargs, and pointing sglang at the modified template file.

    Returns a copy of ``extra_server_args`` with the rewrite applied.
    """
    args = dict(extra_server_args or {})
    raw = args.pop("--chat-template-kwargs", None)
    if raw is None:
        return args

    kwargs = json.loads(raw) if isinstance(raw, str) else raw

    template = _load_chat_template(model_path)
    if not template:
        print(
            "[sglang] warning: could not load chat template from model; "
            "ignoring --chat-template-kwargs"
        )
        return args

    prefix = "\n".join(f"{{% set {k} = {json.dumps(v)} %}}" for k, v in kwargs.items())
    path = "/tmp/_sglang_chat_template.jinja"
    with open(path, "w") as f:
        f.write(prefix + "\n" + template)

    args["--chat-template"] = path
    print(f"[sglang] rewrote --chat-template-kwargs as --chat-template {path}")
    return args


def _load_chat_template(model_path: str) -> str:
    """Return the model's Jinja chat template string, or ``""``."""
    import os

    config = None
    # Local checkpoint path
    local = os.path.join(model_path, "tokenizer_config.json")
    if os.path.isfile(local):
        with open(local) as f:
            config = json.load(f)
    else:
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(model_path, "tokenizer_config.json")
            with open(path) as f:
                config = json.load(f)
        except Exception as exc:
            print(f"[sglang] failed to download tokenizer_config.json: {exc}")
            return ""

    template = config.get("chat_template", "")
    if isinstance(template, list):
        template = next(
            (t["template"] for t in template if t.get("name") == "default"),
            template[0]["template"] if template else "",
        )
    return template


def redact_api_key(cmd: Sequence[str]) -> list[str]:
    """``cmd`` with the value of any ``--api-key`` hidden, for printing."""
    shown = list(cmd)
    for i, arg in enumerate(shown):
        if arg.startswith("--api-key="):
            shown[i] = "--api-key=***"
        elif arg == "--api-key" and i + 1 < len(shown):
            shown[i + 1] = "***"
    return shown


def start_server(cmd: list[str], *, hide: str | None = None) -> subprocess.Popen:
    """Launch the SGLang server subprocess, with ``hide`` masked in its output."""
    print(f"[sglang] starting: {shlex.join(redact_api_key(cmd))}")
    if not hide:
        return subprocess.Popen(cmd)
    # SGLang logs its server_args, api_key included (newer releases redact it).
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for source, sink in ((proc.stdout, sys.stdout), (proc.stderr, sys.stderr)):
        threading.Thread(
            target=_copy_masked, args=(source, sink, hide), daemon=True
        ).start()
    return proc


def _copy_masked(source: Any, sink: Any, hide: str) -> None:
    for line in iter(source.readline, b""):
        sink.write(line.decode(errors="replace").replace(hide, "***"))
        sink.flush()


def wait_for_server_ready(
    proc: subprocess.Popen,
    *,
    port: int,
    timeout: float,
    poll_interval: float = 5.0,
) -> None:
    """Poll the SGLang ``/health`` endpoint until ready or the process dies."""
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"

    while time.time() < deadline:
        if (rc := proc.poll()) is not None:
            raise subprocess.CalledProcessError(rc, cmd=redact_api_key(proc.args))
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if 200 <= resp.getcode() < 300:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_interval)

    raise TimeoutError(f"SGLang health check timed out after {timeout}s on port {port}")


def warmup_chat_completions(
    *,
    port: int,
    payload: Mapping[str, Any],
    successful_requests: int = 3,
    request_timeout: float = 30.0,
    api_key: str | None = None,
) -> None:
    """Send a few chat-completion requests to warm caches and JIT."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(dict(payload)).encode()

    for i in range(successful_requests):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=request_timeout):
                pass
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            print(f"[sglang] warmup {i + 1}/{successful_requests} failed: {exc}")


def stop_server(proc: subprocess.Popen | None) -> None:
    """Terminate the SGLang server subprocess, escalating to kill if needed."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
