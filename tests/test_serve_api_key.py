"""Serving a deployment that requires an API key, from a Modal Secret, as a Bearer token."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from modal_dojo.deploy_recipes.sglang_recipe import SglangRecipe
from modal_dojo.deploy_recipes.sglang_recipe import _sglang_endpoint as endpoint
from modal_dojo.deploy_recipes.sglang_recipe.serve_sglang import (
    build_sglang_serve_app,
)
from modal_dojo.deploy_recipes.vllm_recipe import VllmRecipe
from modal_dojo.deploy_recipes.vllm_recipe.serve_vllm import build_vllm_serve_app
from modal_dojo.remote import serving

# Starts with "-", as a random URL-safe key can.
KEY = "-test-key-not-a-secret"


class _FakeApp:
    captured: dict = {}

    def __init__(self, *_args, **_kwargs):
        pass

    def server(self, **kwargs):
        _FakeApp.captured = kwargs
        return lambda cls: cls


@pytest.mark.parametrize(
    "build",
    [
        lambda **kwargs: build_sglang_serve_app(recipe=SglangRecipe(), **kwargs),
        lambda **kwargs: build_vllm_serve_app(recipe=VllmRecipe(), **kwargs),
    ],
)
@pytest.mark.parametrize("api_key_secret", [None, "eval-key"])
def test_an_app_with_an_api_key_mounts_its_secret(build, api_key_secret):
    with (
        patch("modal.App", _FakeApp),
        patch("modal.Image"),
        patch("modal.Volume"),
        patch("modal_dojo.common.hf_secrets", return_value=[]),
        patch("modal.Secret.from_name", side_effect=lambda *a, **k: (a, k)),
    ):
        build(
            app_name="serve",
            model_path="org/model",
            served_model_name="model",
            api_key_secret=api_key_secret,
        )

    captured = _FakeApp.captured
    spec = json.loads(captured["env"][serving.SERVE_SPEC_ENV])
    assert spec.get("api_key", False) is (api_key_secret is not None)
    if api_key_secret is None:
        assert captured["secrets"] == []
    else:
        assert captured["secrets"] == [
            (("eval-key",), {"required_keys": [serving.API_KEY_ENV]})
        ]


def _start_sglang(monkeypatch, *, api_key: bool):
    monkeypatch.setenv(
        serving.SERVE_SPEC_ENV,
        json.dumps(
            {
                "model_path": "org/model",
                "served_model_name": "model",
                "port": 8000,
                "tp": 1,
                "dp": None,
                "startup_timeout": 60,
                "server_args": {},
                "api_key": api_key,
            }
        ),
    )
    with (
        patch.object(endpoint, "start_server") as start,
        patch.object(endpoint, "wait_for_server_ready"),
        patch.object(endpoint, "warmup_chat_completions") as warmup,
    ):
        server = serving.SGLangEndpoint()
        serving.SGLangEndpoint.__dict__["start"]._get_raw_f()(server)
    assert start.call_args.kwargs["hide"] == (KEY if api_key else None)
    return start.call_args.args[0], warmup.call_args.kwargs


def test_sglang_requires_the_secret_s_key_and_warms_up_with_it(monkeypatch):
    monkeypatch.setenv(serving.API_KEY_ENV, KEY)

    cmd, warmup = _start_sglang(monkeypatch, api_key=True)

    assert f"--api-key={KEY}" in cmd
    assert warmup["api_key"] == KEY
    # Without one, the server takes any request that reaches it.
    cmd, warmup = _start_sglang(monkeypatch, api_key=False)
    assert not any(arg.startswith("--api-key") for arg in cmd)
    assert warmup["api_key"] is None


def test_a_server_whose_secret_lacks_the_key_doesn_t_start(monkeypatch):
    monkeypatch.delenv(serving.API_KEY_ENV, raising=False)

    with pytest.raises(RuntimeError, match=serving.API_KEY_ENV):
        _start_sglang(monkeypatch, api_key=True)


@pytest.mark.parametrize("flag", [["--api-key", KEY], [f"--api-key={KEY}"]])
def test_the_key_is_never_printed(capsys, flag):
    cmd = ["python", "-m", "sglang.launch_server", *flag, "--port", "1"]

    with patch.object(subprocess, "Popen") as popen:
        popen.return_value.args = cmd
        popen.return_value.poll.return_value = 1
        proc = endpoint.start_server(cmd)
        with pytest.raises(subprocess.CalledProcessError) as failed:
            endpoint.wait_for_server_ready(proc, port=1, timeout=5)

    assert popen.call_args.args[0] == cmd
    assert KEY not in capsys.readouterr().out
    assert KEY not in str(failed.value)


def test_the_server_s_own_output_hides_the_key(capfd, monkeypatch):
    # SGLang logs its server_args, api_key included.
    monkeypatch.setenv("TEST_KEY", KEY)
    script = (
        "import os, sys; key = os.environ['TEST_KEY']; "
        "print(f'api_key={key}'); print(f'{key}!', file=sys.stderr)"
    )

    proc = endpoint.start_server([sys.executable, "-c", script], hide=KEY)
    proc.wait(timeout=30)
    out = err = ""
    deadline = time.monotonic() + 10
    while "!" not in err and time.monotonic() < deadline:
        time.sleep(0.05)
        new_out, new_err = capfd.readouterr()
        out, err = out + new_out, err + new_err
    assert KEY not in out + err
    assert "api_key=***" in out
    assert "***!" in err


def test_vllm_reads_the_key_from_its_environment(monkeypatch):
    monkeypatch.setenv(serving.API_KEY_ENV, KEY)
    monkeypatch.setenv(
        serving.SERVE_SPEC_ENV,
        json.dumps(
            {
                "model_path": "org/model",
                "served_model_name": "model",
                "port": 8000,
                "n_gpu": 1,
                "extra_args": [],
                "api_key": True,
            }
        ),
    )

    with patch.object(subprocess, "Popen") as popen:
        serving.Server.__dict__["startup"]._get_raw_f()(serving.Server())

    command = popen.call_args.args[0]
    assert KEY not in command
    assert popen.call_args.kwargs["env"]["VLLM_API_KEY"] == KEY


def test_warmup_sends_the_key_as_a_bearer_token():
    with patch("urllib.request.urlopen") as urlopen:
        endpoint.warmup_chat_completions(
            port=1, payload={}, successful_requests=1, api_key=KEY
        )

    request = urlopen.call_args.args[0]
    assert request.get_header("Authorization") == f"Bearer {KEY}"
