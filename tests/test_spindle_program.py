"""Custom Tinker programs through SpindleRecipe."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import modal
import pytest

from modal_dojo import common
from modal_dojo.common import launcher_helpers
from modal_dojo.common.errors import DojoConfigError
from modal_dojo.frameworks.spindle.app import build_spindle_app

MODEL = "Qwen/Qwen3.5-2B"


def test_spindle_lock_uses_meteorjson_instead_of_orjson():
    lock_path = Path(__file__).resolve().parents[1] / "uv.lock"
    with lock_path.open("rb") as lock_file:
        packages = {package["name"] for package in tomllib.load(lock_file)["package"]}

    assert {"meteorjson", "meteorjson-orjson"} <= packages
    assert "orjson" not in packages


def test_spindle_driver_image_excludes_orjson(monkeypatch):
    image = MagicMock()
    for method in (
        "apt_install",
        "run_commands",
        "uv_pip_install",
        "add_local_python_source",
    ):
        getattr(image, method).return_value = image
    monkeypatch.setattr(modal.Image, "debian_slim", lambda **kwargs: image)
    monkeypatch.setattr(modal, "App", MagicMock())
    monkeypatch.setattr(
        launcher_helpers, "resolve_caller_context", lambda: (None, None)
    )
    monkeypatch.setattr(
        launcher_helpers,
        "create_training_volumes",
        lambda *args, **kwargs: (None, "/checkpoints", {"/checkpoints": None}),
    )
    monkeypatch.setattr(common, "hf_secrets", list)
    monkeypatch.setattr(common, "proxy_auth_secrets", list)
    recipe = SimpleNamespace(
        program=SimpleNamespace(model_name=MODEL),
        requirements=None,
        image_overlay=None,
        secrets=[],
        cpu=1,
        memory=1024,
        max_retries=0,
    )
    connection = SimpleNamespace(base_url=None, app_name=None, driver_secrets=list)

    build_spindle_app(recipe, "run-test", "/checkpoints", connection=connection)

    (command,) = image.run_commands.call_args.args
    excludes_path = command.split(" > ", 1)[1]
    assert command.startswith("printf '%s\\n' orjson > ")
    install = image.uv_pip_install.call_args
    assert "meteorjson[orjson]~=3.13.0" in install.args
    assert install.kwargs["extra_options"] == f"--excludes {excludes_path}"


def test_custom_program_uses_backend_requirements_and_no_implicit_retries(monkeypatch):
    pytest.importorskip("tinker_cookbook")
    from modal_dojo import SpindleRecipe
    from modal_dojo.frameworks.spindle.app import _dataset_name
    from modal_dojo.frameworks.spindle.reporting import new_training_run

    monkeypatch.delenv("TINKER_BASE_URL", raising=False)
    monkeypatch.delenv("TINKER_API_KEY", raising=False)

    class Program:
        model_name = MODEL

        async def run(self, client, ctx):
            pass

    program = Program()
    recipe = SpindleRecipe(program, context_length=32768, trainer_gpu="H100")
    assert recipe.program is program
    assert recipe.max_retries == 0
    assert recipe.requirements.model_name == MODEL
    assert recipe.requirements.context_length == 32768
    assert recipe.requirements.overrides == {"trainer_gpu": "H100"}
    assert recipe.requirements.max_tokens == 0
    assert _dataset_name(program) == "Program"
    run = new_training_run(program, "run-test", "/checkpoints/run-test")
    assert run.source_model["model_name"] == MODEL
    assert "program" in run.config["recipe"]
    assert SpindleRecipe(program, max_retries=2).max_retries == 2

    class SynchronousProgram:
        model_name = MODEL

        def run(self, client, ctx):
            pass

    with pytest.raises(DojoConfigError, match="async method"):
        SpindleRecipe(SynchronousProgram())


def test_full_parameterization_selects_full_backends_and_creates_full_clients(
    monkeypatch,
):
    pytest.importorskip("tinker_cookbook")
    import tinker
    from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture

    from modal_dojo import SpindleRecipe
    from modal_dojo.frameworks.spindle.launcher import routed_clients

    class Program:
        model_name = MODEL

        async def run(self, client, ctx):
            pass

    requirements = SpindleRecipe(
        Program(), context_length=65536, parameterization="full"
    ).requirements
    row = {"base_model": MODEL, "max_context_length": 65536}
    assert requirements.fits({**row, "parameterization": "full"})
    assert not requirements.fits({**row, "parameterization": "lora"})

    created = []

    async def create_full(service, model, **kwargs):
        created.append(("full", model, kwargs))
        return "client"

    async def create_lora(self, model, *args, **kwargs):
        created.append(("lora", model, kwargs))

    monkeypatch.setitem(
        sys.modules,
        "spindle.client",
        SimpleNamespace(
            create_full_training_client_async=create_full,
        ),
    )
    monkeypatch.setattr(
        tinker.ServiceClient, "create_lora_training_client_async", create_lora
    )
    base_url = "https://example.modal.run"
    rollout = {"min_containers": 2}
    with routed_clients(
        base_url, MODEL, "qwen-full", full=True, rollout=rollout
    ) as client_type:
        service = client_type.__new__(client_type)
        service._dojo_route = "qwen-full"
        holder = SimpleNamespace(
            run_coroutine_threadsafe=lambda coro: AwaitableConcurrentFuture(
                ThreadPoolExecutor(1).submit(asyncio.run, coro)
            )
        )
        service._get_session_holder = lambda: holder
        asyncio.run(
            service.create_lora_training_client_async(
                MODEL, rank=32, user_metadata={"a": "b"}
            )
        )
        asyncio.run(service.create_lora_training_client_async("other/model", rank=8))

        assert service.create_lora_training_client(MODEL, rank=32).result() == "client"
    assert created == [
        ("full", "qwen-full", {"user_metadata": {"a": "b"}, "rollout": rollout}),
        ("lora", "other/model", {"rank": 8}),
        ("full", "qwen-full", {"user_metadata": None, "rollout": rollout}),
    ]


@pytest.mark.parametrize(
    "rollout",
    [{"min": 1}, {"min_containers": True}, {"min_containers": 3, "max_containers": 2}],
)
def test_rollout_is_checked_before_launch(rollout):
    pytest.importorskip("tinker_cookbook")
    from modal_dojo import SpindleRecipe

    class Program:
        model_name = MODEL

        async def run(self, client, ctx):
            pass

    with pytest.raises(DojoConfigError, match="rollout"):
        SpindleRecipe(Program(), parameterization="full", rollout=rollout)


def test_phases_are_functions_the_sync_loop_calls():
    pytest.importorskip("tinker_cookbook")
    import inspect

    from tinker_cookbook.rl import train as rl_train

    from modal_dojo.frameworks.spindle.cookbook import _PHASE_FUNCTIONS

    loop = inspect.getsource(rl_train.do_sync_training)
    assert all(f"{name}(" in loop for name in _PHASE_FUNCTIONS.values())
