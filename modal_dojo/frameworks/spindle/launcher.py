"""Resolve a model backend and run its Tinker client in the Dojo driver."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os

import httpx

from modal_dojo.common.errors import DojoConfigError

from .connection import proxy_headers_for, validate_url
from .deployment import (
    SERVER_NAME,
    SPINDLE_VERSION,
    Requirements,
    ensure_backend,
    request_json,
)


def check_server(
    base_url: str,
    api_key: str,
    requirements: Requirements,
    *,
    server_app: str | None = None,
    provision: bool = False,
) -> dict[str, str | int | None]:
    """Validate a Tinker service; only the driver may provision Spindle backends."""
    base_url = validate_url(base_url)
    with httpx.Client(
        base_url=base_url,
        headers={**proxy_headers_for(base_url), "X-API-Key": api_key},
        timeout=60,
    ) as client:
        info = request_json(client, "GET", "/api/v1/get_server_capabilities")
        if server_app == SERVER_NAME and info.get("spindle_version") != SPINDLE_VERSION:
            raise DojoConfigError(
                f"Managed app {SERVER_NAME!r} is not serving Spindle {SPINDLE_VERSION}. "
                "Check that deployment, or provide an explicit server URL and key."
            )
        if info.get("spindle_version"):
            selected = ensure_backend(client, requirements, provision=provision)
            return {
                "spindle_base_url": base_url,
                "spindle_version": info["spindle_version"],
                "spindle_commit": info.get("spindle_commit"),
                "spindle_deployment": selected["name"] if selected else None,
                "spindle_context_length": selected["max_context_length"]
                if selected
                else None,
            }
        if requirements.overrides:
            raise DojoConfigError(
                "GPU overrides require a Spindle server that supports provisioning."
            )
        if requirements.parameterization == "full":
            raise DojoConfigError("Full-parameter training requires a Spindle server.")
        supported = [
            row
            for row in info.get("supported_models", [])
            if row.get("model_name") == requirements.model_name
        ]
        if not supported:
            raise DojoConfigError(
                f"The Tinker server does not advertise model {requirements.model_name!r}."
            )
        context = supported[0].get("max_context_length")
        if context is not None and (
            context < (requirements.context_length or 0)
            or context <= requirements.max_tokens
        ):
            raise DojoConfigError(
                f"The server's {context}-token context does not fit this run."
            )
        return {"spindle_base_url": base_url, "tinker_provider": "external"}


@contextmanager
def routed_clients(
    base_url: str,
    model_name: str,
    deployment: str | None,
    *,
    full: bool = False,
    rollout: dict[str, int] | None = None,
):
    """Route SDK model creation without changing Cookbook's tokenizer model."""
    import tinker

    if full:
        # modal-spindle is in the driver image, not the spindle extra.
        from spindle.client import (
            create_full_training_client,
            create_full_training_client_async,
        )
        from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
        from tinker.lib.public_interfaces.backcompat_training_client_future import (
            BackcompatTrainingClientFuture,
        )

    original = tinker.ServiceClient

    class ServiceClient(original):
        def __init__(self, *args, default_headers_overrides=None, **kwargs):
            target = kwargs.get("base_url") or base_url
            kwargs.setdefault("base_url", base_url)
            self._dojo_route = (
                deployment if validate_url(str(target)) == base_url else None
            )
            super().__init__(
                *args,
                default_headers_overrides={
                    **proxy_headers_for(str(target)),
                    **(default_headers_overrides or {}),
                },
                **kwargs,
            )

        def _route(self, model):
            return (
                self._dojo_route if self._dojo_route and model == model_name else model
            )

        def _full(self, model):
            return full and self._dojo_route is not None and model == model_name

        def create_lora_training_client(self, base_model, *args, **kwargs):
            if self._full(base_model):
                # Like the SDK, return a future of the client without blocking the caller.
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(
                    create_full_training_client,
                    self,
                    self._route(base_model),
                    user_metadata=kwargs.get("user_metadata"),
                    rollout=rollout,
                )
                executor.shutdown(wait=False)
                return BackcompatTrainingClientFuture(AwaitableConcurrentFuture(future))
            return super().create_lora_training_client(
                self._route(base_model), *args, **kwargs
            )

        async def create_lora_training_client_async(self, base_model, *args, **kwargs):
            if self._full(base_model):
                return await create_full_training_client_async(
                    self,
                    self._route(base_model),
                    user_metadata=kwargs.get("user_metadata"),
                    rollout=rollout,
                )
            return await super().create_lora_training_client_async(
                self._route(base_model), *args, **kwargs
            )

        def create_sampling_client(
            self, model_path=None, base_model=None, *args, **kwargs
        ):
            return super().create_sampling_client(
                model_path, self._route(base_model), *args, **kwargs
            )

        async def create_sampling_client_async(
            self, model_path=None, base_model=None, *args, **kwargs
        ):
            return await super().create_sampling_client_async(
                model_path, self._route(base_model), *args, **kwargs
            )

    tinker.ServiceClient = ServiceClient
    try:
        yield ServiceClient
    finally:
        tinker.ServiceClient = original


async def run_program(
    program, *, run, base_url, log_dir, requirements: Requirements, server_app=None
):
    from modal_dojo.tinker import TinkerContext

    from .reporting import run_lifecycle

    async with run_lifecycle(run):
        base_url = base_url or os.environ.get("TINKER_BASE_URL")
        api_key = os.environ.get("TINKER_API_KEY")
        if not base_url or not api_key:
            raise DojoConfigError(
                "The connection Secret must supply TINKER_BASE_URL and TINKER_API_KEY."
            )
        base_url = validate_url(base_url)
        os.environ["TINKER_BASE_URL"] = base_url
        server = await asyncio.to_thread(
            check_server,
            base_url,
            api_key,
            requirements,
            server_app=server_app,
            provision=True,
        )
        run.metadata.update(server)
        await run.save(is_async=True)
        with routed_clients(
            base_url,
            program.model_name,
            server.get("spindle_deployment"),
            full=requirements.parameterization == "full",
            rollout=requirements.rollout,
        ) as client_type:
            with client_type(api_key=api_key) as client:
                await program.run(client, TinkerContext(run, log_dir))
    return run
