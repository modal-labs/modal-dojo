from __future__ import annotations

import logging
import tempfile
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# miles flags that wire harbor in as the rollout and reward, a recipe should not override them
OWNED_KEYS = (
    "custom_generate_function_path",
    "custom_agent_function_path",
    "custom_rm_path",
)

AGENT_CONFIG = {
    "custom_generate_function_path": "miles.rollout.generate_hub.agentic_tool_call.generate",
    "custom_agent_function_path": f"{__name__}.run",
    # agent function mode could be either inline or subproc
    # subproc will create a process for each rollout which will hog up host RAM
    # inline is not ideal either because sync work on one process will block all other processes
    # for now, inline is the better option, though we should move towards a hybrid future
    "custom_agent_function_mode": "inline",
    "custom_rm_path": f"{__name__}.reward",
    # TODO: revisit session server v2 when thinking about compaction (ss v2)
    "use_session_server": True,
    # miles has a 120s timeout to collect finished sessions from session server
    # with one worker, sessions that finish together queue behind it and hit the timeout
    # so, we use multiple workers to distribute the session collection work
    "session_server_workers": 8,
    "session_server_ip": "0.0.0.0",
    "session_message_matcher": "loose_tool_call",
}

# context manager that keeps each tunnel alive until the rollout process exits
_tunnels: dict[int, tuple[Any, str]] = {}


def _public_url(base_url: str) -> str:
    import modal

    url = urlsplit(base_url)
    if url.port not in _tunnels:
        tunnel = modal.forward(url.port)
        _tunnels[url.port] = tunnel, tunnel.__enter__().url
    return _tunnels[url.port][1] + url.path


def _get_base_url(agent: str, base_url: str) -> str:
    from harbor.agents.factory import AgentFactory
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.models.trial.config import AgentConfig

    # installed agents run harness in sandbox, so connection to session server (tunnel) is needed
    # exposing the session server is not a good idea by default, so we only do it when it's an installed agent type
    agent_class = AgentFactory.get_agent_class_from_config(AgentConfig(name=agent))
    if issubclass(agent_class, BaseInstalledAgent):
        return _public_url(base_url)

    return base_url


async def run(base_url: str, metadata: dict[str, Any], **kwargs: Any) -> dict:
    # miles kills the process on any never-awaited coroutine warning. litellm (used by
    # terminus-2) leaves one behind when harbor's agent timeout cancels a model call
    # mid-flight, so exempt that one. added here, after miles installs its filter, so it
    # takes precedence; every other never-awaited coroutine stays fatal.
    # TODO: this should be taken care of upstream, remove once upstreamed
    warnings.filterwarnings(
        "ignore",
        message=r"coroutine 'OpenAIChatCompletion\.acompletion' was never awaited",
        category=RuntimeWarning,
    )
    from harbor.models.trial.config import (
        AgentConfig,
        EnvironmentConfig,
        TaskConfig,
        TrialConfig,
    )
    from harbor.trial.trial import Trial

    with tempfile.TemporaryDirectory() as trials_dir:
        trial = await Trial.create(
            TrialConfig(
                task=TaskConfig(path=Path(metadata["harbor_task_path"])),
                agent=AgentConfig(
                    name=metadata["harbor_agent"],
                    model_name="openai/policy",
                    base_url=_get_base_url(metadata["harbor_agent"], base_url) + "/v1",
                    model_api_format="openai_chat_completions",
                    env={"OPENAI_API_KEY": "unused"},
                    kwargs=metadata.get("harbor_agent_kwargs", {}),
                ),
                environment=EnvironmentConfig(type="modal"),
                trials_dir=Path(trials_dir),
            )
        )
        # TODO: figure out best way to provide a time bound for this
        result = await trial.run()

    rewards = result.verifier_result.rewards if result.verifier_result else {}
    reward = rewards.get("reward", None)
    exc = result.exception_info
    error = f"{exc.exception_type}: {exc.exception_message}" if exc else None
    if error:
        logger.warning("Harbor trial %s: %s", result.trial_name, error)
    return {"reward": reward, "error": error}


async def reward(args: Any, samples: Any, **kwargs: Any) -> float | None | list:
    if isinstance(samples, list):
        return [sample.metadata.get("reward") for sample in samples]
    return samples.metadata.get("reward")
