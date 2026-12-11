"""Deployment-time extension for conversations kept outside Dojo metadata."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any, Protocol

from modal_dojo.common.run import TrainingRun
from modal_dojo.common.training_rollout import TrainingRolloutSummary

ROLLOUT_SOURCE_ENV = "MODAL_DOJO_ROLLOUT_SOURCE"
ROLLOUT_SOURCE_PATH = "/opt/dojo/rollout_source.py"


class DashboardRolloutSource(Protocol):
    """A trusted, operator-installed source; never loaded from run metadata.

    Keep list requests lightweight: enrich existing metrics-only summaries
    without reading full conversations. Return None for unavailable details,
    and raise on transient/incomplete reads so the dashboard can retry.
    Stored Dojo samples take precedence over this source.
    """

    async def enrich_summaries(
        self,
        run: TrainingRun,
        summaries: list[TrainingRolloutSummary],
        metrics: dict[int, dict[str, Any]],
    ) -> list[TrainingRolloutSummary]: ...

    async def get_rollout(
        self, run: TrainingRun, rollout_id: int
    ) -> dict[str, Any] | None:
        """Return a TrainingRolloutResult-shaped dictionary, or None."""
        ...


def load_rollout_source(path: str | Path | None) -> DashboardRolloutSource | None:
    if not path:
        return None
    path = Path(path).expanduser().resolve()
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"rollout source must be an existing Python file: {path}")
    spec = importlib.util.spec_from_file_location("_dojo_rollout_source", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    factory = getattr(module, "create_rollout_source", None)
    if not callable(factory):
        raise ValueError("rollout source must export create_rollout_source()")
    source = factory()
    for name in ("enrich_summaries", "get_rollout"):
        if not inspect.iscoroutinefunction(getattr(source, name, None)):
            raise ValueError(f"rollout source must implement async {name}()")
    return source
