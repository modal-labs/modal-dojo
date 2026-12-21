"""Cooperative training control, shared by the API and framework drivers.

Clients replace one request atomically; only the driver writes acknowledgments.
The last request observed before the driver starts stopping wins. Submission is
not acknowledgment: a request racing shutdown can remain unapplied. Request IDs
make that distinction explicit without locks that a preempted process can strand.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import logging
import os
import time
from typing import Any, Literal
from uuid import uuid4

import modal
from pydantic import BaseModel, ConfigDict, Field, computed_field

from modal_dojo.utils.metadata import MetadataStore, vol_get, vol_put
from modal_dojo.common.budget import BUDGET_ENV

logger = logging.getLogger(__name__)
CONTROL_DICT = "modal-dojo-run-control"
CONTROL_VERSION = 2
# The launcher requires the driver's final acknowledgment, so a transient
# outage at the start or end of training must not fail the run outright.
_PUBLISH_ATTEMPTS = 5


class StopRequest(BaseModel):
    """Request to finish an absolute, one-based rollout step and checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str = Field(default_factory=lambda: uuid4().hex)
    stop_step: int = Field(gt=0, strict=True)
    requested_at: float = Field(default_factory=time.time)


class ControlState(BaseModel):
    """Driver acknowledgment; never written by a requesting client."""

    version: int = CONTROL_VERSION
    attempt_id: str
    phase: Literal[
        "running", "stopping", "checkpointed", "stopped", "completed", "failed"
    ]
    original_steps: int
    # Actor-critic runs train only the critic for their first steps; stopping
    # there would leave no actor checkpoint, so targets start after them.
    min_steps: int = 1
    max_steps: int | None = None
    completed_steps: int = 0
    can_checkpoint: bool = True
    request: StopRequest | None = None
    # What ended training early: the client's target or the launch-time Budget.
    stop_reason: Literal["request", "budget"] | None = None
    checkpoint_path: str | None = None
    updated_at: float = Field(default_factory=time.time)


class RunControlStatus(BaseModel):
    """Requested state and observed state, including requests racing shutdown."""

    requested: StopRequest | None = None
    observed: ControlState | None = None

    @computed_field
    @property
    def request_status(self) -> str:
        if self.requested is None:
            return "none"
        state = self.observed
        if state and state.request == self.requested:
            if state.phase == "running":
                return "acknowledged"
            if (
                state.stop_reason == "budget"
                and state.completed_steps < self.requested.stop_step
            ):
                # The Budget ended training before this target was reached.
                return "not_applied"
            return state.phase
        if state and state.phase != "running":
            return "not_applied"
        return "pending"


class ControlStore:
    """Live request/acknowledgment registers, with durable driver snapshots."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.live = modal.Dict.from_name(CONTROL_DICT, create_if_missing=True)

    def request(self) -> StopRequest | None:
        value = self.live.get((self.run_id, "request"), None)
        return StopRequest.model_validate(value) if value is not None else None

    def state(self) -> ControlState | None:
        value = self.live.get((self.run_id, "state"), None)
        if value is None:
            try:
                value = vol_get(MetadataStore.RUN_CONTROL, self.run_id)
            except KeyError:
                return None
        return ControlState.model_validate(value)

    def publish(self, state: ControlState, *, durable: bool = False) -> None:
        state.updated_at = time.time()
        value = state.model_dump(mode="json")
        if durable:
            vol_put(MetadataStore.RUN_CONTROL, self.run_id, value)
        self.live.put((self.run_id, "state"), value)

    def submit(self, request: StopRequest) -> None:
        self.live.put((self.run_id, "request"), request.model_dump(mode="json"))


def control_status(run_id: str) -> RunControlStatus:
    store = ControlStore(run_id)
    state = store.state()
    return RunControlStatus(
        requested=store.request() or (state.request if state else None), observed=state
    )


def request_stop(run_id: str, step: int) -> StopRequest:
    request = StopRequest(stop_step=step)
    store = ControlStore(run_id)
    state = store.state()
    if state is None:
        raise ValueError(
            "This run has not registered dynamic stopping. Wait for the training "
            "driver to start. Runs launched with older Dojo versions, or whose "
            "framework entrypoint the stop patch does not support (see the image "
            "build log), cannot change their step count."
        )
    if state.version not in {1, CONTROL_VERSION}:
        raise ValueError("This run uses an incompatible run-control version.")
    if state.phase != "running":
        raise ValueError(
            f"Cannot change the stop target: the trainer is {state.phase}."
        )
    if not state.can_checkpoint:
        raise ValueError(
            "This run cannot stop gracefully because checkpoint saving is disabled."
        )
    if state.version == 1 and step > state.original_steps:
        raise ValueError(
            "This run does not support lengthening beyond its original horizon; "
            "launch with the updated Dojo version to enable it."
        )
    if step < state.min_steps:
        raise ValueError(
            f"Stop step must be at least {state.min_steps}: the actor trains only "
            f"after {state.min_steps - 1} critic-only steps, and an earlier stop "
            "would leave no actor checkpoint."
        )
    if state.max_steps is not None and step > state.max_steps:
        raise ValueError(
            f"Stop step exceeds the launch-time Budget limit ({state.max_steps})."
        )
    store.submit(request)
    return request


class TrainingController:
    """Driver-only boundary checks. Never called by individual GPU ranks.

    ``check`` latches a stop before the existing checkpoint block; the patch
    forces a synchronous save, then calls ``checkpoint_saved``. A requested
    stop then leaves the loop at once (``exit_after_save``). A spent Budget,
    reported by the budget patch, finishes its rollout as before (weight sync
    and final eval) but through this controller, so it starts no speculative
    generation and drains any in flight. ``finish`` is called after native
    rollout cleanup succeeds or, for a Miles ``Disposer``, just before it runs;
    a cleanup failure still fails the trainer, so the launcher records no
    success. The recipe/LR horizon is never changed.
    A resumed run already at its target uses its loaded checkpoint and
    executes no additional training update.
    """

    def __init__(self, args: Any):
        self.args = args
        self.stopping = False
        self.finished = False
        self._dirty = False
        run_id = os.environ.get("MODAL_DOJO_TRAINING_RUN_ID", "")
        self.store = ControlStore(run_id) if run_id else None
        self.state = ControlState(
            attempt_id=os.environ.get("MODAL_DOJO_CONTROL_ATTEMPT", "") or uuid4().hex,
            phase="running",
            original_steps=args.num_rollout,
            min_steps=(
                args.num_critic_only_steps + 1
                if getattr(args, "use_critic", False)
                else 1
            ),
            max_steps=args.num_rollout if os.environ.get(BUDGET_ENV) else None,
            completed_steps=args.start_rollout_id,
            can_checkpoint=bool(args.save),
        )
        if self.store is not None:
            previous = self.store.state()
            if previous:
                self.state.request = previous.request
        self.check(args.start_rollout_id)
        if self.stopping:
            if not getattr(args, "load", None):
                raise RuntimeError(
                    "Stop target already reached but no resume checkpoint is loaded."
                )
            self.checkpoint_saved(path=args.load)
        self._publish_required()

    @classmethod
    async def create_async(cls, args: Any) -> TrainingController:
        return await asyncio.to_thread(cls, args)

    @property
    def target_steps(self) -> int:
        request = self.state.request
        return request.stop_step if request else self.state.original_steps

    @property
    def exit_after_save(self) -> bool:
        """Whether to skip the rest of the final rollout after its save."""
        return self.stopping and self.state.stop_reason == "request"

    def iterations(self, start: int) -> Iterator[int]:
        # The driver polls at the save boundary. Re-read the acknowledged target
        # after every yield; neither worker args nor scheduler settings change.
        step = start
        while not self.finished and step < self.target_steps:
            yield step
            step += 1

    def _publish_required(self) -> None:
        """Publish a state the launcher depends on, retrying transient errors."""
        if self.store is None:
            return
        for attempt in range(_PUBLISH_ATTEMPTS):
            try:
                self.store.publish(self.state, durable=True)
            except (modal.exception.Error, OSError):
                if attempt == _PUBLISH_ATTEMPTS - 1:
                    raise
                logger.warning(
                    "Unable to publish run control; retrying.", exc_info=True
                )
                time.sleep(2**attempt)
            else:
                self._dirty = False
                return

    def _publish_progress(self) -> None:
        """Retry failed acknowledgments without interrupting a checkpoint save."""
        if self.store is None:
            return
        try:
            self.store.publish(self.state, durable=True)
        except (modal.exception.Error, OSError):
            self._dirty = True
            logger.warning(
                "Unable to publish run control; retaining the local stop decision.",
                exc_info=True,
            )
        else:
            self._dirty = False

    def check(self, completed_steps: int, *, budget_final: bool = False) -> None:
        if self.finished:
            return
        self.state.completed_steps = completed_steps
        previous_request = self.state.request
        previous_reason = self.state.stop_reason
        try:
            request = self.store.request() if self.store else None
        except modal.exception.Error:
            # Keep the last acknowledged target during transient outages.
            logger.warning(
                "Unable to read run control; retaining the acknowledged stop target.",
                exc_info=True,
            )
            request = None
        if request is not None:
            if (
                not self.state.can_checkpoint
                or request.stop_step < self.state.min_steps
                or (
                    self.state.max_steps is not None
                    and request.stop_step > self.state.max_steps
                )
            ):
                raise ValueError("Invalid stop request for this training driver.")
            self.state.request = request
        target = self.state.request
        reached = completed_steps >= self.target_steps
        self.finished = reached or budget_final
        # Reaching the original horizon exactly is the native end of training,
        # even when a request named it (e.g. undoing an extension): no forced
        # save or early exit, so the final weight sync and eval still run.
        native_end = completed_steps == self.state.original_steps
        if reached and target is not None and not native_end:
            self.state.stop_reason = "request"
        elif budget_final:
            self.state.stop_reason = "budget"
        self.stopping = self.state.stop_reason is not None
        if self.finished:
            self.state.phase = "stopping"
        if (
            target != previous_request
            or self.state.stop_reason != previous_reason
            or self.finished
            or self._dirty
        ):
            self._publish_progress()

    async def check_async(
        self, completed_steps: int, *, budget_final: bool = False
    ) -> None:
        await asyncio.to_thread(self.check, completed_steps, budget_final=budget_final)

    @property
    def _before_actor_trains(self) -> bool:
        """Whether training ended inside the critic-only steps."""
        return self.state.completed_steps < self.state.min_steps

    def checkpoint_saved(self, *, path: str | None = None) -> None:
        if not self.stopping:
            raise RuntimeError("Checkpoint acknowledgment without a stop decision.")
        self.state.phase = "checkpointed"
        # Only a Budget can end training this early (requests are bounded by
        # min_steps); the save then holds the critic, not a trained actor.
        if not self._before_actor_trains:
            self.state.checkpoint_path = path or self.args.save
        self._publish_progress()

    async def checkpoint_saved_async(self) -> None:
        await asyncio.to_thread(self.checkpoint_saved)

    def finish(self) -> None:
        if self.stopping and self.state.phase not in {"checkpointed", "stopped"}:
            raise RuntimeError("Training stopped without completing its checkpoint.")
        if self.state.stop_reason == "budget" and self._before_actor_trains:
            self.state.phase = "failed"
            self._publish_required()
            raise RuntimeError(
                f"The Budget ran out after step {self.state.completed_steps}, "
                f"during the first {self.state.min_steps - 1} critic-only steps; "
                "the actor was never trained, so there is no actor checkpoint."
            )
        # A Budget is a planned limit: those runs complete, as they did before.
        self.state.phase = (
            "stopped" if self.state.stop_reason == "request" else "completed"
        )
        self._publish_required()

    async def finish_async(self) -> None:
        await asyncio.to_thread(self.finish)
