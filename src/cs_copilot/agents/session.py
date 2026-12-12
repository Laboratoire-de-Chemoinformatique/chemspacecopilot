"""Public lifecycle for an Agno specialist or team sharing a durable ChemSpace chat."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from threading import Lock
from typing import Any

from cs_copilot.storage import OUTPUT_CONTEXT_KEY, S3, validate_identifier
from cs_copilot.workflows import ArtifactIntegrityError, EventReplayError, RunContext, RunStatus

from .execution_binding import ExecutionMode, execution_mode_from_env, get_binding
from .session_runs import (
    AGNO_SESSION_SLUG,
    ChatRunRecoveryError,
    ensure_agno_session_run,
    finalize_agno_turn,
    restore_team_session_state,
)


class AgnoSession:
    """Open or restore a native Agno conversation while keeping scientific outputs in its run.

    Supply a fresh agent/team and its saved Agno state or explicit run ID to resume.
    Use a single handle per agent, and enter ``turn()`` around each model/tool turn.
    Closing releases the local handle; its durable chat can still be reopened.
    """

    def __init__(
        self,
        agent: Any,
        *,
        session_id: str,
        saved_state: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        mode: ExecutionMode | str | None = None,
    ) -> None:
        self.agent = agent
        self.session_id = validate_identifier(session_id, field="session_id")
        self._lock = Lock()
        self._closed = False
        self._storage_scope = None
        if getattr(agent, "_chemspace_session_handle", None) is not None:
            raise ValueError("Close the current AgnoSession before opening another on this agent")
        if getattr(agent, "session_id", None) not in {None, self.session_id}:
            raise ValueError("Use a fresh Agno agent for a different session")
        selected = execution_mode_from_env(
            mode if mode is not None else getattr(agent, "execution_mode", None)
        )
        self._mode = selected
        if run_id is not None:
            run_id = validate_identifier(run_id, field="run_id")
            if selected is ExecutionMode.OFF:
                raise ValueError("Resuming a durable run requires observe or enforce mode")
        binding = get_binding(agent)
        if binding is not None and binding.run_context is not None:
            current = binding.run_context.layout
            if current.session_id != self.session_id or (run_id and current.run_id != run_id):
                raise ValueError("Use a fresh Agno agent for a different session or run")
            if binding.mode is not selected:
                raise ValueError("Use a fresh Agno agent to change the execution mode")
        state = dict(saved_state) if saved_state is not None else None
        previous = (state if state is not None else getattr(agent, "session_state", {}) or {}).get(
            OUTPUT_CONTEXT_KEY
        )
        if isinstance(previous, Mapping) and previous.get("workflow_slug") == AGNO_SESSION_SLUG:
            if previous.get("session_id") != self.session_id or (
                run_id and previous.get("run_id") != run_id
            ):
                raise ValueError("Saved Agno state belongs to another session or run")
            if (
                binding
                and binding.run_context
                and previous.get("run_id") != binding.run_context.layout.run_id
            ):
                raise ValueError(
                    "Saved Agno state differs from the run already bound to this agent"
                )
        with S3.scoped_session_prefix(f"sessions/{self.session_id}"):
            if run_id is not None:
                try:
                    resumed = RunContext.resume(run_id, session_id=self.session_id)
                except (ArtifactIntegrityError, EventReplayError, OSError, ValueError) as exc:
                    raise ChatRunRecoveryError(self.session_id, run_id) from exc
                if resumed.run.workflow_slug != AGNO_SESSION_SLUG:
                    raise ValueError("The supplied run is not a native Agno conversation")
                if resumed.run.status in {
                    RunStatus.COMPLETED,
                    RunStatus.PARTIAL,
                    RunStatus.FAILED,
                    RunStatus.CANCELLED,
                }:
                    raise ValueError("A terminal Agno run cannot accept another turn")
                if state is None:
                    state = dict(getattr(agent, "session_state", {}) or {})
                resumed.bind_session_state(state)
            if state is not None:
                restore_team_session_state(agent, state)
            self.run = ensure_agno_session_run(agent, session_id=self.session_id, mode=selected)
        agent.session_id = self.session_id
        agent._chemspace_session_handle = self

    def __enter__(self) -> AgnoSession:
        if self._closed:
            raise RuntimeError("AgnoSession has been closed")
        if self._storage_scope is not None:
            raise RuntimeError("AgnoSession context has already been entered")
        self._storage_scope = S3.scoped_session_prefix(f"sessions/{self.session_id}")
        self._storage_scope.__enter__()
        return self

    def __exit__(self, *_exc: object) -> None:
        try:
            self.close()
        finally:
            self._storage_scope.__exit__(*_exc)
            self._storage_scope = None

    @contextmanager
    def turn(self) -> Iterator[Any]:
        """Yield the same agent and finalize delegated tasks on success, failure or interruption."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("An Agno turn is already active on this session")
        try:
            if self._closed:
                raise RuntimeError("AgnoSession has been closed")
            with S3.scoped_session_prefix(f"sessions/{self.session_id}"):
                self.run = ensure_agno_session_run(
                    self.agent, session_id=self.session_id, mode=self._mode
                )
                try:
                    yield self.agent
                except BaseException:
                    finalize_agno_turn(self.agent, failed=True)
                    raise
                else:
                    finalize_agno_turn(self.agent)
        finally:
            self._lock.release()

    def close(self) -> None:
        """Release a quiescent local session, preserving the durable run for another process."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Finish the active Agno turn before closing")
        try:
            if not self._closed:
                self._closed = True
                del self.agent._chemspace_session_handle
        finally:
            self._lock.release()
