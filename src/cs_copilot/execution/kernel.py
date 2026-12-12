"""Invocation phases shared by the MCP and in-process runtimes."""

from __future__ import annotations

import copy
import logging
import typing
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Mapping

from .artifacts import (
    _register_published_artifacts,
    _register_result_artifacts,
    _rollback_unregistered_publications,
)
from .context import ExecutionContext, _active_output_layout, resolve_runtime
from .envelopes import (
    _artifact_ids,
    _cached_envelope,
    _coerce_return_value,
    _enforce_output_limit,
    _error_envelope,
    _success_envelope,
)
from .errors import ToolErrorCode, ToolExecutionError, normalize_error
from .events import record_tool_call, record_tool_progress
from .idempotency import (
    _abort_idempotency,
    _cache_store,
    _finish_idempotency,
    _idempotency_fingerprint,
    _IdempotencyReservation,
    _request_digest,
    _reserve_idempotency,
    _validate_idempotency_key,
)
from .read_boundary import _enforce_read_boundary
from .receipts import AcceptedReceipt, ReceiptRequest, read_response, stage_response
from .scope import (
    _assert_invocation_epoch_current,
    _authorize_invocation,
    _capture_invocation_scope,
    _enforce_execution_budget,
    _InvocationScope,
    _remaining_handoff_seconds,
)
from .spec import ToolSpec, _is_control_plane_spec
from .tracing import _new_tool_trace, _refresh_tool_trace
from .write_boundary import _enforce_write_boundary

logger = logging.getLogger(__name__)


def _record_tool_start(
    *,
    spec: ToolSpec,
    ctx: ExecutionContext,
    trace: Mapping[str, str | None],
    max_attempts: int,
    invocation_scope: _InvocationScope,
    extra: Mapping[str, Any] | None = None,
    receipt_request: ReceiptRequest | None = None,
) -> None:
    """Reserve one observable task tool-call budget before execution."""

    if spec.delegates_execution:
        # Run-lifecycle and artifact guards watch the delegated calls' own
        # spans; this span only orchestrates them.
        extra = {**(extra or {}), "delegates_execution": True}

    def reserve_budget(_run: Any, events: typing.Sequence[Any]) -> None:
        _assert_invocation_epoch_current(spec, ctx, invocation_scope)
        if receipt_request is not None:
            receipt_request.check(_run, events)
        if invocation_scope.catalog_task:
            _enforce_execution_budget(ctx, invocation_scope, events=events)

    required = invocation_scope.catalog_task or receipt_request is not None
    event_path = record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=trace,
        stage="started",
        attempt=0,
        max_attempts=max_attempts,
        execution_scope=invocation_scope.as_dict(),
        precondition=reserve_budget if required else None,
        required=required,
        extra=extra,
        operation_receipt=receipt_request.fields() if receipt_request else None,
    )
    if required and event_path is None:
        raise ToolExecutionError(
            "could not durably reserve the task tool-call budget",
            code=ToolErrorCode.INTERNAL,
        )


def _record_tool_acceptance(
    *,
    spec: ToolSpec,
    ctx: ExecutionContext,
    trace: Mapping[str, str | None],
    attempts: int,
    max_attempts: int,
    invocation_scope: _InvocationScope,
    working_set_update: Mapping[str, Any] | None = None,
    receipt_request: ReceiptRequest | None = None,
    operation_receipt: Mapping[str, Any] | None = None,
) -> None:
    """Linearize result acceptance before staged artifacts become visible."""

    def accept_current_epoch(_run: Any, _events: typing.Sequence[Any]) -> None:
        _assert_invocation_epoch_current(spec, ctx, invocation_scope)
        if receipt_request is not None:
            receipt_request.check(_run, _events)

    required = (
        invocation_scope.catalog_task
        or working_set_update is not None
        or receipt_request is not None
    )
    event_path = record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=trace,
        stage="result_accepted",
        attempt=attempts,
        max_attempts=max_attempts,
        execution_scope=invocation_scope.as_dict(),
        precondition=(
            accept_current_epoch if invocation_scope.catalog_task or receipt_request else None
        ),
        required=required,
        working_set_update=working_set_update,
        operation_receipt=operation_receipt,
    )
    if required and event_path is None:
        raise ToolExecutionError(
            "could not durably accept the task tool result",
            code=ToolErrorCode.INTERNAL,
        )


@contextmanager
def _tool_write_scope(spec: ToolSpec, ctx: ExecutionContext, *, commit_policy: str = "on_exit"):
    """Pin artifact reads and stage bounded writes around domain tool code."""

    publications: dict[str, dict[str, Any]] = {}
    if _is_control_plane_spec(spec) or spec.delegates_execution:
        # Delegated tool calls set up their own read and write scopes.
        yield publications
        return
    from cs_copilot.storage import (
        LAYOUT_VERSION,
        OUTPUT_CONTEXT_KEY,
        S3,
        active_output_context,
    )

    layout = _active_output_layout(ctx)
    run_context = getattr(ctx, "run_context", None)
    run = getattr(run_context, "run", None)
    if layout is None or run is None:
        yield publications
        return
    protected_paths = tuple(
        layout.artifact_rel_path(record.relative_path) for record in run.artifacts.values()
    )
    verified_reads = {
        layout.artifact_rel_path(record.relative_path): (
            record.sha256,
            record.size_bytes,
        )
        for record in run.artifacts.values()
    }
    output_context = {
        "layout_version": LAYOUT_VERSION,
        "session_id": layout.session_id,
        "run_id": layout.run_id,
        "workflow_slug": layout.workflow_slug,
    }
    if isinstance(ctx.session_state, dict):
        # Worker subprocesses only receive the serialized session state, so the
        # run identity has to travel there too.
        ctx.session_state[OUTPUT_CONTEXT_KEY] = dict(output_context)
    with ExitStack() as stack:
        # Tool code resolves artifact paths through the run context. Pin the
        # layout the boundary was derived from so the two cannot disagree.
        stack.enter_context(active_output_context(output_context))
        stack.enter_context(S3.confine_artifact_reads(verified_reads))
        if spec.write_scope == "session" and not spec.read_only and not spec.manages_run_artifacts:
            # A run-native writer registers its immutable bytes within the call.
            # Staging them until return would hide them from RunContext's verifier.
            stack.enter_context(
                S3.confine_writes(
                    layout.run_root,
                    protected_paths=protected_paths,
                    publication_receipt=publications,
                    commit_policy=commit_policy,
                )
            )
        yield publications


def _retry_delay(spec: ToolSpec, attempt: int) -> float:
    multiplier = 2 ** min(max(0, int(attempt) - 1), 10)
    return min(float(spec.retry_backoff_s) * multiplier, 30.0)


# ---------------------------------------------------------------------------
# Invocation phases
#
# One tool call moves through these phases in order. Each phase reproduces one
# span of the original MCP adapter pipeline exactly; the orchestrators in
# ``cs_copilot.execution.runner`` only add the runtime-specific pieces
# (awaiting vs. blocking, locks, sleeping between retries).
# ---------------------------------------------------------------------------


@dataclass
class ToolInvocation:
    """Mutable state of one tool invocation.

    ``run_context`` is deliberately never cached here: control-plane tools may
    replace ``ctx.run_context`` while a call is in flight, and later events must
    follow the live run.
    """

    spec: ToolSpec
    ctx: ExecutionContext
    started: float
    trace: dict[str, str | None]
    max_attempts: int
    public_args: dict[str, Any]
    manifest_args: dict[str, Any]
    scope: _InvocationScope
    supplied_idempotency_key: Any = None
    idempotency_key: str | None = None
    request_digest: str | None = None
    receipt_request: ReceiptRequest | None = None
    reservation: _IdempotencyReservation | None = None
    session_view: dict[str, Any] | None = None
    attempts: int = 0
    # Runtime policies (MCP defaults): register only result paths, re-hash all
    # artifacts when the run lock is taken, derive attribution from state.
    publication_policy: str = "result_paths"
    verify_artifacts_on_lock: bool = True
    scope_override: _InvocationScope | None = None
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Admission:
    """Outcome of preparing an invocation: run it, replay a cache, or wait."""

    cached_envelope: dict[str, Any] | None = None
    wait_for: _IdempotencyReservation | None = None


@dataclass(frozen=True)
class AttemptContext:
    """What an executor needs to know about the current attempt."""

    attempt: int
    handoff_remaining_s: float | None
    scope: _InvocationScope


@dataclass(frozen=True)
class ExecutedCall:
    """Raw return value of one execution, plus a deferred worker commit if any."""

    value: Any
    deferred: Any = None


@dataclass(frozen=True)
class AcceptedResult:
    raw: Any
    coerced: Any
    output_bytes: int


@dataclass(frozen=True)
class CommittedResult:
    raw: Any
    coerced: Any
    output_bytes: int
    artifact_ids: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class InvocationOutcome:
    """Final result: the v2 envelope and, on success, the raw tool value."""

    envelope: dict[str, Any]
    value: Any = None
    error: BaseException | None = None

    @property
    def ok(self) -> bool:
        return self.envelope.get("status") == "success"


Injector = Callable[[dict[str, Any], "dict[str, Any] | None"], None]


PUBLICATION_POLICIES = frozenset({"result_paths", "all_published"})


def begin_invocation(
    spec: ToolSpec,
    ctx: ExecutionContext,
    arguments: Mapping[str, Any],
    *,
    publication_policy: str = "result_paths",
    verify_artifacts_on_lock: bool = True,
    scope: _InvocationScope | None = None,
    extra: Mapping[str, Any] | None = None,
) -> ToolInvocation:
    """Start timing and capture attribution before anything can await or fail.

    ``publication_policy="all_published"`` registers every file the call wrote
    (for runtimes whose tools record outputs outside their return value) and
    never deletes unregistered bytes; ``scope`` supplies explicit attribution
    for runtimes that do not mirror task scope into session state.
    """

    if publication_policy not in PUBLICATION_POLICIES:
        raise ValueError(f"unknown publication policy: {publication_policy!r}")
    started = perf_counter()
    trace = _new_tool_trace(ctx)
    public_args: dict[str, Any] = dict(arguments)
    supplied_idempotency_key = public_args.pop("idempotency_key", None)
    return ToolInvocation(
        spec=spec,
        ctx=ctx,
        started=started,
        trace=trace,
        max_attempts=spec.max_retries + 1,
        public_args=public_args,
        manifest_args=dict(public_args),
        scope=scope if scope is not None else _capture_invocation_scope(spec, ctx),
        supplied_idempotency_key=supplied_idempotency_key,
        publication_policy=publication_policy,
        verify_artifacts_on_lock=verify_artifacts_on_lock,
        scope_override=scope,
        extra=extra,
    )


def _bind_io_arguments(inv: ToolInvocation) -> None:
    boundary = _enforce_read_boundary(inv.spec, inv.public_args, inv.ctx)
    inv.session_view = boundary.session_state
    inv.public_args = _enforce_write_boundary(inv.spec, boundary.arguments, inv.ctx)
    inv.manifest_args = copy.deepcopy(inv.public_args)


def prepare_invocation(inv: ToolInvocation) -> Admission:
    """Authorize, record the start, apply boundaries, and reserve idempotency.

    Synchronous by design: no await may happen between scope capture and the
    idempotency reservation.
    """

    spec, ctx = inv.spec, inv.ctx
    authorized = _authorize_invocation(spec, ctx)
    inv.scope = (
        authorized if inv.scope_override is None or authorized.catalog_task else inv.scope_override
    )
    if inv.scope.catalog_task:
        ctx.run_context.verify_task_inputs(inv.scope.task_id)
    if spec.manages_run_artifacts and inv.supplied_idempotency_key is not None:
        if getattr(ctx, "run_context", None) is None:
            raise ToolExecutionError("Run-native operation receipts require a workflow run")
        _bind_io_arguments(inv)
        inv.idempotency_key = _validate_idempotency_key(inv.supplied_idempotency_key, spec)
        inv.request_digest = _request_digest(inv.public_args, spec.forces)
        inv.manifest_args["idempotency_key"] = _idempotency_fingerprint(inv.idempotency_key)
        inv.receipt_request = ReceiptRequest.scoped(inv)
    # A durable reservation and the start of execution are the same event.
    # A replay checks authorization, but consumes no second tool-call budget.
    _record_tool_start(
        spec=spec,
        ctx=ctx,
        trace=inv.trace,
        max_attempts=inv.max_attempts,
        invocation_scope=inv.scope,
        extra=inv.extra,
        receipt_request=inv.receipt_request,
    )
    if inv.receipt_request is not None:
        return Admission()
    _bind_io_arguments(inv)
    inv.idempotency_key = _validate_idempotency_key(inv.supplied_idempotency_key, spec)
    if inv.idempotency_key is None:
        return Admission()
    inv.manifest_args["idempotency_key"] = _idempotency_fingerprint(inv.idempotency_key)
    inv.request_digest = _request_digest(inv.public_args, spec.forces)
    inv.reservation = _reserve_idempotency(
        ctx,
        spec=spec,
        trace=inv.trace,
        invocation_scope=inv.scope,
        idempotency_key=inv.idempotency_key,
        request_digest=inv.request_digest,
    )
    if inv.reservation.cached is not None:
        return Admission(cached_envelope=inv.reservation.cached)
    if not inv.reservation.owner:
        return Admission(wait_for=inv.reservation)
    return Admission()


def complete_receipt_replay(inv: ToolInvocation, found: AcceptedReceipt) -> InvocationOutcome:
    """Load replicas only after current scope and registered dependencies pass verification."""
    try:
        from cs_copilot.workflows.working_set import session_projection

        _assert_invocation_epoch_current(inv.spec, inv.ctx, inv.scope)
        shared = read_response(inv, found.receipt)
        if inv.spec.verify_replayed_result is not None:
            inv.spec.verify_replayed_result(inv.public_args, shared["data"])
        # A different client can have moved the active selection since the
        # original reply. Rebuild the local view from the current ledger.
        inv.ctx.session_state["working_set"] = session_projection(
            inv.ctx.run_context.refresh().working_set
        )
        return InvocationOutcome(envelope=complete_from_shared(inv, shared), value=shared["data"])
    except Exception as exc:
        return InvocationOutcome(envelope=record_failure(inv, exc), error=exc)


def complete_from_shared(inv: ToolInvocation, shared: Mapping[str, Any]) -> dict[str, Any]:
    """Return a cached or coalesced owner envelope and record the cache hit."""

    spec, ctx = inv.spec, inv.ctx
    duration_ms = (perf_counter() - inv.started) * 1000
    envelope = _cached_envelope(shared, duration_ms=duration_ms, trace=inv.trace)
    record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=inv.trace,
        stage="cache_hit",
        attempt=0,
        max_attempts=inv.max_attempts,
        cached=True,
        execution_scope=inv.scope.as_dict(),
        required=inv.scope.catalog_task,
    )
    record_tool_call(
        ctx=ctx,
        tool_name=spec.mcp_name,
        public_args=inv.manifest_args,
        forced_args=spec.forces,
        status=str(envelope.get("status") or "error"),
        duration_ms=duration_ms,
        error=(
            str((envelope.get("error") or {}).get("message") or "")
            if envelope.get("status") == "error"
            else None
        ),
        result=envelope,
        execution_scope=inv.scope.as_dict(),
    )
    return envelope


def build_call_arguments(inv: ToolInvocation, *, inject: Injector | None = None) -> dict[str, Any]:
    """Public arguments, then runtime-injected context, then forced values."""

    call_kwargs: dict[str, Any] = dict(inv.public_args)
    if inject is not None:
        inject(call_kwargs, inv.session_view)
    call_kwargs.update(inv.spec.forces)
    return call_kwargs


def revalidate_after_lock(inv: ToolInvocation) -> None:
    """Re-read the run once serialized; scope may have changed while waiting."""

    run_context = getattr(inv.ctx, "run_context", None)
    if run_context is not None and hasattr(run_context, "refresh"):
        run_context.refresh(verify_artifacts=inv.verify_artifacts_on_lock)
    # Scope may have changed while this invocation waited for another
    # artifact-producing call to commit.
    _assert_invocation_epoch_current(inv.spec, inv.ctx, inv.scope)
    if inv.scope.catalog_task:
        inv.ctx.run_context.verify_task_inputs(inv.scope.task_id)
    if inv.receipt_request is not None:
        inv.receipt_request.check(run_context.run, run_context.events)


def begin_attempt(inv: ToolInvocation) -> None:
    """Count one execution attempt (before the attempt's failure handling)."""

    inv.attempts += 1


def attempt_context(inv: ToolInvocation) -> AttemptContext:
    """Describe the current attempt; raises once the handoff deadline has passed."""

    return AttemptContext(
        attempt=inv.attempts,
        handoff_remaining_s=_remaining_handoff_seconds(inv.scope),
        scope=inv.scope,
    )


def accept_result(inv: ToolInvocation, executed: ExecutedCall) -> AcceptedResult:
    """Validate the epoch, coerce and bound the output, and accept a worker commit."""

    worker_job = executed.deferred
    try:
        _assert_invocation_epoch_current(inv.spec, inv.ctx, inv.scope)
        _remaining_handoff_seconds(inv.scope)
        inv.trace = _refresh_tool_trace(inv.ctx, inv.trace)
        coerced = _coerce_return_value(executed.value)
        output_bytes = _enforce_output_limit(inv.spec, coerced)
        if worker_job is not None:
            worker_job.accept()
    except BaseException:
        if worker_job is not None:
            worker_job.abort()
        raise
    return AcceptedResult(raw=executed.value, coerced=coerced, output_bytes=output_bytes)


def commit_result(
    inv: ToolInvocation,
    accepted: AcceptedResult,
    *,
    local_publications: Mapping[str, dict[str, Any]],
    deferred: Any = None,
) -> CommittedResult:
    """Register result artifacts, release unregistered bytes, and linearize acceptance."""

    spec, ctx = inv.spec, inv.ctx
    publication_leases = {
        **local_publications,
        **(dict(deferred.publications) if deferred is not None else {}),
    }
    register_all = inv.publication_policy == "all_published"
    if spec.manages_run_artifacts:
        # RunContext already validated provenance at registration. Read the
        # ledger to report precisely the artifacts published by this call.
        artifact_ids = [
            record.artifact_id
            for record in ctx.run_context.run.artifacts.values()
            if record.provenance.get("invocation_span_id") == inv.trace["span_id"]
        ]
        artifact_warnings = []
    elif spec.delegates_execution:
        # The delegated calls registered their own outputs.
        artifact_ids, artifact_warnings = _artifact_ids(accepted.coerced), []
    else:
        artifact_ids, artifact_warnings = _register_result_artifacts(
            spec,
            accepted.coerced,
            ctx,
            active_task_id=inv.scope.task_id,
            invocation_span_id=inv.trace.get("span_id"),
            publication_leases=publication_leases,
            strict_result_paths=not register_all,
        )
        if register_all:
            published_ids, published_warnings = _register_published_artifacts(
                spec,
                ctx,
                publication_leases,
                active_task_id=inv.scope.task_id,
                invocation_span_id=inv.trace.get("span_id"),
            )
            artifact_ids = list(dict.fromkeys([*artifact_ids, *published_ids]))
            artifact_warnings = list(dict.fromkeys([*artifact_warnings, *published_warnings]))
        else:
            _rollback_unregistered_publications(ctx, publication_leases)
    patch = None
    if spec.working_set_update is not None:
        patch = spec.working_set_update(spec.mcp_name, inv.public_args, accepted.coerced)
    if patch is not None:
        from cs_copilot.workflows.working_set import artifact_id_for_ref

        refs = {ref for ref in patch.get("current", {}).values() if ref is not None}
        for aliases in patch.get("aliases", {}).values():
            refs.update(aliases or ())
        for ref in refs:
            ctx.run_context.verify_artifact(artifact_id_for_ref(ref, ctx.run_context.layout.run_id))
    receipt = None
    if inv.receipt_request is not None:
        # After an interrupted write, the returned resources may already have
        # been registered by the original span. Keep their IDs in the receipt.
        roots = [
            ref.rsplit("/", 1)[1] for key, ref in accepted.coerced.items() if key.endswith("_ref")
        ]
        artifact_ids = list(dict.fromkeys([*artifact_ids, *roots]))
        receipt = stage_response(inv, accepted, artifact_ids, artifact_warnings)
    _record_tool_acceptance(
        spec=spec,
        ctx=ctx,
        trace=inv.trace,
        attempts=inv.attempts,
        max_attempts=inv.max_attempts,
        invocation_scope=inv.scope,
        working_set_update=patch,
        receipt_request=inv.receipt_request,
        operation_receipt=receipt,
    )
    if patch is not None:
        from cs_copilot.workflows.working_set import session_projection

        ctx.session_state["working_set"] = session_projection(ctx.run_context.run.working_set)
    return CommittedResult(
        raw=accepted.raw,
        coerced=accepted.coerced,
        output_bytes=accepted.output_bytes,
        artifact_ids=artifact_ids,
        warnings=artifact_warnings,
    )


def prepare_retry(
    inv: ToolInvocation,
    exc: BaseException,
    *,
    local_publications: Mapping[str, dict[str, Any]],
    deferred: Any = None,
) -> float | None:
    """Release a failed attempt; return the retry delay, or ``None`` to re-raise."""

    spec, ctx = inv.spec, inv.ctx
    worker_publications = dict(deferred.publications) if deferred is not None else {}
    _rollback_unregistered_publications(
        ctx,
        {
            **local_publications,
            **worker_publications,
        },
    )
    if deferred is not None and not deferred.settled:
        deferred.abort()
    normalized_attempt = normalize_error(
        exc,
        tool_name=spec.mcp_name,
        idempotent=spec.idempotent,
    )
    if inv.attempts >= inv.max_attempts or not normalized_attempt.retryable:
        return None
    delay_s = _retry_delay(spec, inv.attempts)
    record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=inv.trace,
        stage="retrying",
        attempt=inv.attempts,
        max_attempts=inv.max_attempts,
        message=(f"{normalized_attempt.message}; retrying in {delay_s:g}s"),
        execution_scope=inv.scope.as_dict(),
    )
    return delay_s


def record_cancellation(inv: ToolInvocation, *, message: str) -> None:
    """Close the span of an interrupted call and release idempotent waiters."""

    if inv.reservation is not None and inv.reservation.owner:
        _abort_idempotency(inv.ctx, inv.reservation)
    record_tool_progress(
        ctx=inv.ctx,
        tool_name=inv.spec.mcp_name,
        trace=inv.trace,
        stage="cancelled",
        attempt=inv.attempts,
        max_attempts=inv.max_attempts,
        message=message,
        execution_scope=inv.scope.as_dict(),
        required=inv.scope.catalog_task,
    )


def record_failure(inv: ToolInvocation, exc: BaseException) -> dict[str, Any]:
    """Normalize a failure into an error envelope and record it."""

    spec, ctx = inv.spec, inv.ctx
    inv.trace = _refresh_tool_trace(ctx, inv.trace)
    duration_ms = (perf_counter() - inv.started) * 1000
    normalized = normalize_error(
        exc,
        tool_name=spec.mcp_name,
        idempotent=spec.idempotent,
    )
    envelope = _error_envelope(
        normalized=normalized.as_dict(),
        duration_ms=duration_ms,
        trace=inv.trace,
        attempts=inv.attempts,
    )
    if inv.reservation is not None and inv.reservation.owner:
        _finish_idempotency(
            ctx,
            inv.reservation,
            envelope=envelope,
        )
    record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=inv.trace,
        stage="failed",
        attempt=inv.attempts,
        max_attempts=inv.max_attempts,
        message=normalized.message,
        execution_scope=inv.scope.as_dict(),
        required=inv.scope.catalog_task,
    )
    record_tool_call(
        ctx=ctx,
        tool_name=spec.mcp_name,
        public_args=inv.manifest_args,
        forced_args=spec.forces,
        status="error",
        duration_ms=duration_ms,
        error=normalized.message,
        result=envelope,
        execution_scope=inv.scope.as_dict(),
    )
    logger.error(
        "%s tool %s failed [%s]: %s",
        resolve_runtime(ctx).label.upper(),
        spec.mcp_name,
        normalized.code,
        normalized.message,
        exc_info=not isinstance(exc, ToolExecutionError),
    )
    return envelope


def finalize_success(inv: ToolInvocation, committed: CommittedResult) -> dict[str, Any]:
    """Build the success envelope, publish it to waiters, and record completion."""

    spec, ctx = inv.spec, inv.ctx
    duration_ms = (perf_counter() - inv.started) * 1000
    envelope = _success_envelope(
        committed.coerced,
        duration_ms=duration_ms,
        trace=inv.trace,
        attempts=inv.attempts,
        output_bytes=committed.output_bytes,
        artifact_ids=committed.artifact_ids,
        warnings=committed.warnings,
    )
    if (
        inv.idempotency_key is not None
        and inv.request_digest is not None
        and inv.receipt_request is None
    ):
        _cache_store(
            ctx,
            spec=spec,
            trace=inv.trace,
            invocation_scope=inv.scope,
            idempotency_key=inv.idempotency_key,
            request_digest=inv.request_digest,
            envelope=envelope,
        )
    if inv.reservation is not None and inv.reservation.owner:
        _finish_idempotency(
            ctx,
            inv.reservation,
            envelope=envelope,
        )
    record_tool_progress(
        ctx=ctx,
        tool_name=spec.mcp_name,
        trace=inv.trace,
        stage="completed",
        attempt=inv.attempts,
        max_attempts=inv.max_attempts,
        cached=bool(envelope["metrics"]["cached"]),
        execution_scope=inv.scope.as_dict(),
    )
    record_tool_call(
        ctx=ctx,
        tool_name=spec.mcp_name,
        public_args=inv.manifest_args,
        forced_args=spec.forces,
        status="success",
        duration_ms=duration_ms,
        result=envelope,
        execution_scope=inv.scope.as_dict(),
    )
    return envelope
