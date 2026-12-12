"""Adapt cs_copilot toolkit methods into bounded, typed MCP v2 tools.

The runtime-neutral execution pipeline (authorization, read and write
boundaries, idempotency, artifact registration, durable tool events, and result
envelopes) lives in :mod:`cs_copilot.execution`, where the in-process runtime
can share it. This module owns what is specific to MCP: the public tool
signature, the ``idempotency_key`` parameter, injection of the MCP agent shim,
and subprocess worker dispatch. Scientific logic remains in the toolkit
methods themselves.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
from dataclasses import replace
from typing import Any, Callable, Dict, Mapping, Optional

from cs_copilot.execution.envelopes import RESULT_SCHEMA_VERSION
from cs_copilot.execution.idempotency import MAX_IDEMPOTENCY_ENTRIES
from cs_copilot.execution.kernel import AttemptContext, ExecutedCall
from cs_copilot.execution.runner import execute_async, in_process_async_executor
from cs_copilot.execution.scope import _handoff_timeout_error
from cs_copilot.execution.spec import (
    DEFAULT_MAX_OUTPUT_BYTES,
    INJECTED_PARAMS,
    ToolSpec,
    _public_parameters,
)

from .context import MCPAgentContext
from .errors import MCPErrorCode, MCPToolError

__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "INJECTED_PARAMS",
    "MAX_IDEMPOTENCY_ENTRIES",
    "RESULT_SCHEMA_VERSION",
    "ToolSpec",
    "build_tool",
]

_DEPICTION_READS = {"explorer_inspect_view", "explorer_get_selection", "explorer_open_handoff"}


def _depiction_result(envelope: dict[str, Any]):
    """Keep source identities in the normal envelope and PNG bytes in native content blocks."""
    from mcp.types import CallToolResult, ImageContent, TextContent

    page = envelope["data"]
    depictions = page["depictions"]
    records, images = [], []
    for original in depictions["records"]:
        record = original.copy()
        encoded = record.pop("data", None)
        if encoded is not None:
            images.append(ImageContent(type="image", mimeType=record["mime_type"], data=encoded))
        records.append(record)
    metadata = {**envelope, "data": {**page, "depictions": {**depictions, "records": records}}}
    return CallToolResult(
        content=[
            TextContent(type="text", text=json.dumps(metadata, ensure_ascii=False, indent=2)),
            *images,
        ],
        structuredContent=metadata,
    )


def _with_idempotency_parameter(
    parameters: list[inspect.Parameter],
    spec: ToolSpec,
) -> list[inspect.Parameter]:
    if not spec.idempotent:
        return parameters
    if any(param.name == "idempotency_key" for param in parameters):
        raise ValueError(
            f"{spec.mcp_name}: idempotency_key is reserved by the MCP execution policy"
        )
    idempotency_param = inspect.Parameter(
        "idempotency_key",
        kind=inspect.Parameter.KEYWORD_ONLY,
        default=None,
        annotation=Optional[str],
    )
    kept = list(parameters)
    for index, param in enumerate(kept):
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            kept.insert(index, idempotency_param)
            break
    else:
        kept.append(idempotency_param)
    return kept


def build_tool(
    spec: ToolSpec,
    instance: Any,
    ctx: MCPAgentContext,
    *,
    allow_idempotency_key: bool = True,
) -> Callable[..., Any]:
    """Return an async FastMCP callable with a stable v2 result envelope."""

    bound_method = getattr(instance, spec.method)
    if (
        spec.timeout_s is not None
        and not spec.run_in_worker_process
        and not inspect.iscoroutinefunction(bound_method)
    ):
        raise ValueError(
            f"{spec.mcp_name}: timeout_s cannot safely cancel an in-process "
            "synchronous tool; use a worker process or an async method"
        )
    sig, public_params = _public_parameters(bound_method, spec.forces)
    public_param_names = {param.name for param in public_params}
    unknown_read_fields = sorted(set(spec.read_artifact_fields) - public_param_names)
    if unknown_read_fields:
        raise ValueError(
            f"{spec.mcp_name}: read_artifact_fields reference unknown public "
            f"parameters: {', '.join(unknown_read_fields)}"
        )
    if allow_idempotency_key:
        public_params = _with_idempotency_parameter(public_params, spec)
    public_signature = inspect.Signature(
        parameters=public_params,
        return_annotation=dict[str, Any],
    )
    public_annotations: Dict[str, Any] = {
        param.name: param.annotation
        for param in public_params
        if param.annotation is not inspect.Parameter.empty
    }
    public_annotations["return"] = dict[str, Any]

    if spec.run_in_worker_process:
        # Worker jobs rebuild their own context in the child process.
        inject = None
        executor = _worker_executor(spec, ctx)
    else:
        inject = _mcp_injector(sig, ctx)
        executor = in_process_async_executor(spec, bound_method)

    async def _invoke(**kwargs: Any) -> Any:
        if not allow_idempotency_key:
            kwargs.pop("idempotency_key", None)
        if spec.mcp_name == "explorer_export_handoff" and kwargs.get("continue_analysis") is True:
            # One acceptance per grant in this recipient run. SecretStr's display value masks
            # every grant identically; fingerprint the credential without recording its bytes.
            grant = kwargs["handoff_ref"].get_secret_value()
            kwargs["idempotency_key"] = (
                "continue:v1:" + hashlib.sha256(grant.encode("utf-8")).hexdigest()
            )
        if spec.manages_run_artifacts and kwargs.get("idempotency_key") is not None:
            # Omitted optional arguments and their explicit defaults describe
            # the same scientific request across host SDKs.
            defaults = {
                param.name: param.default
                for param in public_params
                if param.default is not inspect.Parameter.empty
            }
            kwargs = {**defaults, **kwargs}
            if spec.mcp_name == "explorer_import_dataset":
                # Optional fields introduced after the original importer must
                # not alter accepted attachment or bundled-example receipts.
                for name in ("example", "column_mapping", "expected_preview_sha256"):
                    if kwargs.get(name) is None:
                        kwargs.pop(name, None)
            if spec.mcp_name == "explorer_save_selection" and kwargs.get("region") is None:
                # Preserve receipts for node and compound selections saved before region existed.
                kwargs.pop("region", None)
        outcome = await execute_async(
            spec,
            ctx,
            kwargs,
            executor=executor,
            inject=inject,
        )
        if spec.mcp_name in _DEPICTION_READS and kwargs.get("include_depictions") and outcome.ok:
            return _depiction_result(outcome.envelope)
        return outcome.envelope

    _invoke.__name__ = spec.mcp_name
    _invoke.__qualname__ = spec.mcp_name
    _invoke.__doc__ = spec.summary or (bound_method.__doc__ or "").strip()
    _invoke.__signature__ = public_signature  # type: ignore[attr-defined]
    _invoke.__annotations__ = public_annotations
    _invoke.__wrapped__ = bound_method  # type: ignore[attr-defined]
    return _invoke


def _mcp_injector(sig: inspect.Signature, ctx: MCPAgentContext):
    """Inject the MCP agent shim and session state the toolkit method declares."""

    def inject(call_kwargs: Dict[str, Any], session_view: Optional[Dict[str, Any]]) -> None:
        if "agent" in sig.parameters:
            if session_view is None:
                call_kwargs["agent"] = ctx
            else:
                invocation_agent = copy.copy(ctx)
                invocation_agent.session_state = session_view
                call_kwargs["agent"] = invocation_agent
        if "session_state" in sig.parameters:
            call_kwargs["session_state"] = (
                session_view if session_view is not None else ctx.session_state
            )

    return inject


def _worker_executor(spec: ToolSpec, ctx: MCPAgentContext):
    """Run ``spec`` in a subprocess worker whose commit the parent accepts."""

    async def execute(call_kwargs: Mapping[str, Any], attempt: AttemptContext) -> ExecutedCall:
        from .jobs import DeferredToolJob, run_tool_job

        # The worker runner owns process-group termination and uses
        # ``worker_timeout_s``. Cancellation is delayed until the cleanup
        # thread has reaped that process, so no mutating job is orphaned.
        effective_spec = spec
        handoff_limited = False
        if attempt.handoff_remaining_s is not None and (
            spec.worker_timeout_s is None or attempt.handoff_remaining_s <= spec.worker_timeout_s
        ):
            effective_spec = replace(spec, worker_timeout_s=attempt.handoff_remaining_s)
            handoff_limited = True
        try:
            result = await _run_deferred_worker_to_completion(
                run_tool_job,
                effective_spec,
                call_kwargs,
                ctx,
                defer_commit=True,
            )
        except MCPToolError as exc:
            if handoff_limited and exc.code == MCPErrorCode.TIMEOUT.value:
                raise _handoff_timeout_error(attempt.scope) from exc
            raise
        if not isinstance(result, DeferredToolJob):
            raise MCPToolError(
                "worker result was not deferred for parent acceptance",
                code=MCPErrorCode.INTERNAL,
            )
        return ExecutedCall(result.result, deferred=result)

    return execute


async def _run_deferred_worker_to_completion(
    function: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Wait through cancellation so a returned worker staging lease is aborted."""

    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError as cancelled:
        while True:
            try:
                outcome = await asyncio.shield(task)
                break
            except asyncio.CancelledError:
                # Keep ownership of the worker lease across repeated
                # cancellation requests until the process has been reaped.
                continue
            except Exception:  # noqa: BLE001
                outcome = None
                break
        from .jobs import DeferredToolJob

        if isinstance(outcome, DeferredToolJob):
            outcome.abort()
        raise cancelled
