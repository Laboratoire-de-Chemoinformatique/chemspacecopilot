"""Durable idempotency for run-native Explorer writers.

A reservation pins the request before the first write. Identical interrupted
requests can reproduce content-addressed artifacts. Only one acceptance can
advance working memory; its immutable response artifact is used on every replay.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from cs_copilot.workflows.runtime import WorkflowEvent, WorkflowRun

    from .kernel import AcceptedResult, ToolInvocation

from .errors import ToolErrorCode, ToolExecutionError


class AcceptedReceipt(Exception):
    """Raised by the ledger precondition when another invocation already committed."""

    def __init__(self, receipt: Mapping[str, Any]):
        super().__init__("Operation already accepted")
        self.receipt = receipt


@dataclass(frozen=True)
class ReceiptRequest:
    operation_id: str
    request_digest: str

    @classmethod
    def scoped(cls, inv: ToolInvocation) -> ReceiptRequest:
        layout = inv.ctx.run_context.layout
        key = [
            layout.session_id,
            layout.run_id,
            inv.scope.task_id,
            inv.scope.task_attempt,
            inv.scope.handoff_id,
            inv.spec.mcp_name,
            inv.idempotency_key,
        ]
        identity = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        return cls(identity, inv.request_digest)

    def fields(self) -> dict[str, Any]:
        return {
            "version": 1,
            "operation_id": self.operation_id,
            "request_digest": self.request_digest,
        }

    def check(self, run: WorkflowRun, events: Sequence[WorkflowEvent]) -> None:
        """Run under the ledger's compare-and-append precondition on every collision."""
        for event in reversed(events):
            if event.event_type != "tool_progress":
                continue
            stage = event.payload.get("stage")
            if stage not in {"started", "result_accepted"}:
                continue
            entry = event.payload.get("operation_receipt")
            if not entry or entry.get("operation_id") != self.operation_id:
                continue
            if entry.get("version") != 1:
                raise ToolExecutionError("Unsupported Explorer operation receipt version")
            if entry.get("request_digest") != self.request_digest:
                raise ToolExecutionError(
                    "idempotency_key was already used with different arguments",
                    code=ToolErrorCode.INVALID_INPUT,
                )
            if stage == "result_accepted":
                raise AcceptedReceipt(entry)
            # A retry may resume a prior, unfinished reservation. An older
            # acceptance cannot precede it: every reservation runs this check.
            break
        from cs_copilot.workflows.runtime import _require_mutable_run

        _require_mutable_run(run, operation="reserve or accept an Explorer operation")


def stage_response(
    inv: ToolInvocation, accepted: AcceptedResult, artifact_ids: list[str], warnings: list[str]
) -> dict[str, Any]:
    """Publish response bytes without changing the current selection or map."""
    from cs_copilot.explorer.artifacts import ExplorerStore, explorer_registration

    from .tracing import _bind_tool_span

    data = accepted.coerced
    parents = tuple(sorted({ref for field, ref in data.items() if field.endswith("_ref")}))
    if not parents:
        raise ValueError("Run-native receipt has no scientific output reference")
    response = {"operation": inv.receipt_request.fields(), "data": data}
    raw = json.dumps(
        response, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    store = ExplorerStore(inv.ctx.run_context)
    with (
        _bind_tool_span(inv.trace),
        explorer_registration(
            tool_name=inv.spec.mcp_name, task_id=inv.scope.task_id, span_id=inv.trace["span_id"]
        ),
    ):
        ref = store.put(
            "explorer_operation_result", raw, mime_type="application/json", parents=parents
        )
    return {
        **inv.receipt_request.fields(),
        "response_ref": ref,
        "artifact_ids": list(artifact_ids),
        "warnings": list(warnings),
        "output_bytes": accepted.output_bytes,
    }


def read_response(inv: ToolInvocation, receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the accepted response and its scientific dependency graph in the current run."""
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.storage import S3
    from cs_copilot.workflows.runtime import ArtifactIntegrityError

    from .envelopes import _success_envelope

    run = inv.ctx.run_context
    store = ExplorerStore(run)
    response_ref = receipt["response_ref"]
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        meta = store.describe(response_ref)
        if meta["kind"] != "explorer_operation_result":
            raise ArtifactIntegrityError("Invalid accepted response artifact type")
        response = json.loads(store.read(response_ref))
        if response["operation"] != inv.receipt_request.fields():
            raise ArtifactIntegrityError("Response artifact belongs to a different operation")
        data = response["data"]
        if (
            data.get("session_id") != run.layout.session_id
            or data.get("run_id") != run.layout.run_id
        ):
            raise ArtifactIntegrityError("Accepted response belongs to a different run")
        roots = set(meta["parents"])
        if roots != {ref for field, ref in data.items() if field.endswith("_ref")}:
            raise ArtifactIntegrityError("Accepted response references differ from its lineage")
        pending = list(roots)
        visited = set()
        while pending:
            ref = pending.pop()
            if ref in visited:
                continue
            visited.add(ref)
            info = store.describe(ref)
            run.verify_artifact(ref.rsplit("/", 1)[1])
            pending.extend(info["parents"])
        verified_ids = {ref.rsplit("/", 1)[1] for ref in visited}
        for artifact_id in receipt["artifact_ids"]:
            if artifact_id not in verified_ids:
                run.verify_artifact(artifact_id)
    return _success_envelope(
        data,
        trace=inv.trace,
        duration_ms=0,
        attempts=0,
        output_bytes=receipt["output_bytes"],
        artifact_ids=receipt["artifact_ids"],
        warnings=receipt["warnings"],
    )
