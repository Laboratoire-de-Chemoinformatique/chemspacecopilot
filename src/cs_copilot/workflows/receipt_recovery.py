"""Ledger proof for retiring interrupted run-native Explorer writes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Collection, Mapping, Sequence

from cs_copilot.execution.errors import AcceptedReceipt

if TYPE_CHECKING:
    from .runtime import WorkflowEvent, WorkflowRun


# Only these leaf tools confine every write to an immutable Explorer artifact.
# A new writer needs the same guarantee before its interrupted spans may retire.
_LEAF_WRITERS = frozenset(
    {
        "explorer_import_dataset",
        "explorer_open_map",
        "explorer_save_selection",
        "explorer_analyze_properties",
        "explorer_export_selection",
    }
)
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _operation_scope(run: WorkflowRun, event: WorkflowEvent) -> tuple | None:
    p = event.payload
    receipt = p.get("operation_receipt")
    if (
        not isinstance(receipt, Mapping)
        or type(receipt.get("version")) is not int
        or receipt["version"] != 1
        or not isinstance(p.get("tool_name"), str)
        or p["tool_name"] not in _LEAF_WRITERS
        or p.get("delegates_execution")
        or event.run_id != run.run_id
        or p.get("run_id") != run.run_id
        or p.get("session_id") != run.session_id
    ):
        return None
    identity = (receipt.get("operation_id"), receipt.get("request_digest"))
    if not (
        all(isinstance(value, str) and _DIGEST.fullmatch(value) for value in identity)
        and all(p.get(k) is None or isinstance(p[k], str) for k in ("task_id", "handoff_id"))
        and (p.get("task_attempt") is None or type(p["task_attempt"]) is int)
    ):
        return None
    return (p["tool_name"], p.get("task_id"), p.get("task_attempt"), p.get("handoff_id"), *identity)


def _response_lineage(
    run: WorkflowRun,
    ref: str,
    scope: tuple,
    starts: Mapping[str, WorkflowEvent],
    ambiguous: set[str],
) -> set[str]:
    """Read only ledger metadata. Actual bytes are reverified on every response replay."""
    from cs_copilot.workflows.working_set import artifact_id_for_ref

    try:
        root = artifact_id_for_ref(ref, run.run_id)
        record = run.artifacts[root]
        producer = record.provenance.get("invocation_span_id")
        if (
            record.artifact_type != "explorer_operation_result"
            or record.producer_tool != scope[0]
            or record.producer_task_id != scope[1]
            or record.provenance.get("registration") != "automatic"
            or not record.provenance.get("parents")
            or producer in ambiguous
            or producer not in starts
            or _operation_scope(run, starts[producer]) != scope
        ):
            return set()
        ids = set()
        remaining = [root]
        while remaining:
            identifier = remaining.pop()
            if identifier in ids:
                continue
            record = run.artifacts[identifier]
            if record.provenance.get("schema_version") != 1:
                return set()
            ids.add(identifier)
            remaining.extend(
                artifact_id_for_ref(parent, run.run_id) for parent in record.provenance["parents"]
            )
        return ids
    except (KeyError, TypeError, ValueError):
        return set()


def superseding_receipts(
    run: WorkflowRun | None, events: Sequence[WorkflowEvent], spans: Collection[str]
) -> dict[str, Mapping]:
    """Identify earlier leaf invocations wholly accounted for by an accepted retry.

    Keep the original events for audit and derive this from old ledgers, too.
    A second start for the same span, delegated work, or an unrelated artifact
    makes ownership ambiguous; supervisor recovery still applies in those cases.
    """
    if run is None or not spans:
        return {}
    # Most runs have no accepted durable Explorer receipts. Keep ordinary
    # lifecycle checks cheap and independent of their telemetry formats.
    if not any(
        e.payload.get("operation_receipt") and e.payload.get("stage") == "result_accepted"
        for e in events
    ):
        return {}
    starts = {}
    ambiguous = set()
    accepted = []
    for event in events:
        p = event.payload
        parent = p.get("parent_span_id")
        if isinstance(parent, str) and parent:
            ambiguous.add(parent)
        span = p.get("span_id")
        if not isinstance(span, str) or not span:
            continue
        if event.event_type == "tool_progress" and p.get("stage") == "started":
            if span in starts:
                ambiguous.add(span)
            starts[span] = event
        elif span not in starts:
            ambiguous.add(span)
        else:
            start = starts[span].payload
            if (
                event.event_type not in {"tool_progress", "tool_call_recorded"}
                or any(
                    p.get(k) != start.get(k)
                    for k in ("tool_name", "run_id", "session_id", "task_id")
                )
                or any(k in p and p[k] != start.get(k) for k in ("task_attempt", "handoff_id"))
                or p.get("delegates_execution")
                or (
                    p.get("operation_receipt") is not None
                    and _operation_scope(run, starts[span]) != _operation_scope(run, event)
                )
            ):
                ambiguous.add(span)
        if (
            event.event_type == "tool_progress"
            and p.get("stage") == "result_accepted"
            and p.get("operation_receipt")
        ):
            accepted.append(event)

    candidates = {}
    for span in spans:
        if (
            span not in ambiguous
            and span in starts
            and (scope := _operation_scope(run, starts[span]))
        ):
            candidates.setdefault(scope, []).append(span)
    if not candidates:
        return {}
    result = {}
    for event in accepted:
        winner = event.payload["span_id"]
        scope = _operation_scope(run, event)
        if scope not in candidates or winner in ambiguous or winner not in starts:
            continue
        if (
            _operation_scope(run, starts[winner]) != scope
            or starts[winner].sequence >= event.sequence
        ):
            continue
        contenders = [
            span
            for span in candidates[scope]
            if span != winner and starts[span].sequence < event.sequence
        ]
        if not contenders:
            continue
        receipt = event.payload["operation_receipt"]
        ids = _response_lineage(run, receipt.get("response_ref"), scope, starts, ambiguous)
        if not ids:
            continue
        for span in contenders:
            if all(
                record.artifact_id in ids
                and record.producer_tool == scope[0]
                and record.producer_task_id == scope[1]
                and record.provenance.get("registration") == "automatic"
                for record in run.artifacts.values()
                if record.provenance.get("invocation_span_id") == span
            ):
                result[span] = receipt
    return result


def fence_superseded_span(
    run: WorkflowRun | None, events: Sequence[WorkflowEvent], span: str
) -> None:
    if receipt := superseding_receipts(run, events, {span}).get(span):
        raise AcceptedReceipt(receipt)
