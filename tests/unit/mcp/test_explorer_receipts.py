"""Retries of accepted run-native operations survive a new MCP process context."""

import asyncio
from importlib.resources import files

import pytest

from cs_copilot.execution.idempotency import _request_digest
from cs_copilot.explorer.service import import_dataset, open_map
from cs_copilot.mcp.context import MCPAgentContext
from cs_copilot.mcp.facades.explorer import ExplorerFacade
from cs_copilot.mcp.tool_adapter import build_tool
from cs_copilot.mcp.tool_specs.explorer import SPECS
from cs_copilot.workflows import RunContext


def _context(run):
    ctx = MCPAgentContext()
    ctx.run_context = RunContext.load(run.layout.run_id, session_id=run.layout.session_id)
    ctx.run_context.bind_session_state(ctx.session_state)
    ctx.session_state["mcp_profile"] = "explorer"
    return ctx


def _select(ctx, args):
    spec = next(s for s in SPECS if s.method == "save_selection")
    return asyncio.run(build_tool(spec, ExplorerFacade(), ctx)(**args))


@pytest.fixture
def mapped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USE_S3", "false")
    run = RunContext.create("mcp-session", session_id="lab")
    source = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = import_dataset(
        run,
        *(
            source.joinpath(name).read_bytes()
            for name in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    return run, open_map(run, dataset["dataset_ref"])["map_ref"]


def test_reconnect_returns_original_selection_without_resetting_working_set(mapped):
    run, map_ref = mapped
    first = _context(run)
    a = {
        "map_ref": map_ref,
        "nodes": ["N7"],
        "name": "left",
        "idempotency_key": "client-private-key",
    }
    original = _select(first, a)
    assert original["status"] == "success", original
    b = {"map_ref": map_ref, "nodes": ["N3"], "name": "right", "idempotency_key": "second"}
    newer = _select(first, b)
    assert newer["status"] == "success", newer
    reopened = _context(run)
    before = reopened.run_context.run.working_set
    replay = _select(reopened, {**a, "compounds": None, "region": None})
    assert replay["status"] == "success" and replay["metrics"]["cached"], replay
    assert replay["data"] == original["data"] and replay["artifact_ids"] == original["artifact_ids"]
    assert reopened.run_context.refresh().working_set == before
    receipts = [
        e
        for e in reopened.run_context.events
        if e.payload.get("stage") == "result_accepted" and e.payload.get("operation_receipt")
    ]
    assert len(receipts) == 2
    # A pre-rectangle release hashed these four public arguments for this exact request.
    assert receipts[0].payload["operation_receipt"]["request_digest"] == _request_digest(
        {"map_ref": map_ref, "nodes": ["N7"], "compounds": None, "name": "left"}, {}
    )
    assert all("client-private-key" not in repr(e.payload) for e in reopened.run_context.events)
    conflict = _select(_context(run), {**a, "nodes": ["N3"]})
    assert conflict["error"]["code"] == "invalid_input"
    assert "different arguments" in conflict["error"]["message"]


@pytest.mark.parametrize("target", ["response", "figure"])
def test_replay_rejects_damaged_response_or_transitive_science_input(mapped, target):
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.storage import S3

    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "original"}
    ctx = _context(run)
    original = _select(ctx, args)
    assert original["status"] == "success"
    receipt = next(
        e.payload["operation_receipt"]
        for e in ctx.run_context.events
        if e.payload.get("stage") == "result_accepted" and "operation_receipt" in e.payload
    )
    if target == "response":
        ref = receipt["response_ref"]
    else:
        import json

        ref = json.loads(ExplorerStore(ctx.run_context).read(map_ref))["figure_ref"]
    record = ctx.run_context.run.artifacts[ref.rsplit("/", 1)[1]]
    with (
        S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"),
        S3.open(run.layout.artifact_rel_path(record.relative_path), "wb") as f,
    ):
        f.write(b"damaged")
    replay = _select(_context(run), args)
    assert replay["status"] == "error" and "checksum" in replay["error"]["message"]


def test_operation_reuses_published_bytes_after_interruption_before_acceptance(mapped, monkeypatch):
    from cs_copilot.execution import kernel

    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "recover"}
    ctx = _context(run)
    with monkeypatch.context() as patcher:

        def interrupted(**kwargs):
            raise RuntimeError("simulated process interruption before acceptance")

        patcher.setattr(kernel, "_record_tool_acceptance", interrupted)
        assert _select(ctx, args)["status"] == "error"
    staged = set(ctx.run_context.refresh().artifacts)
    assert not ctx.run_context.run.working_set["current"].get("selection")
    recovered = _context(run)
    assert _select(recovered, args)["status"] == "success"
    assert set(recovered.run_context.refresh().artifacts) == staged
    assert _select(_context(run), args)["metrics"]["cached"]


def test_receipt_acceptance_arbitrates_an_interleaved_retry(mapped, monkeypatch):
    from cs_copilot.execution import kernel

    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "race"}
    # A second independently loaded context accepts the same request at the
    # first writer's CAS boundary, as can happen across separate server processes.
    winner_ctx = _context(run)
    original_accept = kernel._record_tool_acceptance
    winner = {}

    def accept_against_competitor(**kwargs):
        req = kwargs["receipt_request"]
        if req is not None and not winner:
            from cs_copilot.workflows import RunContext

            contender = RunContext.load(run.layout.run_id, session_id=run.layout.session_id)
            contender.append_event(
                "tool_progress",
                {
                    "stage": "result_accepted",
                    "tool_name": "explorer_save_selection",
                    "operation_receipt": kwargs["operation_receipt"],
                    "working_set_update": kwargs["working_set_update"],
                },
                precondition=req.check,
            )
            winner.update(kwargs["operation_receipt"])
        return original_accept(**kwargs)

    monkeypatch.setattr(kernel, "_record_tool_acceptance", accept_against_competitor)
    replay = _select(winner_ctx, args)
    assert replay["status"] == "success" and replay["metrics"]["cached"]
    accepts = [
        e
        for e in winner_ctx.run_context.events
        if e.payload.get("operation_receipt", {}).get("response_ref")
    ]
    assert len(accepts) == 1


def test_completed_run_replays_previously_accepted_result_and_denies_new_operation(mapped):
    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "before-completion"}
    accepted = _select(_context(run), args)
    assert accepted["status"] == "success"
    run.refresh()
    run.complete()
    assert _select(_context(run), args)["data"] == accepted["data"]
    assert _select(_context(run), {**args, "idempotency_key": "new"})["status"] == "error"


def test_receipt_is_scoped_to_its_run(mapped):
    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "scope"}
    assert _select(_context(run), args)["status"] == "success"
    other = RunContext.create("mcp-session", session_id=run.layout.session_id)
    denied = _select(_context(other), args)
    assert denied["status"] == "error" and not denied["metrics"]["cached"]
    other.refresh()
    assert not any(e.payload.get("stage") == "result_accepted" for e in other.events)


def test_only_independently_proven_leaf_spans_are_superseded(mapped):
    from dataclasses import replace

    from cs_copilot.workflows.receipt_recovery import superseding_receipts
    from cs_copilot.workflows.runtime import _is_pending_tool_span, _pending_tool_invocations

    run, map_ref = mapped
    args = {"map_ref": map_ref, "nodes": ["N7"], "idempotency_key": "scope"}
    assert _select(_context(run), args)["status"] == "success"
    assert (
        _select(_context(run), {**args, "idempotency_key": "another", "nodes": ["N3"]})["status"]
        == "success"
    )
    state = run.refresh()
    accepted = next(e for e in run.events if e.payload.get("stage") == "result_accepted")
    started = next(e for e in run.events if e.payload.get("span_id") == accepted.payload["span_id"])
    receipt = started.payload["operation_receipt"]

    # Rebuild a ledger prefix with independent interrupted reservations preceding
    # the real winner. Only the matching leaf span may stop blocking transitions.
    def start(span_id, **fields):
        return replace(started, payload={**started.payload, "span_id": span_id, **fields})

    variants = [
        start("recoverable"),
        start("different-key", operation_receipt={**receipt, "operation_id": "f" * 64}),
        start("different-digest", operation_receipt={**receipt, "request_digest": "f" * 64}),
        start("different-task", task_id="other"),
        start("different-attempt", task_attempt=42),
        start("different-handoff", handoff_id="another"),
        start("different-session", session_id="different"),
        start("different-run", run_id="different"),
        start("different-tool", tool_name="explorer_open_map"),
        start("unkeyed", operation_receipt=None),
        start("delegates", delegates_execution=True),
        start("nonleaf"),
        start("child", parent_span_id="nonleaf", tool_name="unrelated", operation_receipt=None),
        start("reused"),
        start("reused", tool_name="another_owner", operation_receipt=None),
        start("extra-output"),
    ]
    # Simulate an interruption with an additional registered artifact outside
    # the winner's response lineage. Its operator still has to reconcile it.
    record = state.artifacts[map_ref.rsplit("/", 1)[1]]
    extra = replace(
        record,
        artifact_id="extra",
        producer_tool=started.payload["tool_name"],
        provenance={
            **record.provenance,
            "invocation_span_id": "extra-output",
            "registration": "automatic",
        },
    )
    state = replace(state, artifacts={**state.artifacts, "extra": extra})
    events = [*variants, *run.events]
    spans = {e.payload["span_id"] for e in variants}
    match = superseding_receipts(state, events, spans)
    assert match == {"recoverable": accepted.payload["operation_receipt"]}
    assert {
        s for s in spans if _is_pending_tool_span(events, s, authoritative_run=state)
    } == spans - {"recoverable"}
    pending = _pending_tool_invocations(events, authoritative_run=state)
    assert len(pending) == len(spans) - 1
    # A receipt without its winner's reservation or response artifact proves nothing.
    assert not superseding_receipts(state, [e for e in events if e is not started], spans)
    damaged = replace(
        accepted,
        payload={
            **accepted.payload,
            "operation_receipt": {**accepted.payload["operation_receipt"], "response_ref": map_ref},
        },
    )
    assert not superseding_receipts(state, [damaged if e is accepted else e for e in events], spans)
    # A valid response from the same tool and run still has to belong to this reservation.
    other = next(
        e.payload["operation_receipt"]["response_ref"]
        for e in run.events
        if e.payload.get("stage") == "result_accepted" and e is not accepted
    )
    foreign = replace(
        accepted,
        payload={
            **accepted.payload,
            "operation_receipt": {**accepted.payload["operation_receipt"], "response_ref": other},
        },
    )
    assert not superseding_receipts(state, [foreign if e is accepted else e for e in events], spans)
