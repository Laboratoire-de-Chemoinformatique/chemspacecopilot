"""Independent MCP server processes coordinate keyed Explorer writes on one local ledger."""

import asyncio
from importlib.resources import files

import pytest
from test_explorer_tools import _call, _client

pytestmark = pytest.mark.live


async def _run(tmp_path):
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    args = {
        name.replace(".", "_"): {"text": fixture.joinpath(name).read_text("utf-8")}
        for name in ("registry.csv", "assays.csv", "structures.sdf")
    }
    async with _client(tmp_path, "explorer") as first:
        imported = (await _call(first, "import_dataset", idempotency_key="input", **args))["data"]
        mapped = (
            await _call(
                first, "open_map", dataset_ref=imported["dataset_ref"], idempotency_key="map"
            )
        )["data"]
        selection_args = {
            "map_ref": mapped["map_ref"],
            "nodes": ["N7"],
            "idempotency_key": "selection",
        }
        async with _client(tmp_path, "explorer", imported["run_id"]) as second:
            results = await asyncio.gather(
                *(_call(client, "save_selection", **selection_args) for client in (first, second))
            )
            assert [item["data"] for item in results] == [results[0]["data"]] * 2
            assert sum(item["metrics"]["cached"] for item in results) == 1
            ref = results[0]["data"]["selection_ref"]
            original = await _call(
                first, "export_selection", selection_ref=ref, idempotency_key="export"
            )

    async with _client(tmp_path, "explorer", imported["run_id"]) as reopened:
        for operation, kwargs in [
            ("import_dataset", {**args, "idempotency_key": "input"}),
            ("open_map", {"dataset_ref": imported["dataset_ref"], "idempotency_key": "map"}),
            ("save_selection", selection_args),
            ("export_selection", {"selection_ref": ref, "idempotency_key": "export"}),
        ]:
            result = await _call(reopened, operation, **kwargs)
            assert result["metrics"]["cached"]
            if operation == "export_selection":
                assert result["data"] == original["data"]
        conflict = await _call(
            reopened, "save_selection", success=False, **{**selection_args, "nodes": ["N3"]}
        )
        assert conflict["error"]["code"] == "invalid_input"


def test_competing_processes_and_reconnect_replay_accepted_resource_refs(tmp_path):
    asyncio.run(_run(tmp_path))


@pytest.mark.parametrize("checkpoint", ["before_bytes", "first_artifact", "after_acceptance"])
def test_terminated_writer_can_retry_its_operation_from_a_new_process(
    tmp_path, monkeypatch, checkpoint
):
    import json
    import os
    import subprocess
    import sys

    from cs_copilot.explorer.service import import_dataset, open_map
    from cs_copilot.workflows import RunContext

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USE_S3", "false")
    run = RunContext.create("mcp-session", session_id="explorer-test")
    fixtures = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = import_dataset(
        run,
        *(
            fixtures.joinpath(n).read_bytes()
            for n in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    mapped = open_map(run, dataset["dataset_ref"])
    args = {"map_ref": mapped["map_ref"], "nodes": ["N7"], "idempotency_key": "interrupted"}

    # os._exit deliberately prevents finally/atexit, the transport response,
    # the process cache and any synthetic failure event from aiding recovery.
    code = """
import asyncio, json, os, sys
from cs_copilot.execution import kernel
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.mcp.context import MCPAgentContext
from cs_copilot.mcp.facades.explorer import ExplorerFacade
from cs_copilot.mcp.tool_adapter import build_tool
from cs_copilot.mcp.tool_specs.explorer import SPECS
from cs_copilot.workflows import RunContext

checkpoint, run_id, args = sys.argv[1:]
ctx = MCPAgentContext()
ctx.run_context = RunContext.load(run_id, session_id="explorer-test")
ctx.run_context.bind_session_state(ctx.session_state)
ctx.session_state["mcp_profile"] = "explorer"
spec = next(s for s in SPECS if s.method == "save_selection")
original_put = ExplorerStore.put
original_accept = kernel._record_tool_acceptance

def save(self, *a, **kw):
    if checkpoint == "before_bytes":
        os._exit(73)
    result = original_put(self, *a, **kw)
    if checkpoint == "first_artifact":
        os._exit(73)
    return result

def accept(*a, **kw):
    original_accept(*a, **kw)
    if checkpoint == "after_acceptance":
        os._exit(73)

ExplorerStore.put = save
kernel._record_tool_acceptance = accept
asyncio.run(build_tool(spec, ExplorerFacade(), ctx)(**json.loads(args)))
"""
    child = subprocess.run(
        [sys.executable, "-c", code, checkpoint, run.layout.run_id, json.dumps(args)],
        env=dict(os.environ),
        capture_output=True,
        timeout=90,
    )
    assert child.returncode == 73, child.stderr.decode()

    async def retry():
        async with _client(tmp_path, "explorer", run.layout.run_id) as client:
            return await _call(client, "save_selection", **args)

    recovered = asyncio.run(retry())
    assert recovered["metrics"]["cached"] == (checkpoint == "after_acceptance")
    selection_id = recovered["data"]["selection_ref"].split("/")[-1]
    assert selection_id in recovered["artifact_ids"]
    run.refresh(verify_artifacts=True)
    receipts = [
        e
        for e in run.events
        if e.payload.get("stage") == "result_accepted" and e.payload.get("operation_receipt")
    ]
    assert len(receipts) == 1 and recovered["data"]["counts"]["assay_observations"] == 3
