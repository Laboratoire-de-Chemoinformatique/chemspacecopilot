"""Two independent stdio clients exchange the same durable Explorer references."""

import asyncio
import hashlib
import json
import os
import sys
from contextlib import asynccontextmanager
from importlib.resources import files

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

pytestmark = pytest.mark.live


@asynccontextmanager
async def _client(
    directory,
    profile,
    run_id=None,
    *,
    compatibility=False,
    handoffs=False,
    session_id="explorer-test",
):
    args = [
        "-m",
        "cs_copilot.mcp",
        "--profile",
        profile,
        "--session-id",
        session_id,
    ]
    if handoffs:
        args.append("--local-handoffs")
    if not compatibility:
        args.append("--no-chatgpt-compat")
    if run_id is not None:
        args += ["--run-id", run_id]
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=directory,
        env={**os.environ, "USE_S3": "false", "AGNO_TELEMETRY": "false"},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def _call(client, operation, *, success=True, **args):
    response = await client.call_tool(f"explorer_{operation}", args)
    assert not response.isError, response.content
    envelope = response.structuredContent
    assert envelope["status"] == ("success" if success else "error"), envelope
    return envelope


async def _exercise(tmp_path):
    source = files("cs_copilot.examples").joinpath("explorer_v1")
    inputs = {
        name.replace(".", "_"): {"text": source.joinpath(name).read_text()}
        for name in ("registry.csv", "assays.csv", "structures.sdf")
    }
    async with _client(tmp_path, "explorer") as writer:
        inventory = {tool.name: tool.annotations for tool in (await writer.list_tools()).tools}
        assert set(inventory) == {
            "explorer_import_dataset",
            "explorer_open_map",
            "explorer_inspect_view",
            "explorer_save_selection",
            "explorer_get_selection",
            "explorer_compare_selections",
            "explorer_export_selection",
        }
        readonly = {name for name, ann in inventory.items() if ann.readOnlyHint}
        assert readonly == {
            "explorer_get_selection",
            "explorer_inspect_view",
            "explorer_compare_selections",
        }

        # A transport attachment can refer only to immutable bytes in this run.
        invalid = {**inputs, "registry_csv": {"artifact_ref": str(tmp_path / "unregistered.csv")}}
        await _call(writer, "import_dataset", success=False, **invalid)
        imported = await _call(writer, "import_dataset", **inputs)
        dataset = imported["data"]
        assert dataset["dataset_ref"].rsplit("/", 1)[1] in imported["artifact_ids"]
        [item] = (await writer.read_resource(dataset["dataset_ref"])).contents
        source_refs = json.loads(item.text)["source_refs"]
        referenced = {
            name.replace(".", "_"): {"artifact_ref": ref} for name, ref in source_refs.items()
        }
        reused = await _call(writer, "import_dataset", **referenced)
        assert reused["data"]["dataset_ref"] == dataset["dataset_ref"]

        mapped = (await _call(writer, "open_map", dataset_ref=dataset["dataset_ref"]))["data"]
        region = (
            await _call(writer, "inspect_view", map_ref=mapped["map_ref"], nodes=["N7"], limit=1)
        )["data"]
        assert region["next_cursor"] == 1
        region = (
            await _call(writer, "inspect_view", map_ref=mapped["map_ref"], nodes=["N7"], cursor=1)
        )["data"]
        assert [row["observation_id"] for row in region["observations"]] == ["r02", "r03"]
        save_n7 = {
            "map_ref": mapped["map_ref"],
            "nodes": ["N7"],
            "name": "pair",
            "idempotency_key": "save-pair",
        }
        saved = (await _call(writer, "save_selection", **save_n7))["data"]
        newer = (
            await _call(
                writer, "save_selection", map_ref=mapped["map_ref"], nodes=["N3"], name="other"
            )
        )["data"]
        cached = await _call(writer, "save_selection", **save_n7)
        assert cached["data"] == saved and cached["metrics"]["cached"]
        manifest_uri = f"cscopilot://runs/{dataset['run_id']}/manifest.json"
        [manifest] = (await writer.read_resource(manifest_uri)).contents
        working_set = json.loads(manifest.text)["working_set"]
        assert working_set["current"]["selection"] == newer["selection_ref"]
        assert working_set["aliases"]["pair"] == [saved["selection_ref"]]
        exported = (await _call(writer, "export_selection", selection_ref=saved["selection_ref"]))[
            "data"
        ]
        [csv] = (await writer.read_resource(exported["csv_ref"])).contents
        assert hashlib.sha256(csv.text.encode()).hexdigest() in exported["output_sha256"].values()

    async with _client(tmp_path, "explorer-readonly", dataset["run_id"]) as reader:
        assert {tool.name for tool in (await reader.list_tools()).tools} == readonly
        selection = (await _call(reader, "get_selection", selection_ref=saved["selection_ref"]))[
            "data"
        ]
        assert selection["membership_sha256"] == saved["membership_sha256"]
        assert [r["observation_id"] for r in selection["observations"]] == ["r01", "r02", "r03"]
        comparison = (
            await _call(
                reader,
                "compare_selections",
                left_ref=saved["selection_ref"],
                right_ref=saved["selection_ref"],
            )
        )["data"]
        assert comparison["observations"]["both"]["count"] == 3
        assert (
            await reader.call_tool(
                "explorer_export_selection", {"selection_ref": saved["selection_ref"]}
            )
        ).isError

    async with _client(tmp_path, "explorer", compatibility=True) as other_run:
        await _call(other_run, "get_selection", success=False, selection_ref=saved["selection_ref"])
        await _call(other_run, "import_dataset", success=False, **referenced)
        assert saved["selection_ref"] not in {
            str(item.uri) for item in (await other_run.list_resources()).resources
        }
        with pytest.raises(McpError):
            await other_run.read_resource(saved["selection_ref"])
        catalog = await other_run.call_tool("fetch", {"id": "catalog:runs"})
        assert not catalog.isError and dataset["run_id"] not in catalog.structuredContent["text"]
        foreign = saved["selection_ref"].removeprefix("cscopilot://runs/")
        assert (await other_run.call_tool("fetch", {"id": "resource:" + foreign})).isError


def test_import_select_export_and_resume_readonly_in_independent_clients(tmp_path):
    asyncio.run(_exercise(tmp_path))


def test_local_handoffs_cross_only_the_selected_records_and_keep_audits_private(
    tmp_path, monkeypatch
):
    from cs_copilot.explorer import service
    from cs_copilot.mcp.profiles import _supports_local_handoffs
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    if not _supports_local_handoffs():
        pytest.skip("Local selection handoffs require directory-relative no-follow file access")
    workspace = tmp_path / "shared"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    secret_record = "selected-record-private-to-this-page"
    with S3.scoped_session_prefix("sessions/author"):
        source = RunContext.create("mcp-session", session_state={}, session_id="author")
        dataset = service.import_dataset(
            source,
            fixture.joinpath("registry.csv").read_bytes(),
            fixture.joinpath("assays.csv").read_bytes().replace(b"r01", secret_record.encode()),
            fixture.joinpath("structures.sdf").read_bytes(),
        )
        mapped = service.open_map(source, dataset["dataset_ref"])
        saved = service.save_selection(source, mapped["map_ref"], compounds=["A"])
        source.complete()
        source_artifacts = set(source.run.artifacts)
        source_working_set = source.run.working_set

    async def exercise():
        ref = saved["selection_ref"]
        async with _client(
            tmp_path, "explorer", source.layout.run_id, session_id="author", handoffs=True
        ) as writer:
            tools = {t.name: t for t in (await writer.list_tools()).tools}
            share_tool = tools["explorer_share_selection"]
            assert share_tool.annotations.idempotentHint and not share_tool.annotations.readOnlyHint
            assert set(share_tool.inputSchema["properties"]) == {"selection_ref"}
            share = (await _call(writer, "share_selection", selection_ref=ref))["data"]
            repeated = (await _call(writer, "share_selection", selection_ref=ref))["data"]
            assert repeated == share
        handle = share["handoff_ref"]
        async with _client(
            tmp_path, "explorer-readonly", session_id="recipient", handoffs=True, compatibility=True
        ) as reader:
            tools = {t.name: t for t in (await reader.list_tools()).tools}
            assert "explorer_share_selection" not in tools
            opened = tools["explorer_open_handoff"]
            assert opened.annotations.readOnlyHint and not opened.annotations.openWorldHint
            assert set(opened.inputSchema["properties"]) == {"handoff_ref", "cursor", "limit"}
            page = (await _call(reader, "open_handoff", handoff_ref=handle))["data"]
            assert (
                page["selection_ref"] == ref
                and page["membership_sha256"] == saved["membership_sha256"]
            )
            assert secret_record in {row["observation_id"] for row in page["observations"]}
            assert {c["compound_id"] for c in page["compounds"]} == {"A"}
            assert "map_summary" not in page
            results = (await reader.call_tool("search", {"query": handle})).structuredContent[
                "results"
            ]
            assert all(
                handle not in str(item) and source.layout.run_id not in str(item)
                for item in results
            )
            assert (await reader.call_tool("fetch", {"id": handle})).isError
            with pytest.raises(McpError):
                await reader.read_resource(ref)
            with pytest.raises(McpError):
                await reader.read_resource(handle)
            await _call(reader, "get_selection", success=False, selection_ref=ref)
            await _call(reader, "open_handoff", success=False, handoff_ref="missing")
        return handle

    handle = asyncio.run(exercise())
    with S3.scoped_session_prefix("sessions/author"):
        after = RunContext.load(source.layout.run_id, session_id="author").run
    assert after.status.value == "completed" and set(after.artifacts) == source_artifacts
    assert after.working_set == source_working_set
    # Event resources (also available via search/fetch) may retain outcome and
    # timing, but never the bearer or the covered source measurements.
    recipient = workspace / "sessions" / "recipient"
    events = list(recipient.rglob("*.jsonl"))
    assert events
    for path in recipient.rglob("*"):
        if path.is_file():
            body = path.read_bytes()
            assert handle.removeprefix("cscopilot://handoffs/").encode() not in body
            assert secret_record.encode() not in body
