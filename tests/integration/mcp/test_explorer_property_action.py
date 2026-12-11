"""Run the installed property provider through MCP, then reopen the same analysis through Agno."""

import asyncio
import os
import runpy
from importlib.resources import files
from pathlib import Path

import pytest
from test_explorer_tools import _call, _client

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("CHEMSPACE_TEST_MEDCHAIMIST"),
        reason="Set CHEMSPACE_TEST_MEDCHAIMIST to the installed MedChAImist CLI",
    ),
]


def test_property_action_is_accepted_replayed_and_readable_by_agno(tmp_path, monkeypatch):
    from cs_copilot.explorer.analysis import properties_slot
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "workspace"
    session = "explorer-test"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    provider = os.environ["CHEMSPACE_TEST_MEDCHAIMIST"]
    monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", provider)
    with S3.scoped_session_prefix(f"sessions/{session}"):
        run = RunContext.create("mcp-session", session_id=session)
        fixture = files("cs_copilot.examples").joinpath("explorer_v1")
        data = import_dataset(
            run,
            *(
                fixture.joinpath(f).read_bytes()
                for f in ("registry.csv", "assays.csv", "structures.sdf")
            ),
        )
        mapped = open_map(run, data["dataset_ref"])
        saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
        other = save_selection(run, mapped["map_ref"], nodes=["N3"])
    run_id, selection = saved["run_id"], saved["selection_ref"]
    arguments = {"selection_ref": selection, "idempotency_key": "n7-properties-run"}
    explore = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "examples/agno/explorer.py")
    )["explore"]

    async def exercise():
        async with _client(tmp_path, "explorer", run_id) as writer:
            tool = next(
                t
                for t in (await writer.list_tools()).tools
                if t.name == "explorer_analyze_properties"
            )
            assert set(tool.inputSchema["properties"]) == set(arguments)
            envelope = await _call(writer, "analyze_properties", **arguments)
            result = envelope["data"]
            assert result["analysis_ref"].rsplit("/", 1)[1] in envelope["artifact_ids"]
            assert result["membership_sha256"] == saved["membership_sha256"]
        monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", str(tmp_path / "uninstalled"))
        async with _client(tmp_path, "explorer", run_id) as restarted:
            replay = await _call(restarted, "analyze_properties", **arguments)
            assert replay["metrics"]["cached"] and replay["data"] == result
        async with _client(tmp_path, "explorer-readonly", run_id) as readonly:
            assert (await readonly.call_tool("explorer_analyze_properties", arguments)).isError
            current = (
                await _call(readonly, "get_selection", selection_ref=selection, cursor=1, limit=1)
            )["data"]
            assert current["analysis_ref"] == result["analysis_ref"]
            assert current["properties"]["records"] == result["properties"]["records"][1:2]
            assert current["observations"][0]["relation"] == "<"
        # The native Agno toolkit can both initiate a calculation and read it back independently.
        monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", provider)
        native = await explore(
            workspace, session, run_id=run_id, selection_ref=selection, analyze=True
        )
        assert native["analysis_ref"] == result["analysis_ref"]
        monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", str(tmp_path / "uninstalled"))
        pinned = await explore(
            workspace,
            session,
            run_id=run_id,
            selection_ref=selection,
            analysis_ref=result["analysis_ref"],
        )
        assert pinned["properties"]["records"] == result["properties"]["records"]
        assert [r["compound_id"] for r in pinned["properties"]["records"]] == ["A", "B"]
        assert [r["mw"] for r in pinned["properties"]["records"]] == pytest.approx(
            [90.08, 90.08], abs=0.06
        )
        return result

    result = asyncio.run(exercise())
    with S3.scoped_session_prefix(f"sessions/{session}"):
        current = run.refresh().working_set["current"]
        assert current["selection"] == other["selection_ref"]
        assert current[properties_slot(selection)] == result["analysis_ref"]
