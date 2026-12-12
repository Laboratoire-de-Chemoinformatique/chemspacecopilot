"""A same-map comparison is the same scoped, read-only operation in plain and Apps clients."""

import asyncio
import json

import pytest
from mcp.shared.exceptions import McpError
from test_explorer_app import APP_CAPABILITY, MIME, URI, connection
from test_explorer_tools import _call

from cs_copilot.examples.explorer import reference_inputs
from cs_copilot.explorer import service
from cs_copilot.explorer.handoff import share_selection
from cs_copilot.mcp.profiles import _supports_local_handoffs
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext

pytestmark = pytest.mark.live
TOOL = "explorer_compare_selections"


def test_compare_negotiation_and_readonly_run_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("USE_S3", "false")
    with S3.scoped_session_prefix("sessions/compare"):
        run = RunContext.create("mcp-session", session_id="compare")
        registry, assays, sdf = reference_inputs()
        dataset = service.import_dataset(run, registry, assays, sdf)
        mapped = service.open_map(run, dataset["dataset_ref"])
        left = service.save_selection(run, mapped["map_ref"], compounds=["A", "B"])
        right = service.save_selection(run, mapped["map_ref"], compounds=["B", "C"])
        changed = service.import_dataset(run, registry, assays.replace(b"20,nM", b"21,nM"), sdf)
        second = service.open_map(run, changed["dataset_ref"])
        other = service.save_selection(run, second["map_ref"], compounds=["A"])
        handoff = (
            share_selection(run, right["selection_ref"])["handoff_ref"]
            if _supports_local_handoffs()
            else None
        )

    async def compare():
        manifest_ref = f"cscopilot://runs/{left['run_id']}/manifest.json"
        response_data = None
        for extension in (None, APP_CAPABILITY):
            # The read-only profile remains read-only even when it negotiates a custom UI.
            async with connection(
                left, extension, *(["--local-handoffs"] if handoff else [])
            ) as client:
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert all(t.annotations.readOnlyHint for t in tools.values())
                assert TOOL in tools and "explorer_save_selection" not in tools
                definition = tools[TOOL]
                assert (
                    definition.annotations.idempotentHint
                    and not definition.annotations.openWorldHint
                )
                if extension:
                    assert definition.meta["ui"]["resourceUri"] == URI
                    [widget] = (await client.read_resource(URI)).contents
                    assert widget.mimeType == MIME
                else:
                    assert "ui" not in (definition.meta or {})
                    with pytest.raises(McpError):
                        await client.read_resource(URI)

                [resource] = (await client.read_resource(manifest_ref)).contents
                before = json.loads(resource.text)
                response = await client.call_tool(
                    TOOL, {"left_ref": left["selection_ref"], "right_ref": right["selection_ref"]}
                )
                assert not response.isError and response.structuredContent["status"] == "success"
                assert response.structuredContent["artifact_ids"] == []
                data = response.structuredContent["data"]
                assert json.loads(response.content[0].text)["data"] == data
                assert (
                    data["dataset_ref"] == dataset["dataset_ref"]
                    and data["map_ref"] == mapped["map_ref"]
                )
                for side, selection in (("left", left), ("right", right)):
                    assert data[f"{side}_ref"] == selection["selection_ref"]
                    assert data[f"{side}_membership_sha256"] == selection["membership_sha256"]
                if response_data is None:
                    response_data = data
                else:
                    assert data == response_data
                assert {k: v["preview"] for k, v in data["source_compounds"].items()} == {
                    "left_only": ["A"],
                    "both": ["B"],
                    "right_only": ["C"],
                }
                assert data["structure_records"]["both"]["preview"] == [["B", "B1"]]
                assert data["observations"]["both"]["preview"] == ["r03"]
                assert data["observations"]["left_only"]["preview"] == ["r01", "r02"]
                assert data["observations"]["right_only"]["preview"] == ["r04"]
                by_node = {cell["node"]: cell for cell in data["comparison_map"]["cells"]}
                fields = (
                    "x",
                    "y",
                    "left_compounds",
                    "right_compounds",
                    "both_compounds",
                    "total_compounds",
                )
                assert tuple(by_node["N7"][key] for key in fields) == (1, 2, 2, 1, 1, 2)
                assert (
                    by_node["N3"]["right_compounds"] == 1 and by_node["N3"]["left_compounds"] == 0
                )
                assert data["comparison_map"]["cell_preview"]["complete"]
                assert data["comparison_map"]["scale_max"] == 2

                await _call(
                    client,
                    "compare_selections",
                    left_ref=left["selection_ref"],
                    right_ref=other["selection_ref"],
                    success=False,
                )
                if handoff:
                    await _call(
                        client,
                        "compare_selections",
                        left_ref=handoff,
                        right_ref=right["selection_ref"],
                        success=False,
                    )
                assert (
                    await client.call_tool(
                        "explorer_save_selection", {"map_ref": mapped["map_ref"]}
                    )
                ).isError
                [resource] = (await client.read_resource(manifest_ref)).contents
                after = json.loads(resource.text)
                assert (
                    after["artifacts"] == before["artifacts"]
                    and after["working_set"] == before["working_set"]
                )

    asyncio.run(compare())
    if handoff:
        events = list((tmp_path / "workspace").rglob("*.jsonl"))
        token = handoff.rsplit("/", 1)[1]
        assert events and all(token not in event.read_text() for event in events)
