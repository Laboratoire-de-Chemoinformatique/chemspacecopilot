"""Replaying a picture-bearing MCP read must neither rewrite a saved receipt nor mix selections."""

import asyncio
import base64
import json

import pytest

pytest.importorskip("mcp")
import test_explorer_app as explorer_app

pytestmark = pytest.mark.live
saved = explorer_app.saved


def test_picture_read_cache_preserves_images_and_preexisting_save_receipt(saved, tmp_path):
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.workflows import RunContext

    async def exercise():
        async with explorer_app.connection(saved, None, profile="explorer") as writer:
            other = await writer.call_tool(
                "explorer_save_selection",
                {"map_ref": saved["map_ref"], "nodes": ["N3"], "idempotency_key": "keep-this-save"},
            )
        assert not other.isError
        other_ref = other.structuredContent["data"]["selection_ref"]

        run = RunContext.load(saved["run_id"], session_id=saved["session_id"])
        store = ExplorerStore(run)
        [receipt] = [
            event.payload["operation_receipt"]
            for event in run.events
            if event.payload.get("stage") == "result_accepted"
            and event.payload.get("operation_receipt")
        ]
        original = store.read(receipt["response_ref"])
        assert "depictions" not in json.loads(original)["data"]
        artifact_ids = set(run.run.artifacts)
        args = {
            "selection_ref": saved["selection_ref"],
            "include_depictions": True,
            "idempotency_key": "inspect-stereo-pair",
        }
        async with explorer_app.connection(saved, None) as reader:
            first = await reader.call_tool("explorer_get_selection", args)
            replay = await reader.call_tool("explorer_get_selection", args)
            assert replay.structuredContent["metrics"]["cached"]
            assert first.structuredContent["data"] == replay.structuredContent["data"]
            assert [block.type for block in first.content] == ["text", "image", "image"]
            assert first.content[1:] == replay.content[1:]
            conflict = await reader.call_tool(
                "explorer_get_selection", {**args, "selection_ref": other_ref}
            )
            assert conflict.structuredContent["error"]["code"] == "invalid_input"
            assert [block.type for block in conflict.content] == ["text"]

        run.refresh()
        assert set(run.run.artifacts) == artifact_ids
        assert store.read(receipt["response_ref"]) == original
        audit = b"".join(
            path.read_bytes() for path in (tmp_path / "workspace").rglob("events/*.jsonl")
        )
        for block in first.content[1:]:
            assert block.data.encode("ascii") not in audit
            assert base64.b64decode(block.data, validate=True) not in audit

    asyncio.run(exercise())
