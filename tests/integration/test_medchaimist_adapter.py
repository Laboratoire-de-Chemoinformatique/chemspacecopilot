"""Exercise MedChAImist's public transport dependency against a real Explorer server."""

import asyncio
import os
from collections import Counter

import pytest

from .test_medchaimist_handoff import config


def test_adapter_reopens_gtm_selection(tmp_path):
    server = os.getenv("CHEMSPACE_TEST_MCP_SERVER")
    if not server:
        pytest.skip("Set CHEMSPACE_TEST_MCP_SERVER to the installed Explorer executable")
    asyncio.run(_roundtrip(tmp_path, server))


async def _roundtrip(workspace, server):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    name = "chemspace-explorer"

    def connection(*scope, profile):
        # Agent routing belongs to the host, not the stdio transport.
        spec = config(workspace, *scope, server, "--profile", profile, "--local-handoffs")[name]
        assert spec.pop("agents") == ["chemist"]
        return MultiServerMCPClient({name: spec})

    async def call(session, tool, **args):
        result = await session.call_tool("explorer_" + tool, args)
        assert not result.isError, result.content
        assert result.structuredContent["status"] == "success", result.structuredContent
        return result.structuredContent["data"]

    writer = connection(None, None, profile="explorer")
    async with writer.session(name) as session:
        preview = await call(session, "preview_import", example="gtm-v1")
        dataset = await call(
            session,
            "import_dataset",
            example="gtm-v1",
            expected_preview_sha256=preview["preview_sha256"],
        )
        mapped = await call(session, "open_map", dataset_ref=dataset["dataset_ref"])
        assert mapped["method"]["name"] == "fitted-gtm/v1"
        saved = await call(session, "save_selection", map_ref=mapped["map_ref"], nodes=["N6"])

    reader = connection(saved["session_id"], saved["run_id"], profile="explorer-readonly")
    async with reader.session(name) as session:
        assert "explorer_save_selection" not in {
            tool.name for tool in (await session.list_tools()).tools
        }
        page = await call(session, "get_selection", selection_ref=saved["selection_ref"])
    assert page["membership_sha256"] == saved["membership_sha256"]
    assert Counter(row["batch_id"] for row in page["compounds"]) == {"ChEMBL37": 23, "NCI": 8}
    assert len(page["observations"]) == 24
    assert all(row["batch_id"] == "ChEMBL37" for row in page["observations"])
