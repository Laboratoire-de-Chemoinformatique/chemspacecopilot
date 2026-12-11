"""Integration smoke: serve cs_copilot MCP over streamable HTTP.

Marked ``live`` because it spawns a subprocess and opens a localhost port.
Run with::

    uv run --extra mcp pytest tests/integration/mcp/test_streamable_http_smoke.py -m live
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import streamable_http_client  # noqa: E402

pytestmark = pytest.mark.live


ROOT = Path(__file__).resolve().parents[3]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _terminate_process(proc: asyncio.subprocess.Process) -> tuple[str, str]:
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5)
        except asyncio.TimeoutError:  # pragma: no cover - defensive cleanup
            proc.kill()
            await proc.wait()
    stdout, stderr = await proc.communicate()
    return stdout.decode(errors="replace"), stderr.decode(errors="replace")


async def _assert_remote_capabilities(url: str, proc: asyncio.subprocess.Process) -> None:
    last_error: Exception | None = None
    # The full profile imports its scientific toolkits on a cold server start.
    deadline = asyncio.get_running_loop().time() + 60
    while asyncio.get_running_loop().time() < deadline:
        if proc.returncode is not None:
            raise AssertionError(f"MCP server exited early with code {proc.returncode}")
        try:
            async with streamable_http_client(url) as (read, write, get_session_id):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    tools_by_name = {tool.name: tool for tool in tools.tools}
                    tool_names = set(tools_by_name)
                    assert "search" in tool_names
                    assert "fetch" in tool_names
                    assert "mcp_bootstrap" in tool_names
                    assert tools_by_name["search"].annotations.readOnlyHint is True
                    assert tools_by_name["fetch"].annotations.readOnlyHint is True
                    assert tools_by_name["mcp_bootstrap"].annotations.readOnlyHint is True
                    assert tools_by_name["chembl_fetch_compounds"].annotations.readOnlyHint is False

                    search_result = await session.call_tool(
                        "search",
                        {"query": "chembl fetch compounds"},
                    )
                    assert search_result.structuredContent
                    results = search_result.structuredContent["results"]
                    assert results

                    fetch_result = await session.call_tool(
                        "fetch",
                        {"id": results[0]["id"]},
                    )
                    assert fetch_result.structuredContent
                    assert fetch_result.structuredContent["id"] == results[0]["id"]
                    assert fetch_result.content

                    workflow_result = await session.call_tool(
                        "fetch",
                        {"id": "prompt:cs_copilot_mcp_workflow"},
                    )
                    workflow_payload = workflow_result.structuredContent
                    assert workflow_payload
                    assert workflow_payload["id"] == "prompt:cs_copilot_mcp_workflow"
                    assert "external MCP reasoner" in workflow_payload["text"]
                    assert get_session_id()
                    return
        except Exception as exc:  # noqa: BLE001 - retry until server is ready
            last_error = exc
            await asyncio.sleep(0.25)
    raise AssertionError(f"Timed out connecting to {url}: {last_error}") from last_error


async def _run_streamable_http_smoke(tmp_path: Path) -> None:
    port = _free_port()
    env = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        "USE_S3": "false",
        "AGNO_TELEMETRY": "false",
    }
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "cs_copilot.mcp",
        "--transport",
        "streamable-http",
        "--session-id",
        "http-smoke",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "error",
        cwd=tmp_path,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        await _assert_remote_capabilities(f"http://127.0.0.1:{port}/mcp", proc)
    finally:
        stdout, stderr = await _terminate_process(proc)
        if proc.returncode not in (0, -15):
            raise AssertionError(
                f"MCP server exited with {proc.returncode}\n"
                f"stdout:\n{stdout}\n"
                f"stderr:\n{stderr}"
            )


def test_streamable_http_search_fetch(tmp_path: Path):
    asyncio.run(_run_streamable_http_smoke(tmp_path))


async def _check_readonly_auth(tmp_path: Path, selection: dict, other_run: str) -> None:
    import httpx
    from mcp.shared.exceptions import McpError

    selected_run = selection["run_id"]
    token = secrets.token_urlsafe(32)
    port = _free_port()
    url = f"http://127.0.0.1:{port}/mcp"
    # Release checks can launch the separately installed standalone server.
    executable = os.getenv("CHEMSPACE_TEST_MCP_SERVER")
    command = [executable] if executable else [sys.executable, "-m", "cs_copilot.mcp"]
    proc = await asyncio.create_subprocess_exec(
        *command,
        "--transport",
        "streamable-http",
        "--port",
        str(port),
        "--profile",
        "explorer-readonly",
        "--llm-policy",
        "disabled",
        "--session-id",
        "readonly",
        "--run-id",
        selected_run,
        cwd=tmp_path,
        env={**os.environ, "CS_COPILOT_MCP_AUTH_TOKEN": token},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with httpx.AsyncClient() as client:
            for _ in range(40):
                try:
                    status = (await client.post(url)).status_code
                    break
                except httpx.ConnectError as exc:
                    if proc.returncode is not None:
                        raise AssertionError("MCP server exited during startup") from exc
                    await asyncio.sleep(0.25)
            else:
                pytest.fail("MCP HTTP server did not start")
            assert status == 401
            for auth in ("Bearer incorrect", "Basic dGVzdDp0ZXN0"):
                assert (await client.post(url, headers={"Authorization": auth})).status_code == 401

        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as client:
            async with (
                streamable_http_client(url, http_client=client) as (read, write, _),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert {tool.name for tool in tools} == {
                    "explorer_inspect_view",
                    "explorer_get_selection",
                    "explorer_compare_selections",
                    "search",
                    "fetch",
                }
                assert all(tool.annotations.readOnlyHint for tool in tools)
                result = await session.call_tool(
                    "explorer_get_selection", {"selection_ref": selection["selection_ref"]}
                )
                assert not result.isError and result.structuredContent["status"] == "success"
                reopened = result.structuredContent["data"]
                assert reopened["membership_sha256"] == selection["membership_sha256"]
                assert [(r["compound_id"], r["batch_id"]) for r in reopened["compounds"]] == [
                    ("A", "A1"),
                    ("B", "B1"),
                ]
                assert [
                    (r["observation_id"], r["relation"], r["value"], r["unit"])
                    for r in reopened["observations"]
                ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
                own = f"cscopilot://runs/{selected_run}/manifest.json"
                foreign = f"cscopilot://runs/{other_run}/manifest.json"
                uris = {str(item.uri) for item in (await session.list_resources()).resources}
                assert own in uris and foreign not in uris
                [manifest] = (await session.read_resource(own)).contents
                assert json.loads(manifest.text)["run_id"] == selected_run
                with pytest.raises(McpError):
                    await session.read_resource(foreign)
                assert (await session.call_tool("explorer_import_dataset", {})).isError
    finally:
        await _terminate_process(proc)


def test_readonly_http_profile_authenticates_and_limits_reads_to_bound_run(tmp_path, monkeypatch):
    from cs_copilot.explorer import service
    from cs_copilot.explorer.cli import _reference_inputs
    from cs_copilot.workflows import RunContext

    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    for variable in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    selected, other = [RunContext.create("mcp-session", session_id="readonly") for _ in range(2)]
    source = service.import_dataset(selected, *_reference_inputs())
    mapped = service.open_map(selected, source["dataset_ref"])
    selection = service.save_selection(selected, mapped["map_ref"], nodes=["N7"])
    asyncio.run(_check_readonly_auth(tmp_path, selection, other.layout.run_id))
