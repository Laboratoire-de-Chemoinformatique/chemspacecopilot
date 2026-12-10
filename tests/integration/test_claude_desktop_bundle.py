"""Verify the generated development bundle via its manifest and the official MCP client."""

import asyncio
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_TOOLS = {
    "explorer_inspect_view",
    "explorer_get_selection",
    "explorer_compare_selections",
}


def build(tmp_path, name="ChemSpace Explorer"):
    bundle = tmp_path / f"{name}.mcpb"
    subprocess.run(
        [sys.executable, ROOT / "scripts/build_claude_desktop.py", bundle],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    return bundle


def test_bundle_is_reproducible_and_contains_only_declared_files(tmp_path):
    bundle = build(tmp_path)
    assert bundle.read_bytes() == build(tmp_path, "second").read_bytes()
    with ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert sorted(archive.namelist()) == ["manifest.json", manifest["server"]["entry_point"]]
        assert manifest["manifest_version"] == "0.3"
        assert {tool["name"] for tool in manifest["tools"]} == EXPECTED_TOOLS


@pytest.fixture
def saved_selection(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "private workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    with S3.scoped_session_prefix("sessions/lab"):
        run = RunContext.create("mcp-session", session_id="lab")
        fixture = files("cs_copilot.examples").joinpath("explorer_v1")
        dataset = import_dataset(
            run,
            *(
                fixture.joinpath(n).read_bytes()
                for n in ("registry.csv", "assays.csv", "structures.sdf")
            ),
        )
        mapped = open_map(run, dataset["dataset_ref"])
        saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
    return workspace, saved


@pytest.fixture
def desktop_config(tmp_path, saved_selection):
    if not shutil.which("node"):
        pytest.skip("This MCPB uses the Node runtime supplied by Claude Desktop")
    workspace, saved = saved_selection
    server = Path(sys.executable).parent / "cscopilot-mcp"
    assert server.is_file(), "Install the MCP extra in the test environment"
    installed = tmp_path / "unpacked extension"
    with ZipFile(build(tmp_path)) as archive:
        archive.extractall(installed)
    manifest = json.loads((installed / "manifest.json").read_bytes())
    config = manifest["server"]["mcp_config"]
    values = {
        "server_path": str(server),
        "workspace": str(workspace),
        "session_id": saved["session_id"],
        "run_id": saved["run_id"],
    }
    assert set(values) == set(manifest["user_config"])
    substitutions = {"${user_config." + key + "}": value for key, value in values.items()}
    args = [arg.replace("${__dirname}", str(installed)) for arg in config["args"]]
    env = {key: substitutions[value] for key, value in config["env"].items()}
    return config["command"], args, env, saved


@pytest.mark.live
def test_unpacked_manifest_reopens_original_selection_after_restart(desktop_config):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command, args, env, saved = desktop_config
    parameters = StdioServerParameters(command=command, args=args, env=env)

    async def reopen():
        async with (
            stdio_client(parameters) as (read, write),
            ClientSession(read, write) as client,
        ):
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == EXPECTED_TOOLS
            assert all(tool.annotations.readOnlyHint for tool in tools)
            response = await client.call_tool(
                "explorer_get_selection", {"selection_ref": saved["selection_ref"]}
            )
            assert not response.isError, response.content
            payload = response.structuredContent
            assert payload["status"] == "success", payload
            page = payload["data"]
            assert page["membership_sha256"] == saved["membership_sha256"]
            assert [r["compound_id"] for r in page["compounds"]] == ["A", "B"]
            assert [(r["observation_id"], r["relation"]) for r in page["observations"]] == [
                ("r01", "="),
                ("r02", "<"),
                ("r03", "="),
            ]

    for _ in range(2):
        asyncio.run(asyncio.wait_for(reopen(), timeout=45))


@pytest.mark.live
def test_unpacked_launcher_rejects_missing_run(desktop_config, tmp_path):
    command, args, env, _ = desktop_config
    failed = subprocess.run(
        [command, *args],
        env={**os.environ, **env, "CHEMSPACE_DESKTOP_RUN": "missing-run"},
        cwd=tmp_path,
        input="",
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert failed.returncode != 0
    assert failed.stdout == ""
    assert "no saved ledger" in failed.stderr


def private_command(workspace, saved, *extra):
    return [
        sys.executable,
        ROOT / "examples/desktop/serve_private.py",
        "--workspace",
        workspace,
        "--session-id",
        saved["session_id"],
        "--run-id",
        saved["run_id"],
        "--external-url",
        "https://mcp.example.test/mcp",
        *extra,
    ]


def test_private_server_requires_upstream_authentication(tmp_path):
    result = subprocess.run(
        private_command(tmp_path, {"session_id": "lab", "run_id": "saved"}),
        env={**os.environ, "CS_COPILOT_MCP_AUTH_TOKEN": ""},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode != 0
    assert "Set CS_COPILOT_MCP_AUTH_TOKEN" in result.stderr


@pytest.mark.live
def test_private_http_reads_a_saved_selection_with_the_gateway_bearer(tmp_path, saved_selection):
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    workspace, saved = saved_selection
    token = secrets.token_urlsafe(32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/mcp"

    async def read_selection():
        async with httpx.AsyncClient(headers={"Host": "mcp.example.test"}, trust_env=False) as http:
            for _ in range(80):
                try:
                    anonymous = await http.post(url)
                    break
                except httpx.ConnectError:
                    if server.poll() is not None:
                        pytest.fail("The private upstream exited during startup")
                    await asyncio.sleep(0.2)
            else:
                pytest.fail("The private upstream did not start")
            assert anonymous.status_code == 401
            http.headers["Authorization"] = f"Bearer {token}"
            async with (
                streamable_http_client(url, http_client=http) as (read, write, _),
                ClientSession(read, write) as client,
            ):
                await client.initialize()
                tools = (await client.list_tools()).tools
                assert {tool.name for tool in tools} == EXPECTED_TOOLS
                answer = await client.call_tool(
                    "explorer_get_selection", {"selection_ref": saved["selection_ref"]}
                )
                assert answer.structuredContent["status"] == "success", answer.content
                assert (
                    answer.structuredContent["data"]["membership_sha256"]
                    == saved["membership_sha256"]
                )

    with subprocess.Popen(
        private_command(workspace, saved, "--port", str(port)),
        cwd=tmp_path,
        env={**os.environ, "CS_COPILOT_MCP_AUTH_TOKEN": token},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as server:
        try:
            asyncio.run(asyncio.wait_for(read_selection(), timeout=45))
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
