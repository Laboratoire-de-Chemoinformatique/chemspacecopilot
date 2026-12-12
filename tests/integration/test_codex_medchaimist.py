"""Installed Codex and MedChAImist clients call ChemSpace across isolated project directories."""

import asyncio
import base64
import itertools
import json
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path

import pytest

from .test_medchaimist_handoff import verify_native_readback

REPO = Path(__file__).resolve().parents[2]
PLUGIN = "chemspace-copilot@personal"
EXPLORER_TOOLS = {
    "explorer_preview_import",
    "explorer_import_dataset",
    "explorer_open_map",
    "explorer_inspect_view",
    "explorer_save_selection",
    "explorer_get_selection",
    "explorer_compare_selections",
    "explorer_export_selection",
    "search",
    "fetch",
}


def _offline_sandbox(tmp_path):
    if os.getenv("CHEMSPACE_TEST_BWRAP") != "1":
        return []
    bwrap = shutil.which("bwrap")
    if sys.platform != "linux" or not bwrap:
        pytest.skip("Offline installed-client check requires Linux and bubblewrap (bwrap)")
    command = [
        bwrap,
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind",
        "/",
        "/",
        "--dev-bind",
        "/dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        str(tmp_path),
        str(tmp_path),
        "--",
    ]
    probe = subprocess.run([*command, "true"], capture_output=True, text=True, timeout=10)
    if probe.returncode:
        pytest.skip(f"Cannot create an offline bubblewrap namespace: {probe.stderr.strip()}")
    return command


class _CodexRpc:
    """Serial JSONL requests, with notifications interleaved on app-server stdout."""

    def __init__(self, process):
        self.process = process
        self.ids = itertools.count(1)

    async def send(self, message):
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        await self.process.stdin.drain()

    async def call(self, method, **params):
        request_id = next(self.ids)
        await self.send({"id": request_id, "method": method, "params": params})
        try:
            async with asyncio.timeout(60):
                while line := await self.process.stdout.readline():
                    reply = json.loads(line)
                    if reply.get("id") == request_id:
                        assert "error" not in reply, f"{method}: {reply.get('error')}"
                        return reply["result"]
        except TimeoutError:
            pytest.fail(f"Codex app-server timed out during {method}")
        pytest.fail(f"Codex app-server closed stdout during {method}")


@asynccontextmanager
async def codex_tools(
    command, project, env, *, plugin_id=PLUGIN, expected_tools=EXPLORER_TOOLS, other_than_run=None
):
    with (project / "app-server.stderr").open("w") as log:
        process = await asyncio.create_subprocess_exec(
            *command,
            "app-server",
            "--listen",
            "stdio://",
            cwd=project,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=log,
            limit=4 * 1024 * 1024,
        )
        try:
            rpc = _CodexRpc(process)
            await rpc.call(
                "initialize",
                clientInfo={"name": "chemspace_handoff", "version": "1"},
                capabilities={"experimentalApi": True},
            )
            await rpc.send({"method": "initialized", "params": {}})
            thread = await rpc.call("thread/start", cwd=str(project), ephemeral=True)
            thread_id = thread["thread"]["id"]
            status = await rpc.call("mcpServerStatus/list", threadId=thread_id, limit=50)
            servers = [s for s in status["data"] if s.get("pluginId") == plugin_id]
            assert len(servers) == 1, [(s["name"], s.get("runtimeStatus")) for s in status["data"]]
            [server] = servers
            assert set(server["tools"]) == expected_tools
            if other_than_run is not None:
                [manifest_uri] = [
                    item["uri"]
                    for item in server["resources"]
                    if item["uri"].startswith("cscopilot://runs/")
                    and item["uri"].endswith("/manifest.json")
                ]
                assert manifest_uri != f"cscopilot://runs/{other_than_run}/manifest.json"

            async def invoke(tool, *, expect_structured=False, return_content=False, **arguments):
                reply = await rpc.call(
                    "mcpServer/tool/call",
                    threadId=thread_id,
                    server=server["name"],
                    tool=tool,
                    arguments=arguments,
                )
                assert not reply.get("isError"), reply["content"]
                if expect_structured:
                    assert isinstance(reply.get("structuredContent"), dict), list(reply)
                envelope = reply.get("structuredContent") or json.loads(reply["content"][0]["text"])
                assert envelope["status"] == "success", envelope.get("error")
                if return_content:
                    return envelope["data"], reply["content"]
                return envelope["data"]

            async def read_resource(uri):
                if other_than_run is not None:
                    assert not uri.startswith(f"cscopilot://runs/{other_than_run}/")
                result = await rpc.call(
                    "mcpServer/resource/read",
                    threadId=thread_id,
                    server=server["name"],
                    uri=uri,
                )
                [content] = result["contents"]
                assert content["uri"] == uri
                if "text" in content:
                    return content["text"].encode("utf-8")
                return base64.b64decode(content["blob"], validate=True)

            yield invoke, read_resource
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    process.kill()
                    await process.wait()


async def _save_n7(command, project, env):
    async with codex_tools(command, project, env) as (invoke, _):
        source = files("cs_copilot.examples").joinpath("explorer_v1")
        inputs = {
            filename.replace(".", "_"): {"text": source.joinpath(filename).read_text()}
            for filename in ("registry.csv", "assays.csv", "structures.sdf")
        }
        dataset = await invoke("explorer_import_dataset", **inputs)
        mapped = await invoke("explorer_open_map", dataset_ref=dataset["dataset_ref"])
        return await invoke("explorer_save_selection", map_ref=mapped["map_ref"], nodes=["N7"])


def install_codex_plugin(tmp_path, workspace, session, run_id, sandbox):
    codex = shutil.which(os.environ["CHEMSPACE_TEST_CODEX"])
    assert codex, "CHEMSPACE_TEST_CODEX must name an installed Codex CLI with plugin support"
    project = tmp_path / "project"
    project.mkdir(parents=True)
    home, temp, profile = (tmp_path / name for name in ("home", "tmp", "codex"))
    for directory in (home, temp, profile):
        directory.mkdir()
    # Codex may warm a provider connection at startup, even without a model turn.
    (profile / "config.toml").write_text(
        'model_provider = "handoff"\n'
        "check_for_update_on_startup = false\n"
        "[analytics]\nenabled = false\n"
        "[feedback]\nenabled = false\n"
        "[model_providers.handoff]\n"
        'name = "Local test"\n'
        'base_url = "http://127.0.0.1:9/v1"\n'
        'wire_api = "responses"\n'
    )
    # Only these settings enter the native hosts. The profile contains no account credentials.
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(home),
        "TMPDIR": str(temp),
        "CODEX_HOME": str(profile),
        "CHEMSPACE_WORKSPACE": str(workspace),
        "SESSION_ID": session,
        "CS_COPILOT_RUN_ID": run_id,
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    if os.name == "nt":
        env.update(USERPROFILE=str(home), LOCALAPPDATA=str(home), TMP=str(temp), TEMP=str(temp))
        env.update({key: os.environ[key] for key in ("SystemRoot", "PATHEXT") if key in os.environ})
    command = [*sandbox, os.path.abspath(codex)]
    for install in (["plugin", "marketplace", "add", str(REPO)], ["plugin", "add", PLUGIN]):
        result = subprocess.run(
            [*command, *install], cwd=project, env=env, capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, result.stderr

    return command, project, env


@pytest.mark.skipif(
    not (os.getenv("CHEMSPACE_TEST_CODEX") and os.getenv("MEDCHAIMIST_PYTHON")),
    reason="Set CHEMSPACE_TEST_CODEX and MEDCHAIMIST_PYTHON to run the installed-client check",
)
def test_codex_plugin_selection_reopens_in_medchaimist(tmp_path, monkeypatch):
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "chemspace"
    sandbox = _offline_sandbox(tmp_path)
    session = "native-handoff"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id=session)
    command, project, env = install_codex_plugin(
        tmp_path, workspace, session, run.layout.run_id, sandbox
    )
    saved = asyncio.run(_save_n7(command, project, env))
    assert saved["session_id"] == session and saved["run_id"] == run.layout.run_id
    assert not (project / "data").exists()
    # PYTHONPATH supports a pinned upstream backend checkout in the MedChAImist interpreter.
    host_env = {**env, "PYTHONPATH": os.getenv("PYTHONPATH", "")}
    verify_native_readback(tmp_path, workspace, saved, environment=host_env, command_prefix=sandbox)
