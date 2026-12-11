"""Check a standalone installation with or without the optional shared MCP server."""

import argparse
import asyncio
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

READS = {"explorer_inspect_view", "explorer_get_selection", "explorer_compare_selections"}
WRITES = {
    "explorer_import_dataset",
    "explorer_open_map",
    "explorer_save_selection",
    "explorer_export_selection",
}
COMPATIBILITY = {"search", "fetch"}
MIME = "text/html;profile=mcp-app"


@asynccontextmanager
async def connect(command, directory, home, *args, workspace_env=None):
    from mcp import ClientSession, StdioServerParameters, types
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=command,
        cwd=directory,
        args=["--session-id", "smoke", *args],
        env={
            "HOME": str(home),
            "USERPROFILE": str(home),
            "USE_S3": "false",
            "AGNO_TELEMETRY": "false",
            **({"CHEMSPACE_WORKSPACE": str(workspace_env)} if workspace_env is not None else {}),
        },
    )
    async with stdio_client(server) as (r, w), ClientSession(r, w) as client:
        # Negotiate MCP Apps as an actual host would, alongside the regular tools.
        await client.send_request(
            types.ClientRequest(
                types.InitializeRequest(
                    params=types.InitializeRequestParams(
                        protocolVersion=types.LATEST_PROTOCOL_VERSION,
                        clientInfo=types.Implementation(name="standalone-wheel-smoke", version="1"),
                        capabilities=types.ClientCapabilities(
                            extensions={"io.modelcontextprotocol/ui": {"mimeTypes": [MIME]}}
                        ),
                    )
                )
            ),
            types.InitializeResult,
        )
        await client.send_notification(types.ClientNotification(types.InitializedNotification()))
        yield client


async def call(client, name, **args):
    result = await client.call_tool(name, args)
    assert not result.isError and result.structuredContent["status"] == "success", result.content
    return result.structuredContent["data"]


async def roundtrip(command, root):
    home = root / "home"
    home.mkdir()
    workspace = home / ".local/share/chemspace-copilot"
    writer_dir, reader_dir = root / "writer", root / "reader"
    writer_dir.mkdir()
    reader_dir.mkdir()
    fixture = files("chemspace_explorer").joinpath("_runtime/cs_copilot/examples/explorer_v1")
    sources = {
        name.replace(".", "_"): {"text": fixture.joinpath(name).read_text(encoding="utf-8")}
        for name in ("registry.csv", "assays.csv", "structures.sdf")
    }
    async with connect(command, writer_dir, home) as writer:
        assert {t.name for t in (await writer.list_tools()).tools} == READS | WRITES | COMPATIBILITY
        dataset = await call(writer, "explorer_import_dataset", **sources)
        mapped = await call(writer, "explorer_open_map", dataset_ref=dataset["dataset_ref"])
        saved = await call(
            writer,
            "explorer_save_selection",
            map_ref=mapped["map_ref"],
            nodes=["N7"],
            idempotency_key="reference",
        )
        exported = await call(
            writer, "explorer_export_selection", selection_ref=saved["selection_ref"]
        )
        assert exported["sdf_ref"] and exported["csv_ref"]
    async with connect(
        command,
        reader_dir,
        home,
        "--profile=explorer-readonly",
        "--run-id",
        saved["run_id"],
        "--default-workspace",
        str(root / "unused"),
        workspace_env=workspace,
    ) as reader:
        inventory = {t.name: t for t in (await reader.list_tools()).tools}
        assert set(inventory) == READS | COMPATIBILITY
        assert all(t.annotations.readOnlyHint for t in inventory.values())
        ref = saved["selection_ref"]
        answer = await call(reader, "explorer_get_selection", selection_ref=ref)
        assert answer["membership_sha256"] == saved["membership_sha256"]
        assert [r["observation_id"] for r in answer["observations"]] == ["r01", "r02", "r03"]
        assert (await reader.call_tool("explorer_import_dataset", {})).isError
        ui = inventory["explorer_get_selection"].meta["ui"]["resourceUri"]
        [html] = (await reader.read_resource(ui)).contents
        assert html.mimeType == MIME and "<!doctype html" in html.text.lower()
        search = await reader.call_tool("search", {"query": "selection"})
        assert not search.isError and search.structuredContent["results"]
        for identifier in (
            "prompt:cs_copilot_mcp_workflow",
            "prompt:handling_new_files",
            "prompt:chembl_retrieval_judge",
        ):
            doc = await reader.call_tool("fetch", {"id": identifier})
            assert not doc.isError and doc.structuredContent["text"], doc.content
        assert not (await reader.list_prompts()).prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="chemspace-explorer-mcp")
    parser.add_argument(
        "--without-sdk",
        action="store_true",
        help="Verify the guidance in a base-only installation.",
    )
    args = parser.parse_args()
    for name in ("agno", "torch", "ugtm"):
        assert find_spec(name) is None, f"Use a clean standalone environment; found {name}"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        if args.without_sdk:
            assert find_spec("mcp") is None
            result = subprocess.run(
                [args.command], cwd=root, capture_output=True, text=True, timeout=15
            )
            assert result.returncode and "cs-copilot-explorer[mcp]" in result.stderr
            return
        for options, extra_env in [
            (["--profile=standard"], {}),
            ([], {"CS_COPILOT_MCP_PROFILE": "standard"}),
            (["--llm-policy=agno-model"], {}),
            (["--enable-agno-team-tool"], {}),
        ]:
            result = subprocess.run(
                [args.command, *options],
                cwd=root,
                env={**os.environ, **extra_env},
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert (
                result.returncode and "standalone server supports" in result.stderr
            ), result.stderr
        remote = subprocess.run(
            [args.command],
            cwd=root,
            env={**os.environ, "USE_S3": "true"},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert remote.returncode and "Set USE_S3=false" in remote.stderr, remote.stderr
        asyncio.run(roundtrip(args.command, root))
        print(
            "Verified installed Explorer MCP profiles, local storage, saved selection, export and Apps resource."
        )


if __name__ == "__main__":
    main()
