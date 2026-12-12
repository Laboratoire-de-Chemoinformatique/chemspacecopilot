"""Check a standalone installation with or without the optional shared MCP server."""

import argparse
import asyncio
import base64
import csv
import hashlib
import io
import json
import os
import re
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
LOCAL_READS = {"explorer_open_handoff", "explorer_compare_handoffs"}
MIME = "text/html;profile=mcp-app"


@asynccontextmanager
async def connect(command, directory, home, *args, workspace_env=None, session="smoke"):
    from mcp import ClientSession, StdioServerParameters, types
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=command,
        cwd=directory,
        args=["--session-id", session, *args],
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


async def read_bytes(client, ref):
    [item] = (await client.read_resource(ref)).contents
    return (
        item.text.encode("utf-8")
        if hasattr(item, "text")
        else base64.b64decode(item.blob, validate=True)
    )


def source_snapshot(directory):
    return {
        path.relative_to(directory): (
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).digest(),
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


async def check_mapped_import(writer):
    registry = "Lab ID,batch_id,smiles\n0001,01,CCO\n"
    assays = (
        "note,Read ID,Lab ID,batch_id,assay_id,endpoint,Bound,Result,Unit\n"
        '"source, note",0002,0001,01,demo,custom,<,001.20,mystery\n'
    )
    inputs = {"registry_csv": {"text": registry}, "assays_csv": {"text": assays}}
    mapping = {
        "registry": {"compound_id": "Lab ID"},
        "assays": {
            "observation_id": "Read ID",
            "compound_id": "Lab ID",
            "relation": "Bound",
            "value": "Result",
            "unit": "Unit",
        },
    }
    missing = await call(writer, "explorer_preview_import", **inputs)
    assert not missing["ready"] and "Lab ID" in missing["headers"]["registry"]
    preview = await call(writer, "explorer_preview_import", **inputs, column_mapping=mapping)
    assert preview["ready"] and preview["issues"] == []
    [row] = preview["sample"]["observations"]
    assert [row[key] for key in ("observation_id", "relation", "value", "unit")] == [
        "0002",
        "<",
        "001.20",
        "mystery",
    ]
    assert "note" not in row
    accepted = {
        **inputs,
        "column_mapping": mapping,
        "expected_preview_sha256": preview["preview_sha256"],
    }
    changed = {**accepted, "assays_csv": {"text": assays + "\n"}}
    stale = await writer.call_tool("explorer_import_dataset", changed)
    assert not stale.isError and stale.structuredContent["status"] == "error"
    assert all(
        "/artifacts/" not in str(item.uri) for item in (await writer.list_resources()).resources
    )
    dataset = await call(writer, "explorer_import_dataset", **accepted)
    mapped = await call(writer, "explorer_open_map", dataset_ref=dataset["dataset_ref"])
    selected = await call(
        writer, "explorer_save_selection", map_ref=mapped["map_ref"], compounds=["0001"]
    )
    exported = await call(
        writer, "explorer_export_selection", selection_ref=selected["selection_ref"]
    )
    assert await read_bytes(writer, exported["csv_ref"]) == assays.encode("utf-8")


async def check_local_handoff(
    command, writer_dir, reader_dir, home, workspace, saved, other, expected_files
):
    async with connect(
        command,
        writer_dir,
        home,
        "--local-handoffs",
        "--run-id",
        saved["run_id"],
        workspace_env=workspace,
    ) as writer:
        inventory = {tool.name for tool in (await writer.list_tools()).tools}
        assert inventory == READS | WRITES | COMPATIBILITY | LOCAL_READS | {
            "explorer_preview_import",
            "explorer_share_selection",
            "explorer_export_handoff",
        }
        shared = await call(
            writer, "explorer_share_selection", selection_ref=saved["selection_ref"]
        )
        other_grant = await call(
            writer, "explorer_share_selection", selection_ref=other["selection_ref"]
        )
        handoff = shared["handoff_ref"]
        assert re.fullmatch(r"cscopilot://handoffs/[0-9a-f]{64}", handoff)
        assert shared["membership_sha256"] == saved["membership_sha256"]
        export_grant = await call(
            writer,
            "explorer_share_selection",
            selection_ref=saved["selection_ref"],
            include_exports=True,
        )
        assert export_grant["include_exports"] and export_grant["handoff_ref"] != handoff

    source_dir = workspace / "sessions" / saved["session_id"]
    before = source_snapshot(source_dir)
    assert before

    # This client starts after the publisher exits. The reference is the only
    # information supplied from the publisher; no run or producer session is bound.
    async with connect(
        command,
        reader_dir,
        home,
        "--profile=explorer-readonly",
        "--local-handoffs-if-explorer",
        workspace_env=workspace,
        session="handoff-recipient",
    ) as reader:
        inventory = {t.name: t for t in (await reader.list_tools()).tools}
        assert set(inventory) == READS | COMPATIBILITY | LOCAL_READS
        assert all(tool.annotations.readOnlyHint for tool in inventory.values())
        compared = await call(
            reader,
            "explorer_compare_handoffs",
            left_handoff_ref=handoff,
            right_handoff_ref=other_grant["handoff_ref"],
        )
        for side, grant in (("left", shared), ("right", other_grant)):
            assert compared[f"{side}_membership_sha256"] == grant["membership_sha256"]
            assert compared[f"{side}_selection_sha256"] == grant["selection_sha256"]
        assert compared["source_compounds"]["both"] == {"count": 1, "preview": ["B"]}
        assert compared["observations"]["right_only"] == {"count": 1, "preview": ["r04"]}
        assert compared["selection_nodes"]["complete"] and "comparison_map" not in compared
        assert {node["node"] for node in compared["selection_nodes"]["nodes"]} == {"N3", "N7"}
        assert "cscopilot://handoffs/" not in json.dumps(compared)
        page = await call(reader, "explorer_open_handoff", handoff_ref=handoff, limit=2)
        assert page["handoff_ref"] == handoff and page["selection_ref"] == saved["selection_ref"]
        assert page["membership_sha256"] == saved["membership_sha256"]
        assert page["selection_sha256"] == shared["selection_sha256"]
        assert page["counts"] == saved["counts"] and "map_summary" not in page
        assert [row["compound_id"] for row in page["compounds"]] == ["A", "B"]
        assert [row["observation_id"] for row in page["observations"]] == ["r01", "r02"]
        assert page["next_cursor"] == 2
        last = await call(
            reader,
            "explorer_open_handoff",
            handoff_ref=handoff,
            cursor=page["next_cursor"],
            limit=2,
        )
        assert [row["observation_id"] for row in last["observations"]] == ["r03"]
        assert last["next_cursor"] is None

    async with connect(
        command,
        reader_dir,
        home,
        "--local-handoffs",
        workspace_env=workspace,
        session="export-recipient",
    ) as recipient:
        denied = await recipient.call_tool("explorer_export_handoff", {"handoff_ref": handoff})
        assert not denied.isError and denied.structuredContent["status"] == "error"
        exported = await call(
            recipient, "explorer_export_handoff", handoff_ref=export_grant["handoff_ref"]
        )
        assert (
            exported["session_id"] == "export-recipient" and exported["run_id"] != saved["run_id"]
        )
        owner = f"cscopilot://runs/{exported['run_id']}/artifacts/"
        for kind in ("manifest", "provenance", "csv", "sdf"):
            assert exported[f"{kind}_ref"].startswith(owner)
        manifest = json.loads(await read_bytes(recipient, exported["manifest_ref"]))
        assert manifest["source"] == {
            key: shared[key]
            for key in (
                "session_id",
                "run_id",
                "selection_ref",
                "selection_sha256",
                "membership_sha256",
            )
        }
        assert manifest["counts"] == saved["counts"] and "population_accounting" not in manifest
        assert manifest["provenance_ref"] == exported["provenance_ref"]
        receipt = json.loads(await read_bytes(recipient, manifest["provenance_ref"]))
        assert receipt["source"] == manifest["source"]
        for kind, expected in expected_files.items():
            assert manifest[f"{kind}_ref"] == exported[f"{kind}_ref"]
            data = await read_bytes(recipient, exported[f"{kind}_ref"])
            assert data == expected
            assert hashlib.sha256(data).hexdigest() == manifest["output_sha256"][kind]
        args = {"handoff_ref": export_grant["handoff_ref"], "continue_analysis": True}
        child = await call(recipient, "explorer_export_handoff", **args)
        assert child["source"] == manifest["source"]
        assert child["dataset_ref"].startswith(owner) and child["continuation_ref"].startswith(
            owner
        )
        grid = await call(recipient, "explorer_open_map", dataset_ref=child["dataset_ref"])
        assert grid["method"]["name"] == "rdkit-descriptor-grid/v1"
        narrowed = await call(
            recipient, "explorer_save_selection", map_ref=grid["map_ref"], compounds=["A"]
        )
        assert narrowed["derived_from"] == {**child["source"], "counts": saved["counts"]}
        output = await call(
            recipient, "explorer_export_selection", selection_ref=narrowed["selection_ref"]
        )
        raw = await read_bytes(recipient, output["csv_ref"])
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
        assert [(r["observation_id"], r["relation"], r["value"], r["unit"]) for r in rows] == [
            ("r01", "=", "10", "nM"),
            ("r02", "<", "10", "nM"),
        ]
        replay = await call(recipient, "explorer_export_handoff", **args)
        assert replay == child
    assert source_snapshot(source_dir) == before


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
        inventory = {t.name: t for t in (await writer.list_tools()).tools}
        assert set(inventory) == READS | WRITES | COMPATIBILITY | {"explorer_preview_import"}
        assert inventory["explorer_preview_import"].annotations.readOnlyHint
        await check_mapped_import(writer)
        dataset = await call(writer, "explorer_import_dataset", **sources)
        mapped = await call(writer, "explorer_open_map", dataset_ref=dataset["dataset_ref"])
        saved = await call(
            writer,
            "explorer_save_selection",
            map_ref=mapped["map_ref"],
            nodes=["N7"],
            idempotency_key="reference",
        )
        other = await call(
            writer, "explorer_save_selection", map_ref=mapped["map_ref"], compounds=["B", "C"]
        )
        exported = await call(
            writer, "explorer_export_selection", selection_ref=saved["selection_ref"]
        )
        expected_files = {
            kind: await read_bytes(writer, exported[f"{kind}_ref"]) for kind in ("csv", "sdf")
        }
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
        assert inventory["explorer_compare_selections"].meta["ui"]["resourceUri"] == ui
        comparison = await call(
            reader, "explorer_compare_selections", left_ref=ref, right_ref=other["selection_ref"]
        )
        assert comparison["left_membership_sha256"] == saved["membership_sha256"]
        assert comparison["right_membership_sha256"] == other["membership_sha256"]
        assert comparison["source_compounds"]["both"]["preview"] == ["B"]
        n7 = next(c for c in comparison["comparison_map"]["cells"] if c["node"] == "N7")
        assert (n7["left_compounds"], n7["right_compounds"], n7["both_compounds"]) == (2, 1, 1)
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
    await check_local_handoff(
        command, writer_dir, reader_dir, home, workspace, saved, other, expected_files
    )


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
        # macOS can return a temporary root below the /var symlink. Handoffs use
        # physical workspace paths so source verification can reject linked ancestors.
        root = Path(temp).resolve()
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
            "Verified installed Explorer MCP profiles, mapped CSV preview and import, saved selection comparison, export, Apps resource "
            "and cross-session comparison, continuation and export of explicitly shared selections."
        )


if __name__ == "__main__":
    main()
