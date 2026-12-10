"""Pause after saving N7, then verify and export its records from another process."""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SOURCE = Path(__file__).resolve().parents[2] / "src/cs_copilot/examples/explorer_v1"


class References(TypedDict, total=False):
    session_id: str
    run_id: str
    dataset_ref: str
    map_ref: str
    selection_ref: str
    membership_sha256: str
    manifest_ref: str
    csv_ref: str
    sdf_ref: str
    csv_sha256: str
    sdf_sha256: str


@dataclass
class Connection:
    client: ClientSession


async def call(client, operation, **arguments):
    result = await client.call_tool("explorer_" + operation, arguments)
    envelope = result.structuredContent or {}
    if result.isError or envelope.get("status") != "success":
        # LangGraph can persist a failed task's exception. Keep server payloads
        # and source records out of the checkpoint on the error path too.
        raise RuntimeError(f"ChemSpace could not complete {operation} for this run")
    return envelope["data"]


async def save_n7(state: References, runtime: Runtime[Connection]):
    client = runtime.context.client
    mapped = await call(
        client, "open_map", dataset_ref=state["dataset_ref"], idempotency_key="langgraph-map"
    )
    saved = await call(
        client,
        "save_selection",
        map_ref=mapped["map_ref"],
        nodes=["N7"],
        idempotency_key="langgraph-n7",
    )
    return {key: saved[key] for key in ("map_ref", "selection_ref", "membership_sha256")}


async def verify_and_export(state: References, runtime: Runtime[Connection]):
    client = runtime.context.client
    selection = await call(client, "get_selection", selection_ref=state["selection_ref"], limit=1)
    for key in (
        "run_id",
        "session_id",
        "dataset_ref",
        "map_ref",
        "selection_ref",
        "membership_sha256",
    ):
        if selection[key] != state[key]:
            raise ValueError(f"The saved selection no longer matches the checkpoint field {key}")
    exported = await call(
        client,
        "export_selection",
        selection_ref=state["selection_ref"],
        idempotency_key="langgraph-export",
    )
    if exported["membership_sha256"] != state["membership_sha256"]:
        raise ValueError("The exported selection differs from the verified membership")
    return {
        **{key: exported[key] for key in ("manifest_ref", "csv_ref", "sdf_ref")},
        "csv_sha256": exported["output_sha256"]["csv"],
        "sdf_sha256": exported["output_sha256"]["sdf"],
    }


def build_graph(saver):
    graph = StateGraph(References, context_schema=Connection)
    graph.add_node(save_n7)
    graph.add_node(verify_and_export)
    graph.add_edge(START, "save_n7")
    graph.add_edge("save_n7", "verify_and_export")
    graph.add_edge("verify_and_export", END)
    return graph.compile(checkpointer=saver, interrupt_before=["verify_and_export"])


async def download(client, state, destination):
    payloads = {}
    for kind, filename in (("csv", "observations.csv"), ("sdf", "structures.sdf")):
        [item] = (await client.read_resource(state[kind + "_ref"])).contents
        content = (
            item.text.encode("utf-8")
            if hasattr(item, "text")
            else base64.b64decode(item.blob, validate=True)
        )
        if hashlib.sha256(content).hexdigest() != state[kind + "_sha256"]:
            raise ValueError(f"Resource digest mismatch for {filename}")
        payloads[filename] = content
    if destination.exists():
        if all(
            (destination / name).is_file() and (destination / name).read_bytes() == content
            for name, content in payloads.items()
        ):
            return
        raise ValueError(f"Choose a new export directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        ready = Path(staging) / "selection"
        ready.mkdir()
        for filename, content in payloads.items():
            (ready / filename).write_bytes(content)
        ready.rename(destination)


async def run(args):
    server = shutil.which(args.server)
    if not server:
        raise ValueError(f"Cannot find the ChemSpace MCP server: {args.server}")
    start = args.action == "start"
    thread_id = uuid4().hex if start else args.thread_id
    config = {"configurable": {"thread_id": thread_id}}
    checkpoint = args.checkpoint.expanduser().resolve()
    if not start and not checkpoint.is_file():
        raise ValueError(f"Checkpoint database does not exist: {checkpoint}")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint)) as saver:
        graph = build_graph(saver)
        snapshot = await graph.aget_state(config)
        if not start and not snapshot.values:
            raise ValueError(f"No checkpoint exists for thread {thread_id}")
        session = args.session_id if start else snapshot.values["session_id"]
        server_args = ["--profile", "explorer", "--no-chatgpt-compat", "--session-id", session]
        if not start:
            server_args.extend(["--run-id", snapshot.values["run_id"]])
        params = StdioServerParameters(
            command=os.path.abspath(server),
            args=server_args,
            env={
                "CHEMSPACE_WORKSPACE": str(args.workspace.expanduser().resolve()),
                "USE_S3": "false",
            },
        )
        async with (
            stdio_client(params) as streams,
            ClientSession(*streams, read_timeout_seconds=timedelta(seconds=90)) as client,
        ):
            await client.initialize()
            context = Connection(client)
            if start:
                inputs = {
                    name.replace(".", "_"): {"text": (SOURCE / name).read_text(encoding="utf-8")}
                    for name in ("registry.csv", "assays.csv", "structures.sdf")
                }
                imported = await call(client, "import_dataset", **inputs)
                initial = {key: imported[key] for key in ("session_id", "run_id", "dataset_ref")}
                await graph.ainvoke(initial, config, context=context)
                snapshot = await graph.aget_state(config)
            else:
                # A failed save can be retried from its previously recorded dataset.
                while snapshot.next:
                    await graph.ainvoke(None, config, context=context)
                    snapshot = await graph.aget_state(config)
                if args.output_dir:
                    await download(client, snapshot.values, args.output_dir.expanduser().absolute())
        return {"thread_id": thread_id, "next": list(snapshot.next), **snapshot.values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Local LangGraph SQLite file"
    )
    parser.add_argument(
        "--workspace", type=Path, required=True, help="Local ChemSpace storage directory"
    )
    parser.add_argument(
        "--server", default="cscopilot-mcp", help="Installed ChemSpace MCP executable"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser(
        "start", help="Import the reference fixture and pause after saving N7"
    )
    start.add_argument("--session-id", default="langgraph")
    resume = actions.add_parser("resume", help="Continue from the saved graph thread")
    resume.add_argument("thread_id")
    resume.add_argument("--output-dir", type=Path, help="Download both verified export resources")
    try:
        result = asyncio.run(run(parser.parse_args()))
    except (ExceptionGroup, OSError, RuntimeError, ValueError) as exc:
        # The stdio transport joins its reader and writer tasks on exit.
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
