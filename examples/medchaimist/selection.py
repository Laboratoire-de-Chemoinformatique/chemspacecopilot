"""Call ChemSpace Explorer from the installed MedChAImist MCP client."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

SERVER_NAME = "chemspace-explorer"


def server_config(
    workspace, session_id, run_id, command, profile="explorer-readonly", *, local_handoffs=False
):
    """Produce the flat server map expected by MedChAImist's MCP_SERVERS_JSON."""
    if command is None:
        executable = shutil.which("cscopilot-mcp") or shutil.which("chemspace-explorer-mcp")
        if not executable:
            raise ValueError(
                "Install ChemSpace with its [mcp] extra or pass --command with the server path"
            )
    else:
        executable = shutil.which(command)
        if not executable:
            raise ValueError(f"Cannot find the ChemSpace MCP executable: {command}")
    workspace = Path(workspace).expanduser().resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("The Explorer workspace must be a directory")
    if bool(session_id) != bool(run_id) or not (session_id or local_handoffs):
        raise ValueError("Supply both --session-id and --run-id, or use --local-handoffs.")
    args = ["--profile", profile]
    if session_id:
        args.extend(["--session-id", session_id, "--run-id", run_id])
    if local_handoffs:
        args.append("--local-handoffs")
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": os.path.abspath(executable),
            "args": args,
            "env": {"CHEMSPACE_WORKSPACE": str(workspace), "USE_S3": "false"},
            "agents": ["chemist"],
        }
    }


def _call_explorer(name, arguments):
    """Use the same MedChAImist tool loader and wrapper as the workbench."""
    from medchaimist.tools.mcp.client import load_mcp_tools

    for tool in load_mcp_tools():
        if tool.name == name and (tool.metadata or {}).get("mcp_server") == SERVER_NAME:
            answer = tool.invoke(arguments)
            if answer.get("error"):
                raise RuntimeError(answer["error"])
            result = json.loads(answer["details"])
            if result.get("status") != "success":
                raise RuntimeError(f"ChemSpace {name} failed: {result.get('error')}")
            return result["data"]
    raise RuntimeError(
        f"MedChAImist did not discover {name} on {SERVER_NAME}. Check the server profile."
    )


def _selection_tool(reference):
    if reference.startswith("cscopilot://handoffs/"):
        return "explorer_open_handoff", "handoff_ref"
    return "explorer_get_selection", "selection_ref"


def _import_arguments(args):
    def attachment(path):
        # A normal text-mode read would change CRLF and invalidate the source digest.
        return {"text": path.read_bytes().decode("utf-8")}

    def unique_fields(pairs):
        fields = {}
        for name, value in pairs:
            if name in fields:
                raise ValueError(f"Duplicate field {name!r} in --column-mapping")
            fields[name] = value
        return fields

    result = {"registry_csv": attachment(args.registry), "assays_csv": attachment(args.assays)}
    if args.sdf is not None:
        result["structures_sdf"] = attachment(args.sdf)
    if args.column_mapping is not None:
        mapping = json.loads(
            args.column_mapping.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields
        )
        if not isinstance(mapping, dict):
            raise ValueError("--column-mapping must contain a JSON object")
        result["column_mapping"] = mapping
    if getattr(args, "expected_preview_sha256", None) is not None:
        result["expected_preview_sha256"] = args.expected_preview_sha256
    return result


def read_selection(selection_ref, cursor, limit):
    tool, key = _selection_tool(selection_ref)
    result = _call_explorer(tool, {key: selection_ref, "cursor": cursor, "limit": limit})
    if result.get(key) != selection_ref:
        raise ValueError("ChemSpace returned a different selection reference")
    return result


def _download_command():
    """Locate the matching ChemSpace CLI from the host's configured local server."""
    from medchaimist.tools.mcp import config

    spec = config.servers().get(SERVER_NAME, {})
    server = shutil.which(spec.get("command") or "")
    workspace = (spec.get("env") or {}).get("CHEMSPACE_WORKSPACE")
    if spec.get("transport", "stdio") != "stdio" or not server or not workspace:
        raise ValueError(
            "To save files, use a local ChemSpace server entry with an explicit CHEMSPACE_WORKSPACE."
        )
    cli_names = {"chemspace-explorer-mcp": "chemspace-explorer", "cscopilot-mcp": "cscopilot"}
    server = Path(server).absolute()
    cli_name = cli_names.get(server.name)
    cli = shutil.which(cli_name, path=str(server.parent)) if cli_name else None
    if not cli or not Path(workspace).is_absolute():
        raise ValueError(
            "To save files, configure the installed ChemSpace server executable and an "
            "absolute local workspace, or use export-handoff without --output-dir for a receipt."
        )
    return [cli, "explorer", "download", "--workspace", workspace]


def export_handoff(handoff_ref, output_dir):
    # The native adapter starts a separate stdio server on each call. Its export
    # receipt identifies the exact receiving run even after that server exits.
    command = _download_command() if output_dir is not None else None
    receipt = _call_explorer("explorer_export_handoff", {"handoff_ref": handoff_ref})
    if command is None:
        return receipt
    command.extend(
        [
            "--session-id",
            receipt["session_id"],
            "--manifest",
            receipt["manifest_ref"],
            "--output-dir",
            str(output_dir),
        ]
    )
    result = subprocess.run(
        command, env={**os.environ, "USE_S3": "false"}, capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(
            f"Export saved in session {receipt['session_id']} as {receipt['manifest_ref']}. "
            f"Download failed: {result.stderr.strip() or result.stdout.strip()}"
        )
    download = json.loads(result.stdout)
    if (
        download["manifest_ref"] != receipt["manifest_ref"]
        or download["output_sha256"] != receipt["output_sha256"]
    ):
        raise ValueError("The downloaded export differs from the MedChAImist receipt")
    return {**receipt, "downloaded": download["downloaded"]}


def _region_plot(summary):
    """Show the source grid as one native scatter point per node, regardless of page size."""
    from medchaimist.tools.spec import scatter

    if not summary or not summary.get("cells"):
        return None
    if (
        summary.get("origin") != "lower-left"
        or summary.get("count_unit") != "distinct_source_compounds"
    ):
        return None
    x_axis, y_axis = summary["x"], summary["y"]
    points = []
    for cell in summary["cells"]:
        selected, total = cell["selected_compounds"], cell["total_compounds"]
        group = "Unselected"
        if total == 0:
            group = "Empty"
        elif selected == total:
            group = "Selected"
        elif selected:
            group = "Partly selected"
        x_interval = x_axis["ticks"][cell["x"]]
        y_interval = y_axis["ticks"][cell["y"]]
        label = f"{cell['node']} · {selected} of {total} selected"
        if summary["method"] == "rdkit-descriptor-grid/v1":
            label += f" · {x_axis['label']} {x_interval} · {y_axis['label']} {y_interval}"
        points.append(
            {
                **cell,
                "name": label,
                "group": group,
                "x_interval": x_interval,
                "y_interval": y_interval,
            }
        )
    return scatter(
        points,
        x_label=f"{x_axis['label']} (grid index)",
        y_label=f"{y_axis['label']} (grid index)",
        caption=(
            f"ChemSpace selection on the original grid · {summary['method']}. "
            "Each point is one map cell. Hover for selected and total distinct source compounds."
        ),
    )


def _source_table(rows, total, caption):
    from medchaimist.tools.spec import table

    if not rows:
        return None
    artifact = table(rows, caption=f"{caption} · {len(rows)} of {_count(total, 'row')}")
    # These totals describe the saved selection, even when the MCP page is smaller.
    artifact["data"].update(total=total, truncated=len(rows) < total)
    return artifact


def _count(value, singular):
    return f"{value} {singular}" + ("" if value == 1 else "s")


def show_selection(selection_ref):
    """Fetch once through the host and save a fresh local import session for its workbench."""
    from medchaimist.core import events
    from medchaimist.session import store
    from medchaimist.tools.spec import MAX_TABLE_ROWS, table

    limit = min(MAX_TABLE_ROWS, 500)
    call_id = events.new_call_id()
    data = read_selection(selection_ref, 0, limit)
    tool, key = _selection_tool(selection_ref)
    # The persistent workbench transcript needs the source identity only.
    args = {
        key: selection_ref if key == "selection_ref" else "[private local handoff]",
        "cursor": 0,
        "limit": limit,
    }
    request = events.tool_call(call_id, tool, args)
    counts = data["counts"]
    plot = _region_plot(data.get("map_summary"))
    artifacts = [plot] if plot else []
    occupancy = data.get("selection_nodes")
    if occupancy and occupancy["nodes"]:
        label = "Selected compounds per map node"
        if not occupancy["complete"]:
            label += " (preview)"
        artifacts.append(table(occupancy["nodes"], caption=label))
    structures = _source_table(
        data["compounds"], counts["structure_records"], "Source structures and batches"
    )
    assays = _source_table(
        data["observations"], counts["assay_observations"], "Original assay observations"
    )
    artifacts.extend(item for item in (structures, assays) if item)
    detail = (
        f"Imported {_count(counts['source_compounds'], 'distinct source compound')}. "
        f"Showing {len(data['compounds'])} of {_count(counts['structure_records'], 'structure record')} "
        f"and {len(data['observations'])} of {_count(counts['assay_observations'], 'assay observation')}."
    )
    if not plot and occupancy is None:
        detail += " The source map summary is unavailable."
    if not counts["source_compounds"]:
        detail += " The saved selection is empty."
    elif not counts["assay_observations"]:
        detail += " No assay observations were recorded for this selection."
    if data["next_cursor"] is not None:
        detail += f" To continue reading the source rows, use cursor {data['next_cursor']}."
    receipt = {
        "source_session_id": data["session_id"],
        "source_run_id": data["run_id"],
        "dataset_ref": data["dataset_ref"],
        "map_ref": data["map_ref"],
        "selection_ref": data["selection_ref"],
        "membership_sha256": data["membership_sha256"],
        "figure_ref": data.get("figure_ref"),
        "view_ref": data.get("view_ref"),
        "map_method": (data.get("map_summary") or {}).get("method") or "Unavailable",
    }
    artifacts.append(
        table(
            [{"field": key, "value": value} for key, value in receipt.items() if value is not None],
            caption="ChemSpace import provenance",
        )
    )
    summary = "ChemSpace selection import"
    if plot:
        selected_nodes = [p["node"] for p in plot["data"]["points"] if p["selected_compounds"]]
        if selected_nodes:
            summary += " · " + ", ".join(selected_nodes[:9])
    response = events.tool_result(
        call_id,
        tool,
        summary=detail,
        preview=data["membership_sha256"],
        artifacts=artifacts,
    )
    trace = [request, response, *(events.artifact(a["kind"], a["data"]) for a in artifacts)]
    # append_turn writes under a host lock. Every import creates a new session,
    # so it can never append to a caller-selected transcript.
    session = store.append_turn(
        f"chemspace-import-{uuid4().hex}",
        summary,
        detail,
        events=[event.to_dict() for event in trace],
    )
    return {
        "thread_id": session.thread_id,
        "title": session.title,
        **receipt,
        "counts": counts,
        "next_cursor": data["next_cursor"],
        "artifacts": [item["kind"] for item in artifacts],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    configure = commands.add_parser("config", help="Print a local MedChAImist MCP configuration")
    configure.add_argument("--workspace", required=True, type=Path)
    configure.add_argument("--session-id")
    configure.add_argument("--run-id")
    configure.add_argument(
        "--local-handoffs",
        action="store_true",
        help="Open explicitly shared local selections from this workspace by handoff link.",
    )
    configure.add_argument(
        "--command",
        help="Absolute server path, or discover the full or CPU ChemSpace server on PATH",
    )
    configure.add_argument(
        "--profile",
        choices=("explorer-readonly", "explorer"),
        default="explorer-readonly",
        help="Use explorer to import datasets, save selections and export from MedChAImist.",
    )
    preview = commands.add_parser(
        "preview", help="Review lab CSV columns and rows before importing"
    )
    importer = commands.add_parser(
        "import", help="Import registry and assay CSVs using the chosen mapping"
    )
    for action in (preview, importer):
        action.add_argument("--registry", required=True, type=Path)
        action.add_argument("--assays", required=True, type=Path)
        action.add_argument("--sdf", type=Path)
        action.add_argument(
            "--column-mapping",
            type=Path,
            help="JSON file mapping Explorer fields to lab column names",
        )
    importer.add_argument(
        "--expected-preview-sha256", help="Require the source files and mapping from this preview"
    )
    save = commands.add_parser(
        "save", help="Call ChemSpace to save selected map nodes from MedChAImist"
    )
    save.add_argument("map_ref")
    save.add_argument(
        "--node", action="append", required=True, help="Map node to include (repeatable)"
    )
    save.add_argument("--name", required=True, help="Name for the saved selection")
    share = commands.add_parser("share", help="Create a local handoff for a saved selection")
    share.add_argument("selection_ref")
    share.add_argument(
        "--include-exports",
        action="store_true",
        help="Also authorize export of the selected original SDF and CSV.",
    )
    export = commands.add_parser(
        "export-handoff", help="Export files from a permitted local handoff"
    )
    export.add_argument("handoff_ref")
    export.add_argument(
        "--output-dir", type=Path, help="Save verified SDF, CSV and manifest files."
    )
    reader = commands.add_parser("read", help="Reopen a selection through the native host adapter")
    reader.add_argument("selection_ref")
    reader.add_argument("--cursor", type=int, default=0)
    reader.add_argument("--limit", type=int, default=1)
    show = commands.add_parser(
        "show", help="Import a saved selection into a new MedChAImist workbench session"
    )
    show.add_argument("selection_ref")
    args = parser.parse_args()
    try:
        if args.action == "config":
            result = server_config(
                args.workspace,
                args.session_id,
                args.run_id,
                args.command,
                args.profile,
                local_handoffs=args.local_handoffs,
            )
        elif args.action in {"preview", "import"}:
            tool = (
                "explorer_preview_import" if args.action == "preview" else "explorer_import_dataset"
            )
            result = _call_explorer(tool, _import_arguments(args))
        elif args.action == "save":
            result = _call_explorer(
                "explorer_save_selection",
                {
                    "map_ref": args.map_ref,
                    "nodes": args.node,
                    "name": args.name,
                },
            )
        elif args.action == "show":
            result = show_selection(args.selection_ref)
        elif args.action == "share":
            arguments = {"selection_ref": args.selection_ref}
            if args.include_exports:
                arguments["include_exports"] = True
            result = _call_explorer("explorer_share_selection", arguments)
        elif args.action == "export-handoff":
            result = export_handoff(args.handoff_ref, args.output_dir)
        else:
            result = read_selection(args.selection_ref, args.cursor, args.limit)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
