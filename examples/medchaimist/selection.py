"""Call ChemSpace Explorer from the installed MedChAImist MCP client."""

import argparse
import json
import os
import shutil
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


def read_selection(selection_ref, cursor, limit):
    tool, key = _selection_tool(selection_ref)
    result = _call_explorer(tool, {key: selection_ref, "cursor": cursor, "limit": limit})
    if result.get(key) != selection_ref:
        raise ValueError("ChemSpace returned a different selection reference")
    return result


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
            result = _call_explorer(
                "explorer_share_selection", {"selection_ref": args.selection_ref}
            )
        else:
            result = read_selection(args.selection_ref, args.cursor, args.limit)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
