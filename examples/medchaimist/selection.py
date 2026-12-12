"""Call ChemSpace Explorer from the installed MedChAImist MCP client."""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

SERVER_NAME = "chemspace-explorer"
MAX_DRAWINGS = 4
MAX_PNG_BASE64_CHARS = 64 * 1024  # 48 KiB of PNG bytes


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


def _host_connection():
    """Use the same named MCP connection and credentials as the MedChAImist workbench."""
    from medchaimist.tools.mcp import config
    from medchaimist.tools.mcp.client import _resolve_auth

    spec = config.servers().get(SERVER_NAME)
    resolved = _resolve_auth({SERVER_NAME: spec}) if spec else {}
    if SERVER_NAME not in resolved:
        raise ValueError(
            "Configure and authorize the ChemSpace Explorer connection in MedChAImist."
        )
    return config.connection(resolved[SERVER_NAME])


async def _read_depictions(tool, arguments):
    """Read the typed MCP result before MedChAImist's agent wrapper converts it to text."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({SERVER_NAME: _host_connection()})
    async with client.session(SERVER_NAME) as session:
        response = await session.call_tool(tool, {**arguments, "include_depictions": True})
    envelope = response.structuredContent or {}
    if response.isError or envelope.get("status") != "success":
        raise ValueError(
            "The configured ChemSpace server could not read this selection with drawings."
        )
    data = envelope["data"]
    page = data.get("depictions") or {}
    rows = data["compounds"]
    records = page.get("records")
    if (
        page.get("page_structure_count") != len(rows)
        or not isinstance(records, list)
        or len(records) != min(MAX_DRAWINGS, len(rows))
    ):
        raise ValueError("The depiction manifest differs from the returned structure page.")
    images = iter(block for block in response.content if block.type == "image")
    for row, record in zip(rows[:MAX_DRAWINGS], records, strict=True):
        if (
            any(record.get(key) != row[key] for key in ("compound_id", "batch_id"))
            or record.get("source_smiles_sha256")
            != hashlib.sha256(row["smiles"].encode()).hexdigest()
            or "data" in record
        ):
            raise ValueError("A drawing does not match its original compound, batch and SMILES.")
        if "unavailable" in record:
            continue
        block = next(images, None)
        if (
            block is None
            or block.mimeType != "image/png"
            or record.get("mime_type") != "image/png"
            or len(block.data) > MAX_PNG_BASE64_CHARS
        ):
            raise ValueError("Expected a bounded PNG attachment for each available drawing.")
        png = base64.b64decode(block.data, validate=True)
        if (
            png[:8] != b"\x89PNG\r\n\x1a\n"
            or png[12:16] != b"IHDR"
            or len(png) < 24
            or struct.unpack(">II", png[16:24]) != (record.get("width"), record.get("height"))
            or hashlib.sha256(png).hexdigest() != record.get("sha256")
        ):
            raise ValueError("PNG attachment bytes differ from their source depiction manifest.")
        record["data"] = block.data
    if next(images, None) is not None:
        raise ValueError("Unexpected extra image in the ChemSpace selection response.")
    return data


def read_selection(selection_ref, cursor, limit, *, include_depictions=False):
    tool, key = _selection_tool(selection_ref)
    arguments = {key: selection_ref, "cursor": cursor, "limit": limit}
    if include_depictions:
        result = asyncio.run(_read_depictions(tool, arguments))
    else:
        result = _call_explorer(tool, arguments)
    if result.get(key) != selection_ref:
        raise ValueError("ChemSpace returned a different selection reference")
    return result


def compare_selections(left_ref, right_ref):
    if any(ref.startswith("cscopilot://handoffs/") for ref in (left_ref, right_ref)):
        raise ValueError(
            "Compare two saved selection references from the same source run and map. Use compare-handoffs with two local handoff links."
        )
    result = _call_explorer(
        "explorer_compare_selections", {"left_ref": left_ref, "right_ref": right_ref}
    )
    if (result.get("left_ref"), result.get("right_ref")) != (left_ref, right_ref):
        raise ValueError("ChemSpace returned different comparison references")
    return result


def _read_handoff(prompt):
    if sys.stdin.isatty():
        from getpass import getpass

        return getpass(prompt)
    return sys.stdin.readline().rstrip("\r\n")


def compare_handoffs(left, right):
    if left is None and right is None:
        left, right = _read_handoff("Left handoff link: "), _read_handoff("Right handoff link: ")
    if not all(
        isinstance(ref, str) and re.fullmatch(r"cscopilot://handoffs/[0-9a-f]{64}", ref)
        for ref in (left, right)
    ):
        raise ValueError("Provide two complete local handoff links for selections on the same map.")
    try:
        result = _call_explorer(
            "explorer_compare_handoffs", {"left_handoff_ref": left, "right_handoff_ref": right}
        )
    except RuntimeError as error:
        raise ValueError(
            str(error).replace(left, "[private handoff]").replace(right, "[private handoff]")
        ) from None
    wire = json.dumps(result)
    if any(ref in wire for ref in (left, right)):
        raise ValueError("The comparison response unexpectedly included a private handoff link.")
    if "selection_nodes" not in result or "comparison_map" in result:
        raise ValueError(
            "The server did not return a comparison scoped to the two shared selections."
        )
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


async def _export_compounds(receipt, compounds):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    connection = _host_connection()
    if connection.get("transport", "stdio") != "stdio":
        raise ValueError("Local handoff continuation requires a stdio connection.")
    scope = {key: receipt[key] for key in ("session_id", "run_id")}
    # MedChAImist starts another server for a later call. Bind this local connection
    # to the recipient's receipt without changing the user's saved MCP definition.
    recipient = {
        **connection,
        "args": [
            *connection.get("args", []),
            "--session-id",
            scope["session_id"],
            "--run-id",
            scope["run_id"],
        ],
    }
    client = MultiServerMCPClient({SERVER_NAME: recipient})
    async with client.session(SERVER_NAME) as session:

        async def call(tool, **arguments):
            answer = await session.call_tool(tool, arguments)
            envelope = answer.structuredContent or {}
            if answer.isError or envelope.get("status") != "success":
                error = envelope.get("error") or {}
                reason = error.get("message", "The server could not complete this operation.")
                raise ValueError(
                    f"{tool} failed for the accepted child dataset {receipt['dataset_ref']}: {reason}"
                )
            data = envelope["data"]
            if (
                any(data.get(key) != value for key, value in scope.items())
                or data.get("dataset_ref") != receipt["dataset_ref"]
            ):
                raise ValueError("ChemSpace returned a different recipient run or child dataset.")
            return data

        mapped = await call("explorer_open_map", dataset_ref=receipt["dataset_ref"])
        selected = await call(
            "explorer_save_selection", map_ref=mapped["map_ref"], compounds=compounds
        )
        export = await call("explorer_export_selection", selection_ref=selected["selection_ref"])
    if (
        export["map_ref"] != mapped["map_ref"]
        or export["selection_ref"] != selected["selection_ref"]
        or export["membership_sha256"] != selected["membership_sha256"]
    ):
        raise ValueError("The recipient export differs from its new saved selection.")
    return export


def _download_export(command, receipt, output_dir):
    command = [
        *command,
        "--session-id",
        receipt["session_id"],
        "--manifest",
        receipt["manifest_ref"],
        "--output-dir",
        str(output_dir),
    ]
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
    return download["downloaded"]


def export_handoff(handoff_ref, output_dir, *, continue_analysis=False, compounds=None):
    if compounds and not continue_analysis:
        raise ValueError("Add --continue-analysis to map the shared dataset and select compounds.")
    command = _download_command() if output_dir is not None else None
    if handoff_ref is None:
        handoff_ref = _read_handoff("Export-enabled handoff link: ")
    arguments = {"handoff_ref": handoff_ref}
    if continue_analysis:
        arguments["continue_analysis"] = True
    receipt = _call_explorer("explorer_export_handoff", arguments)
    if continue_analysis and not all(
        receipt.get(k) for k in ("dataset_ref", "continuation_ref", "snapshot_sha256")
    ):
        raise ValueError("Update the ChemSpace server to continue from a shared selection.")
    target = receipt
    if compounds:
        target = asyncio.run(_export_compounds(receipt, compounds))
        receipt["narrowed_export"] = target
    if command is not None:
        target["downloaded"] = _download_export(command, target, output_dir)
    return receipt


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


def _workbench_session(title, detail, tool, args, preview, artifacts, *, drawings=()):
    from medchaimist.core import events
    from medchaimist.session import store

    call_id = events.new_call_id()
    trace = [
        events.tool_call(call_id, tool, args),
        events.tool_result(call_id, tool, summary=detail, preview=preview, artifacts=artifacts),
        *(events.artifact(a["kind"], a["data"]) for a in artifacts),
    ]
    thread_id = f"chemspace-import-{uuid4().hex}"
    answer = detail
    if drawings:
        from medchaimist.session.workspace import save_upload

        for number, record, png in drawings:
            filename = record["workspace_file"]
            save_upload(thread_id, filename, png, by="ChemSpace Explorer")
            # The stock workbench renders Markdown images and downloads session files
            # through this authenticated same-origin route, including after a restart.
            # Source IDs are literal text, including any Markdown punctuation.
            labels = [
                "".join(c if c.isalnum() or c == " " else f"&#{ord(c)};" for c in record[key])
                for key in ("compound_id", "batch_id")
            ]
            answer += (
                f"\n\n**Drawing {number}** · Compound {labels[0]} · Batch {labels[1]}"
                f"\n\n![ChemSpace source drawing {number}](/api/workspace/{thread_id}/download?path={filename})"
            )
    return store.append_turn(
        thread_id,
        title,
        answer,
        events=[event.to_dict() for event in trace],
    )


def _comparison_grid(summary):
    from medchaimist.tools.spec import MAX_TABLE_ROWS, scatter

    if summary["origin"] != "lower-left" or summary["count_unit"] != "distinct_source_compounds":
        raise ValueError("Unsupported grid orientation or population unit for this comparison")
    cells = sorted(
        summary["cells"],
        key=lambda cell: (
            not (cell["left_compounds"] or cell["right_compounds"]),
            not cell["total_compounds"],
        ),
    )
    total = summary["cell_preview"]["total_cells"]
    scale = summary["scale_max"]
    height, width = summary["grid_shape"]
    points, rows = [], []

    def scaled(count):
        # Eight full blocks span the same global count range for every column.
        blocks = 8 * count // scale if scale else 0
        return f"{count} {'█' * blocks}".rstrip()

    for cell in cells:
        left, right, both = (
            cell[key] for key in ("left_compounds", "right_compounds", "both_compounds")
        )
        if both:
            group = "Shared compounds"
        elif left and right:
            group = "Different compounds on both sides"
        elif left:
            group = "Left selection only"
        elif right:
            group = "Right selection only"
        else:
            group = "Neither selection"
        x, y = summary["x"]["ticks"][cell["x"]], summary["y"]["ticks"][cell["y"]]
        name = f"{cell['node']} ({x}, {y}) · left {left}, right {right}, shared {both}"
        points.append({**cell, "group": group, "name": name})
        if len(rows) < MAX_TABLE_ROWS:
            rows.append(
                {
                    "Node": cell["node"],
                    "Source X": x,
                    "Source Y": y,
                    "Left": scaled(left),
                    "Right": scaled(right),
                    "Shared": scaled(both),
                    "All at node": cell["total_compounds"],
                }
            )
    plot = scatter(
        points,
        x_label=f"{summary['x']['label']} (grid index)",
        y_label=f"{summary['y']['label']} (grid index)",
        caption=f"{summary['method']} · {len(points)} of {total} nodes on the {width} × {height} source grid. Hover for distinct compound counts.",
    )
    table = _source_table(
        rows, total, f"Distinct compounds per node · common bar scale from 0 to {scale}"
    )
    return [item for item in (plot, table) if item]


def _handoff_tables(data):
    from medchaimist.tools.spec import MAX_TABLE_ROWS

    shared = data["structure_records"]["both"]
    tables = [
        _source_table(
            [
                {"Compound": value}
                for value in data["source_compounds"]["both"]["preview"][:MAX_TABLE_ROWS]
            ],
            data["source_compounds"]["both"]["count"],
            "Shared compounds",
        ),
        _source_table(
            [
                {"Compound": compound, "Batch": batch}
                for compound, batch in shared["preview"][:MAX_TABLE_ROWS]
            ],
            shared["count"],
            "Shared compound/batch records",
        ),
        _source_table(
            [
                {"Observation": value}
                for value in data["observations"]["both"]["preview"][:MAX_TABLE_ROWS]
            ],
            data["observations"]["both"]["count"],
            "Shared assay observations",
        ),
    ]
    nodes = data["selection_nodes"]
    if nodes["count_unit"] != "distinct_source_compounds":
        raise ValueError("Expected distinct source-compound counts per selected node.")
    rows = [
        {
            "Node": n["node"],
            "Left": n["left_compounds"],
            "Right": n["right_compounds"],
            "Shared": n["both_compounds"],
            "Union": n["union_compounds"],
        }
        for n in nodes["nodes"][:MAX_TABLE_ROWS]
    ]
    tables.append(
        _source_table(
            rows,
            nodes["total_nodes"],
            "Distinct compounds in nodes occupied by either shared selection",
        )
    )
    return [t for t in tables if t]


def show_comparison(data, *, handoffs=False):
    from medchaimist.tools.spec import table

    if "source_compounds" not in data or "left_membership_sha256" not in data:
        raise ValueError(
            "Update the ChemSpace server to display comparison counts and membership checksums."
        )
    totals = []
    for key, label in (
        ("source_compounds", "Distinct compound IDs"),
        ("structure_records", "Compound/batch records"),
        ("observations", "Assay observations"),
    ):
        counts = data[key]
        both = counts["both"]["count"]
        totals.append(
            {
                "Population": label,
                "Left": both + counts["left_only"]["count"],
                "Right": both + counts["right_only"]["count"],
                "Shared": both,
            }
        )
    sides = " · ".join(
        f"{side.capitalize()} ({data[f'{side}_label']})"
        for side in ("left", "right")
        if data.get(f"{side}_label")
    )
    caption = "Totals across both saved selections" + (f" · {sides}" if sides else "")
    artifacts = [table(totals, caption=caption)]
    summary = data.get("comparison_map")
    if handoffs:
        artifacts.extend(_handoff_tables(data))
    elif summary:
        artifacts.extend(_comparison_grid(summary))
    receipt = {
        key: data[key]
        for key in (
            "session_id",
            "run_id",
            "dataset_ref",
            "map_ref",
            "left_ref",
            "right_ref",
            "left_membership_sha256",
            "right_membership_sha256",
        )
    }
    receipt.update({key: data[key] for key in ("left_label", "right_label") if data.get(key)})
    if handoffs:
        for side in ("left", "right"):
            key = f"{side}_selection_sha256"
            receipt[key] = data[key]
    if summary:
        receipt["map_method"] = summary["method"]
        receipt.update(
            {
                key: summary[key]
                for key in ("projection_ref", "model_ref", "model_sha256")
                if key in summary
            }
        )
    artifacts.append(
        table(
            [{"field": key, "value": value} for key, value in receipt.items()],
            caption="Comparison provenance",
        )
    )
    counts = totals[0]
    detail = f"The left and right selections contain {counts['Left']} and {counts['Right']} distinct compound IDs. They share {counts['Shared']}."
    if handoffs:
        detail += f" The two selections occupy {_count(data['selection_nodes']['total_nodes'], 'distinct map node')}."
    elif not summary:
        detail += " Source grid coordinates are unavailable."
    args = {key: data[key] for key in ("left_ref", "right_ref")}
    tool = "explorer_compare_selections"
    if handoffs:
        tool = "explorer_compare_handoffs"
        args = {
            "left_handoff_ref": "[private local handoff]",
            "right_handoff_ref": "[private local handoff]",
        }
    session = _workbench_session(
        "ChemSpace shared selection comparison" if handoffs else "ChemSpace selection comparison",
        detail,
        tool,
        args,
        data["map_ref"],
        artifacts,
    )
    return {
        "thread_id": session.thread_id,
        "title": session.title,
        **receipt,
        "totals": totals,
        "artifacts": [item["kind"] for item in artifacts],
    }


def show_selection(selection_ref, *, include_depictions=False):
    """Fetch once through the host and save a fresh local import session for its workbench."""
    from medchaimist.tools.spec import MAX_TABLE_ROWS, table

    limit = min(MAX_TABLE_ROWS, 500)
    data = read_selection(selection_ref, 0, limit, include_depictions=include_depictions)
    tool, key = _selection_tool(selection_ref)
    # The persistent workbench transcript needs the source identity only.
    args = {
        key: selection_ref if key == "selection_ref" else "[private local handoff]",
        "cursor": 0,
        "limit": limit,
    }
    counts = data["counts"]
    plot = _region_plot(data.get("map_summary"))
    artifacts = [plot] if plot else []
    drawings = []
    depiction_receipt = {}
    if include_depictions:
        args["include_depictions"] = True
        records = data["depictions"]["records"]
        for number, record in enumerate(records, 1):
            if "data" in record:
                filename = f"drawing-{number}-{record['sha256']}.png"
                record["workspace_file"] = filename
                drawings.append((number, record, base64.b64decode(record.pop("data"))))
        depiction_receipt["depictions"] = data["depictions"]
        if records:
            columns = list(dict.fromkeys(key for record in records for key in record))
            renderer = data["depictions"]["renderer"]
            caption = f"ChemSpace source drawings in page order · {renderer['name']} {renderer['version']}"
            artifacts.append(table(records, columns=columns, caption=caption))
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
    if data.get("continuation_ref"):
        receipt["continuation_ref"] = data["continuation_ref"]
        receipt.update(
            {
                f"parent_{key}": data["derived_from"][key]
                for key in (
                    "session_id",
                    "run_id",
                    "selection_ref",
                    "selection_sha256",
                    "membership_sha256",
                )
            }
        )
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
    session = _workbench_session(
        summary, detail, tool, args, data["membership_sha256"], artifacts, drawings=drawings
    )
    return {
        "thread_id": session.thread_id,
        "title": session.title,
        **receipt,
        **depiction_receipt,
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
    area = save.add_mutually_exclusive_group(required=True)
    area.add_argument("--node", action="append", help="Map node to include (repeatable)")
    area.add_argument(
        "--region", nargs=2, metavar=("FIRST", "SECOND"), help="Opposite corners of a map rectangle"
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
    export.add_argument(
        "handoff_ref", nargs="?", help="Export-enabled link; omit for private input."
    )
    export.add_argument(
        "--continue-analysis",
        action="store_true",
        help="Accept the export as a new dataset in this writable recipient run.",
    )
    export.add_argument(
        "--compound",
        action="append",
        help="With --continue-analysis, remap the child, select this compound ID (repeatable), and export the selection.",
    )
    export.add_argument(
        "--output-dir",
        type=Path,
        help="Save verified SDF, CSV and manifest files for the export; --compound selects the narrowed export.",
    )
    reader = commands.add_parser("read", help="Reopen a selection through the native host adapter")
    reader.add_argument("selection_ref")
    reader.add_argument("--cursor", type=int, default=0)
    reader.add_argument("--limit", type=int, default=1)
    compare = commands.add_parser("compare", help="Compare saved selections on the same source map")
    compare.add_argument("left_ref")
    compare.add_argument("right_ref")
    shared_compare = commands.add_parser(
        "compare-handoffs",
        help="Compare two local handoffs from the same map; omit links for private input.",
    )
    shared_compare.add_argument("left_handoff_ref", nargs="?")
    shared_compare.add_argument("right_handoff_ref", nargs="?")
    for action in (compare, shared_compare):
        action.add_argument(
            "--show",
            action="store_true",
            help="Save the comparison to a new local MedChAImist workbench session",
        )
    show = commands.add_parser(
        "show", help="Import a saved selection into a new MedChAImist workbench session"
    )
    show.add_argument("selection_ref")
    for command in (reader, show):
        command.add_argument(
            "--include-depictions",
            action="store_true",
            help="Request verified source PNGs for up to four structure records on this page.",
        )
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
            selector = {"region": args.region} if args.region is not None else {"nodes": args.node}
            result = _call_explorer(
                "explorer_save_selection",
                {"map_ref": args.map_ref, "name": args.name, **selector},
            )
        elif args.action == "show":
            result = show_selection(args.selection_ref, include_depictions=args.include_depictions)
        elif args.action in {"compare", "compare-handoffs"}:
            handoffs = args.action == "compare-handoffs"
            result = (
                compare_handoffs(args.left_handoff_ref, args.right_handoff_ref)
                if handoffs
                else compare_selections(args.left_ref, args.right_ref)
            )
            if args.show:
                result = show_comparison(result, handoffs=handoffs)
        elif args.action == "share":
            arguments = {"selection_ref": args.selection_ref}
            if args.include_exports:
                arguments["include_exports"] = True
            result = _call_explorer("explorer_share_selection", arguments)
        elif args.action == "export-handoff":
            result = export_handoff(
                args.handoff_ref,
                args.output_dir,
                continue_analysis=args.continue_analysis,
                compounds=args.compound,
            )
        else:
            result = read_selection(
                args.selection_ref,
                args.cursor,
                args.limit,
                include_depictions=args.include_depictions,
            )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
