"""Run the Explorer through Agno MCPTools without model credentials.

From the installed project environment:

    python examples/agno/explorer.py --workspace ./lab --session-id study

Use the returned run_id and selection_ref to reopen the same records:

    python examples/agno/explorer.py --workspace ./lab --session-id study \
        --run-id RUN_ID --selection-ref SELECTION_REF

A lab agent can attach the connected toolkit to its own Agent. This example
calls its registered Agno entrypoints directly so the handoff is repeatable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from getpass import getpass
from pathlib import Path

from agno.agent import Agent
from agno.tools.mcp import MCPTools
from mcp import StdioServerParameters

from cs_copilot.storage import validate_identifier


async def explore(
    workspace: Path,
    session_id: str,
    *,
    run_id: str | None = None,
    selection_ref: str | None = None,
    compare_with: str | None = None,
    compare_handoffs: tuple[str, str] | None = None,
    continue_handoff: str | None = None,
    compounds: list[str] | None = None,
    lab_example: bool = False,
    region: list[str] | None = None,
    structures_dir: Path | None = None,
) -> dict:
    if (continue_handoff is None) != (compounds is None) or compounds == []:
        raise ValueError("Continuing a handoff requires at least one compound ID")
    if compare_handoffs is not None and continue_handoff is not None:
        raise ValueError("Choose one handoff operation")
    if (compare_handoffs is not None or continue_handoff is not None) and (
        run_id or selection_ref or compare_with or region or structures_dir or lab_example
    ):
        raise ValueError("Open shared selections in a fresh recipient session")
    if (run_id is None) != (selection_ref is None):
        raise ValueError("Resume requires both a run ID and a selection reference")
    if lab_example and run_id:
        raise ValueError("Use --lab-example when starting a new run")
    if region is not None and selection_ref is not None:
        raise ValueError("Use --region when saving a selection in a new run")
    if compare_with and not selection_ref:
        raise ValueError("Comparison requires --run-id, --selection-ref and --compare-with")
    if structures_dir is not None and compare_with is not None:
        raise ValueError("Use --structures-dir with one selection")
    workspace = workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    profile = "explorer-readonly" if run_id or compare_handoffs is not None else "explorer"
    args = [
        "-m",
        "cs_copilot.mcp",
        "--transport",
        "stdio",
        "--profile",
        profile,
        "--session-id",
        session_id,
    ]
    if run_id:
        args.extend(["--run-id", run_id])
    if compare_handoffs is not None or continue_handoff is not None:
        args.append("--local-handoffs")
    storage = workspace
    if run_id:
        # Older versions of this example used a cwd-relative "data" directory.
        ledger = Path(
            "sessions",
            validate_identifier(session_id),
            "workflows",
            validate_identifier(run_id),
            "events",
            "00000001.jsonl",
        )
        if not (workspace / ledger).is_file() and (workspace / "data" / ledger).is_file():
            storage = workspace / "data"
    env = {"CHEMSPACE_WORKSPACE": str(storage), "USE_S3": "false"}
    server = StdioServerParameters(command=sys.executable, args=args, cwd=str(workspace), env=env)
    async with MCPTools(server_params=server, timeout_seconds=90) as toolkit:
        agent = Agent(name="Explorer lab client", tools=[toolkit], telemetry=False)

        async def call(name: str, **arguments) -> dict:
            result = await toolkit.functions[name].entrypoint(agent=agent, **arguments)
            try:
                # Agno appends an acknowledgement to the JSON text for each native MCP image.
                if result.images:
                    envelope, _ = json.JSONDecoder().raw_decode(result.content.lstrip())
                else:
                    envelope = json.loads(result.content)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(f"{name} did not return an Explorer result") from exc
            if envelope["status"] != "success":
                raise RuntimeError(f"{name} failed: {envelope['error']}")
            if arguments.get("include_depictions"):
                from cs_copilot.explorer.structure_downloads import save_structure_page

                images = result.images or []
                if any(
                    im.mime_type != "image/png" or not isinstance(im.content, bytes)
                    for im in images
                ):
                    raise ValueError("Expected original structure drawings as native PNG images")
                return save_structure_page(
                    envelope["data"], structures_dir, images=[im.content for im in images]
                )
            return envelope["data"]

        async def read_selection(ref):
            options = {"include_depictions": True} if structures_dir is not None else {}
            return await call("explorer_get_selection", selection_ref=ref, **options)

        if compare_handoffs is not None:
            left, right = compare_handoffs
            return await call(
                "explorer_compare_handoffs", left_handoff_ref=left, right_handoff_ref=right
            )
        if continue_handoff is not None:
            child = await call(
                "explorer_export_handoff", handoff_ref=continue_handoff, continue_analysis=True
            )
            mapped = await call("explorer_open_map", dataset_ref=child["dataset_ref"])
            selected = await call(
                "explorer_save_selection", map_ref=mapped["map_ref"], compounds=compounds
            )
            exported = await call(
                "explorer_export_selection", selection_ref=selected["selection_ref"]
            )
            return {
                "dataset_ref": child["dataset_ref"],
                "continuation_ref": child["continuation_ref"],
                "snapshot_sha256": child["snapshot_sha256"],
                "selection": selected,
                "export": exported,
            }
        if compare_with is not None:
            return await call(
                "explorer_compare_selections", left_ref=selection_ref, right_ref=compare_with
            )
        if selection_ref is not None:
            return await read_selection(selection_ref)
        if lab_example:
            folder = Path(__file__).resolve().parents[1] / "lab-import"
            sources = {
                "registry_csv": {"text": (folder / "registry.csv").read_bytes().decode("utf-8")},
                "assays_csv": {"text": (folder / "assays.csv").read_bytes().decode("utf-8")},
                "column_mapping": json.loads((folder / "columns.json").read_text(encoding="utf-8")),
            }
            preview = await call("explorer_preview_import", **sources)
            if not preview["ready"]:
                raise ValueError(f"Review the example mapping: {preview['issues']}")
            sources["expected_preview_sha256"] = preview["preview_sha256"]
            selector = {"compounds": ["LAB-001", "LAB-002"]}
        else:
            sources = {"example": "explorer-v1"}
            selector = {"nodes": ["N7"]}
        if region is not None:
            selector = {"region": region}
        dataset = await call("explorer_import_dataset", **sources)
        mapped = await call("explorer_open_map", dataset_ref=dataset["dataset_ref"])
        saved = await call("explorer_save_selection", map_ref=mapped["map_ref"], **selector)
        return await read_selection(saved["selection_ref"]) if structures_dir is not None else saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-id", default="study")
    parser.add_argument("--run-id")
    parser.add_argument(
        "--lab-example", action="store_true", help="Preview and import the mapped lab CSV example"
    )
    parser.add_argument("--selection-ref")
    parser.add_argument(
        "--structures-dir",
        type=Path,
        help="Save this selection's native PNG drawings, offline HTML and checksum index",
    )
    parser.add_argument(
        "--region",
        nargs=2,
        metavar=("CORNER", "OPPOSITE"),
        help="Save the inclusive rectangle between two map nodes",
    )
    parser.add_argument(
        "--compare-with", help="Compare with a second saved selection on the same map"
    )
    shared = parser.add_mutually_exclusive_group()
    shared.add_argument(
        "--compare-handoffs",
        action="store_true",
        help="Compare two local handoff links in a fresh read-only session. Enter them at the prompts or supply one per line on standard input.",
    )
    shared.add_argument(
        "--continue-handoff",
        action="store_true",
        help="Open an export-enabled handoff in a fresh session, then map and export the requested compounds.",
    )
    parser.add_argument(
        "--compound", action="append", help="Source compound ID to retain (repeatable)"
    )
    args = parser.parse_args()
    handoffs = None
    continuation = None
    if args.continue_handoff != bool(args.compound):
        parser.error("Use --continue-handoff with one or more --compound options")
    if args.compare_handoffs or args.continue_handoff:
        labels = (
            ("Left handoff link", "Right handoff link")
            if args.compare_handoffs
            else ("Export-enabled handoff link",)
        )
        if sys.stdin.isatty():
            lines = [getpass(label + ": ") for label in labels]
        else:
            lines = sys.stdin.read().splitlines()
        if len(lines) != len(labels) or not all(lines):
            parser.error(f"Supply {len(labels)} local handoff link(s), one per line")
        if args.compare_handoffs:
            handoffs = (lines[0], lines[1])
        else:
            continuation = lines[0]
    result = asyncio.run(
        explore(
            args.workspace,
            args.session_id,
            run_id=args.run_id,
            selection_ref=args.selection_ref,
            compare_with=args.compare_with,
            compare_handoffs=handoffs,
            continue_handoff=continuation,
            compounds=args.compound,
            lab_example=args.lab_example,
            region=args.region,
            structures_dir=args.structures_dir,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
