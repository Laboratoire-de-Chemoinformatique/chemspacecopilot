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
import os
import sys
from importlib.resources import files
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
    analyze: bool = False,
    analysis_ref: str | None = None,
) -> dict:
    if (run_id is None) != (selection_ref is None):
        raise ValueError("Resume requires both a run ID and a selection reference")
    if analysis_ref and (analyze or not selection_ref):
        raise ValueError("Use analysis_ref when reading an existing selection")
    workspace = workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    profile = "explorer-readonly" if run_id and not analyze else "explorer"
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
    if analyze and os.environ.get("CHEMSPACE_MEDCHAIMIST"):
        env["CHEMSPACE_MEDCHAIMIST"] = os.environ["CHEMSPACE_MEDCHAIMIST"]
    server = StdioServerParameters(command=sys.executable, args=args, cwd=str(workspace), env=env)
    async with MCPTools(server_params=server, timeout_seconds=90) as toolkit:
        agent = Agent(name="Explorer lab client", tools=[toolkit], telemetry=False)

        async def call(name: str, **arguments) -> dict:
            result = await toolkit.functions[name].entrypoint(agent=agent, **arguments)
            try:
                envelope = json.loads(result.content)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"{name} did not return an Explorer result: {result.content}"
                ) from exc
            if envelope["status"] != "success":
                raise RuntimeError(f"{name} failed: {envelope['error']}")
            return envelope["data"]

        if selection_ref is None:
            folder = files("cs_copilot.examples").joinpath("explorer_v1")
            dataset = await call(
                "explorer_import_dataset",
                registry_csv={"text": folder.joinpath("registry.csv").read_text(encoding="utf-8")},
                assays_csv={"text": folder.joinpath("assays.csv").read_text(encoding="utf-8")},
                structures_sdf={
                    "text": folder.joinpath("structures.sdf").read_text(encoding="utf-8")
                },
            )
            mapped = await call("explorer_open_map", dataset_ref=dataset["dataset_ref"])
            saved = await call("explorer_save_selection", map_ref=mapped["map_ref"], nodes=["N7"])
            if not analyze:
                return saved
            selection_ref = saved["selection_ref"]
        if analyze:
            return await call("explorer_analyze_properties", selection_ref=selection_ref)
        return await call(
            "explorer_get_selection", selection_ref=selection_ref, analysis_ref=analysis_ref
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--session-id", default="study")
    parser.add_argument("--run-id")
    parser.add_argument("--selection-ref")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--analyze", action="store_true", help="Calculate properties with local MedChAImist"
    )
    mode.add_argument(
        "--analysis-ref", help="Read this accepted revision of the selection's properties"
    )
    args = parser.parse_args()
    result = asyncio.run(
        explore(
            args.workspace,
            args.session_id,
            run_id=args.run_id,
            selection_ref=args.selection_ref,
            analyze=args.analyze,
            analysis_ref=args.analysis_ref,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
