"""Configure a read-only ChemSpace connection or reopen a selection using MedChAImist."""

import argparse
import json
import os
import shutil
from pathlib import Path

SERVER_NAME = "chemspace-explorer"


def server_config(workspace, session_id, run_id, command):
    """Produce the flat server map expected by MedChAImist's MCP_SERVERS_JSON."""
    executable = shutil.which(command)
    if not executable:
        raise ValueError(f"Cannot find the ChemSpace MCP executable: {command}")
    workspace = Path(workspace).expanduser().resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("The Explorer workspace must be a directory")
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": os.path.abspath(executable),
            "args": [
                "--profile",
                "explorer-readonly",
                "--session-id",
                session_id,
                "--run-id",
                run_id,
            ],
            "env": {"CHEMSPACE_WORKSPACE": str(workspace), "USE_S3": "false"},
            "agents": ["chemist"],
        }
    }


def read_selection(selection_ref, cursor, limit):
    """Use the same MedChAImist tool loader and wrapper as the workbench."""
    from medchaimist.tools.mcp.client import load_mcp_tools

    for tool in load_mcp_tools():
        if (
            tool.name == "explorer_get_selection"
            and (tool.metadata or {}).get("mcp_server") == SERVER_NAME
        ):
            answer = tool.invoke({"selection_ref": selection_ref, "cursor": cursor, "limit": limit})
            if answer.get("error"):
                raise RuntimeError(answer["error"])
            result = json.loads(answer["details"])
            if result.get("status") != "success":
                raise RuntimeError(f"ChemSpace could not open the selection: {result.get('error')}")
            return result["data"]
    raise RuntimeError("MedChAImist did not discover explorer_get_selection on chemspace-explorer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    configure = commands.add_parser("config", help="Print a local MedChAImist MCP configuration")
    configure.add_argument("--workspace", required=True, type=Path)
    configure.add_argument("--session-id", required=True)
    configure.add_argument("--run-id", required=True)
    configure.add_argument("--command", default="cscopilot-mcp", help="ChemSpace MCP executable")
    reader = commands.add_parser("read", help="Reopen a selection through the native host adapter")
    reader.add_argument("selection_ref")
    reader.add_argument("--cursor", type=int, default=0)
    reader.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.action == "config":
            result = server_config(args.workspace, args.session_id, args.run_id, args.command)
        else:
            result = read_selection(args.selection_ref, args.cursor, args.limit)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
