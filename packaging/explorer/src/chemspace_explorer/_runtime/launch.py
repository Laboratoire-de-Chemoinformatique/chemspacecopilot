"""Isolated entry point. The parent package owns every file below this directory."""

import sys
from importlib.util import find_spec
from pathlib import Path


def run():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    command, *args = sys.argv[1:]
    if command == "mcp":
        if find_spec("mcp") is None:
            raise SystemExit(
                "The Explorer MCP server needs the optional MCP extra. "
                "Install 'cs-copilot-explorer[mcp]' in this environment."
            )
        from cs_copilot.mcp.__main__ import main

        main(args, explorer_only=True, prog="chemspace-explorer-mcp")
        return

    from cs_copilot.commands import main

    args = args or ["demo"]
    if args[0] not in {"demo", "doctor", "explorer", "setup"}:
        args = ["explorer", *args]
    main(args, program="chemspace-explorer", distribution="cs-copilot-explorer")


if __name__ == "__main__":
    run()
