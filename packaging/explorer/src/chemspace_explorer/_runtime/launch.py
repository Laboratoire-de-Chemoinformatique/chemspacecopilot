"""Isolated entry point. The parent package owns every file below this directory."""

import sys
from pathlib import Path


def run():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cs_copilot.commands import main

    args = sys.argv[1:] or ["demo"]
    if args[0] not in {"demo", "doctor", "explorer"}:
        args = ["explorer", *args]
    main(args, program="chemspace-explorer", distribution="cs-copilot-explorer")


if __name__ == "__main__":
    run()
