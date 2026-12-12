"""Console launchers for the CPU-only Explorer distribution."""

import os
import sys
from pathlib import Path


def _launch(command):
    launcher = Path(__file__).with_name("_runtime") / "launch.py"
    os.execv(sys.executable, [sys.executable, "-I", str(launcher), command, *sys.argv[1:]])


def main():
    """Run the local application with its private copy of the shared sources."""
    _launch("cli")


def mcp_main():
    """Serve the Explorer profiles from the same private runtime as the local CLI."""
    _launch("mcp")
