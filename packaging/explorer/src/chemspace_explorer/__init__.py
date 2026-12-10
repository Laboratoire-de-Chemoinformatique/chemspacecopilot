"""Console launcher for the CPU-only Explorer application."""

import os
import sys
from pathlib import Path


def main():
    """Run the private application modules without affecting other installed Python packages."""
    launcher = Path(__file__).with_name("_runtime") / "launch.py"
    os.execv(sys.executable, [sys.executable, "-I", str(launcher), *sys.argv[1:]])
