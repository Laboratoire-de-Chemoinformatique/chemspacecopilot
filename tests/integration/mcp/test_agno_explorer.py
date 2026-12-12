"""Native Agno MCPTools and direct scientific execution must agree across restarts."""

import asyncio
import runpy
from pathlib import Path

from cs_copilot.explorer.service import get_selection
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext


def test_agno_imports_the_reviewed_lab_files(tmp_path):
    example = Path(__file__).resolve().parents[3] / "examples" / "agno" / "explorer.py"
    explore = runpy.run_path(str(example))["explore"]
    selected = asyncio.run(explore(tmp_path, "agno-lab", lab_example=True))
    assert [(r["compound_id"], r["batch_id"]) for r in selected["compounds"]] == [
        ("LAB-001", "001"),
        ("LAB-002", "002"),
    ]
    assert [(r["value"], r["relation"], r["unit"]) for r in selected["observations"]] == [
        ("10", "=", "nM"),
        ("10", "<", "nM"),
        ("0.020", "=", "µM"),
    ]


def test_agno_mcp_reopens_exact_scientific_membership(tmp_path, monkeypatch):
    example = Path(__file__).resolve().parents[3] / "examples" / "agno" / "explorer.py"
    explore = runpy.run_path(str(example))["explore"]
    saved = asyncio.run(explore(tmp_path, "agno-interop"))
    resumed = asyncio.run(
        explore(
            tmp_path, "agno-interop", run_id=saved["run_id"], selection_ref=saved["selection_ref"]
        )
    )
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path))
    with S3.scoped_session_prefix("sessions/agno-interop"):
        run = RunContext.resume(saved["run_id"], session_id="agno-interop")
        direct = get_selection(run, saved["selection_ref"])
    for result in (saved, resumed, direct):
        assert result["membership_sha256"] == saved["membership_sha256"]
        assert [(r["compound_id"], r["batch_id"]) for r in result["compounds"]] == [
            ("A", "A1"),
            ("B", "B1"),
        ]
        assert [
            (r["observation_id"], r["relation"], r["value"], r["unit"])
            for r in result["observations"]
        ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
