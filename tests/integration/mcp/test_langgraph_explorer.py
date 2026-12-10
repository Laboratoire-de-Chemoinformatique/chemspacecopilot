"""Opt-in real LangGraph SQLite restart against the installed ChemSpace MCP executable."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/langgraph/explorer.py"


@pytest.mark.skipif(
    not os.getenv("LANGGRAPH_PYTHON"),
    reason="Set LANGGRAPH_PYTHON to the interpreter with LangGraph and its SQLite checkpointer",
)
def test_two_processes_resume_the_same_graph_and_export_original_records(tmp_path):
    from rdkit import Chem

    interpreter = shutil.which(os.environ["LANGGRAPH_PYTHON"])
    server = shutil.which("cscopilot-mcp", path=str(Path(sys.executable).parent))
    assert interpreter, "LANGGRAPH_PYTHON must point to the example's Python environment"
    assert server, "Install the ChemSpace MCP extra in the pytest environment"
    db = tmp_path / "graph.sqlite"
    command = [
        interpreter,
        str(EXAMPLE),
        "--checkpoint",
        str(db),
        "--workspace",
        str(tmp_path / "lab"),
        "--server",
        server,
    ]
    env = {**os.environ, "LANGSMITH_TRACING": "false", "AGNO_TELEMETRY": "false"}

    def invoke(*args):
        result = subprocess.run(
            [*command, *args], env=env, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    saved = invoke("start", "--session-id", "langgraph-regression")
    assert saved["next"] == ["verify_and_export"]
    assert "manifest_ref" not in saved
    destination = tmp_path / "exports"
    resumed = invoke("resume", saved["thread_id"], "--output-dir", str(destination))
    assert resumed["next"] == []
    for key in (
        "thread_id",
        "run_id",
        "session_id",
        "dataset_ref",
        "map_ref",
        "selection_ref",
        "membership_sha256",
    ):
        assert resumed[key] == saved[key]

    assays, structures = destination / "observations.csv", destination / "structures.sdf"
    for path, key in ((assays, "csv_sha256"), (structures, "sdf_sha256")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == resumed[key]
    with assays.open(encoding="utf-8", newline="") as handle:
        assert [
            (row["observation_id"], row["relation"], row["value"], row["unit"])
            for row in csv.DictReader(handle)
        ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
    assert [
        (m.GetProp("compound_id"), m.GetProp("batch_id"), Chem.MolToSmiles(m))
        for m in Chem.SDMolSupplier(str(structures))
    ] == [("A", "A1", "C[C@H](O)C(=O)O"), ("B", "B1", "C[C@@H](O)C(=O)O")]

    # Check every historical SQLite state, including the first graph input, via LangGraph itself.
    inspect_history = """
import asyncio, json, runpy, sys
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

async def inspect():
    async with AsyncSqliteSaver.from_conn_string(sys.argv[2]) as saver:
        graph = runpy.run_path(sys.argv[1])["build_graph"](saver)
        cfg = {"configurable": {"thread_id": sys.argv[3]}}
        print(json.dumps([entry.values async for entry in graph.aget_state_history(cfg)]))
asyncio.run(inspect())
"""
    history = subprocess.run(
        [interpreter, "-c", inspect_history, str(EXAMPLE), str(db), saved["thread_id"]],
        check=True,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    checkpoints = json.loads(history.stdout)
    allowed = {
        "session_id",
        "run_id",
        "dataset_ref",
        "map_ref",
        "selection_ref",
        "membership_sha256",
        "csv_ref",
        "sdf_ref",
        "manifest_ref",
        "csv_sha256",
        "sdf_sha256",
    }
    assert len(checkpoints) >= 3
    for state in checkpoints:
        assert set(state) <= allowed
        for key, value in state.items():
            if key.endswith("_ref"):
                assert value.startswith(f"cscopilot://runs/{saved['run_id']}/artifacts/")
            elif key.endswith("_sha256"):
                assert len(value) == 64 and bytes.fromhex(value)
            else:
                assert value == saved[key]
    assert any(state.get("selection_ref") and "manifest_ref" not in state for state in checkpoints)
    assert checkpoints[0]["manifest_ref"] == resumed["manifest_ref"]
