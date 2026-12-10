"""Exercise the example connection shape and optionally the native MedChAImist loader."""

import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/medchaimist/selection.py"


def config(workspace, session, run_id, server):
    output = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "config",
            "--workspace",
            str(workspace),
            "--session-id",
            session,
            "--run-id",
            run_id,
            "--command",
            str(server),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return json.loads(output.stdout)


def test_connection_pins_the_local_readonly_profile(tmp_path):
    definition = config(tmp_path, "lab", "example-run", sys.executable)
    assert list(definition) == ["chemspace-explorer"]
    spec = definition["chemspace-explorer"]
    assert spec["transport"] == "stdio"
    assert Path(spec["command"]).is_absolute()
    assert spec["args"] == [
        "--profile",
        "explorer-readonly",
        "--session-id",
        "lab",
        "--run-id",
        "example-run",
    ]
    assert spec["env"] == {"CHEMSPACE_WORKSPACE": str(tmp_path.resolve()), "USE_S3": "false"}
    assert spec["agents"] == ["chemist"]


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the MedChAImist[mcp] interpreter",
)
def test_native_medchaimist_reopens_existing_selection(tmp_path, monkeypatch):
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "chemspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = import_dataset(
        run,
        *(
            fixture.joinpath(name).read_bytes()
            for name in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    mapped = open_map(run, dataset["dataset_ref"])
    saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
    verify_native_readback(tmp_path, workspace, saved, environment=os.environ)


def verify_native_readback(tmp_path, workspace, saved, *, environment, command_prefix=()):
    """Read through the real host loader and verify the original N7 source records."""
    interpreter = shutil.which(os.environ["MEDCHAIMIST_PYTHON"])
    assert interpreter, "MEDCHAIMIST_PYTHON must point to the MedChAImist interpreter"
    server = shutil.which("cscopilot-mcp", path=str(Path(sys.executable).parent))
    assert server, "Install the ChemSpace wheel or editable package in the test interpreter"
    host_config = config(workspace, saved["session_id"], saved["run_id"], server)
    host_env = {
        **environment,
        "MCP_SERVERS_JSON": json.dumps(host_config),
        "XDG_DATA_HOME": str(tmp_path / "host-data"),
    }
    output = subprocess.run(
        [
            *command_prefix,
            os.path.abspath(interpreter),
            str(EXAMPLE),
            "read",
            saved["selection_ref"],
            "--limit",
            "3",
        ],
        env=host_env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert output.returncode == 0, output.stderr
    readback = json.loads(output.stdout)
    assert readback["session_id"] == saved["session_id"]
    assert readback["run_id"] == saved["run_id"]
    assert readback["selection_ref"] == saved["selection_ref"]
    assert readback["membership_sha256"] == saved["membership_sha256"]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in readback["compounds"]] == [
        ("A", "A1", "C[C@H](O)C(=O)O"),
        ("B", "B1", "C[C@@H](O)C(=O)O"),
    ]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"])
        for r in readback["observations"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to a MedChAImist interpreter with RDKit",
)
def test_medchaimist_upload_reader_preserves_exported_source_data(tmp_path, monkeypatch):
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.explorer.service import (
        export_selection,
        import_dataset,
        open_map,
        save_selection,
    )
    from cs_copilot.workflows import RunContext

    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "chemspace"))
    run = RunContext.create("mcp-session", session_id="lab")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = import_dataset(
        run,
        *(
            fixture.joinpath(n).read_bytes()
            for n in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    mapped = open_map(run, dataset["dataset_ref"])
    saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
    exported = export_selection(run, saved["selection_ref"])
    store = ExplorerStore(run)
    for name, ref in (
        ("structures.sdf", exported["sdf_ref"]),
        ("observations.csv", exported["csv_ref"]),
    ):
        (tmp_path / name).write_bytes(store.read(ref))
    program = """
import json
from pathlib import Path
from medchaimist.session.context import session_scope
from medchaimist.session.workspace import save_upload
from medchaimist.tools.datasets import read_dataset_snapshot
result = {}
with session_scope('chemspace-exchange'):
    for name in ('structures.sdf', 'observations.csv'):
        entry = save_upload('chemspace-exchange', name, Path(name).read_bytes())
        _, rows, digest = read_dataset_snapshot(entry.path)
        result[name] = {'rows': rows, 'sha256': digest}
print(json.dumps(result))
"""
    output = subprocess.run(
        [os.environ["MEDCHAIMIST_PYTHON"], "-c", program],
        env={**os.environ, "XDG_DATA_HOME": str(tmp_path / "host-data")},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(output.stdout)
    structures = data["structures.sdf"]
    observations = data["observations.csv"]
    assert structures["sha256"] == exported["output_sha256"]["sdf"]
    assert observations["sha256"] == exported["output_sha256"]["csv"]
    assert [(r["compound_id"], r["series_tag"], r["smiles"]) for r in structures["rows"]] == [
        ("A", "pair-A", "C[C@H](O)C(=O)O"),
        ("B", "pair-B", "C[C@@H](O)C(=O)O"),
    ]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"]) for r in observations["rows"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
