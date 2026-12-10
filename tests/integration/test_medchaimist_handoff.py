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
    server = shutil.which("cscopilot-mcp", path=str(Path(sys.executable).parent))
    assert server, "Install the ChemSpace wheel or editable package in the test interpreter"
    host_config = config(workspace, saved["session_id"], saved["run_id"], server)
    host_env = {
        **os.environ,
        "MCP_SERVERS_JSON": json.dumps(host_config),
        "XDG_DATA_HOME": str(tmp_path / "host-data"),
    }
    output = subprocess.run(
        [
            os.environ["MEDCHAIMIST_PYTHON"],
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
