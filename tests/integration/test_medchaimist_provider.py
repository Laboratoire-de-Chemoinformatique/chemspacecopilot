"""ChemSpace-first end-to-end check against an installed stock MedChAImist release."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(
    not os.getenv("CHEMSPACE_TEST_MEDCHAIMIST"),
    reason="Set CHEMSPACE_TEST_MEDCHAIMIST to the installed MedChAImist CLI",
)
def test_saved_selection_properties_survive_a_fresh_process(tmp_path):
    cli = shutil.which("cscopilot", path=str(Path(sys.executable).parent))
    assert cli, "Install ChemSpace with its CLI in the test environment"
    env = {
        **os.environ,
        "CHEMSPACE_WORKSPACE": str(tmp_path / "workspace"),
        "SESSION_ID": "chemist",
        "USE_S3": "false",
        "CHEMSPACE_MEDCHAIMIST": os.environ["CHEMSPACE_TEST_MEDCHAIMIST"],
    }
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    def call(*args, cwd=first):
        output = subprocess.run(
            [cli, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=150
        )
        assert output.returncode == 0, output.stderr
        return json.loads(output.stdout)

    saved = call("demo", "--node", "N7", "--html", "original.html", "--json")
    ref = saved["selection_ref"]
    computed = call("explorer", "analyze", "--selection", ref, "--html", "properties.html")
    # Resolving a persisted result works even when the provider is unavailable.
    env["CHEMSPACE_MEDCHAIMIST"] = str(tmp_path / "absent")
    reopened = call("explorer", "get", "--selection", ref, "--html", "resumed.html", cwd=second)
    assert reopened["analysis_ref"] == computed["analysis_ref"]
    assert reopened["membership_sha256"] == saved["membership_sha256"]
    assert (first / "properties.html").read_bytes() == (second / "resumed.html").read_bytes()
    properties = reopened["properties"]
    assert properties["provider"] == "MedChAImist" and properties["version"]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in properties["records"]] == [
        ("A", "A1", "C[C@H](O)C(=O)O"),
        ("B", "B1", "C[C@@H](O)C(=O)O"),
    ]
    for row in properties["records"]:
        assert row["mw"] == pytest.approx(90.08, abs=0.06)
        assert row["logp"] == pytest.approx(-0.55, abs=0.01)
        assert (row["hbd"], row["hba"]) == (2, 2)
    assert [(r["observation_id"], r["relation"]) for r in reopened["observations"]] == [
        ("r01", "="),
        ("r02", "<"),
        ("r03", "="),
    ]
