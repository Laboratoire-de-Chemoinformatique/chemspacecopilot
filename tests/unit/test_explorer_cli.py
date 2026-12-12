import csv
import hashlib
import json
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest
from rdkit import Chem

from cs_copilot.commands import main


def test_cli_handoff_between_working_directories_and_downloads(tmp_path):
    workspace = tmp_path / "workspace"
    first = tmp_path / "one"
    first.mkdir()
    second = tmp_path / "two"
    second.mkdir()
    env = {
        **os.environ,
        "USE_S3": "false",
        "CHEMSPACE_WORKSPACE": str(workspace),
        "SESSION_ID": "chemist",
    }

    def call(*args, cwd=first):
        proc = subprocess.run(
            [sys.executable, "-m", "cs_copilot.commands", "explorer", *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    dataset = call("import", "--reference")
    mapped = call("map", "--dataset", dataset["dataset_ref"], "--figure", "map.png")
    assert (first / "map.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    selected = call("save", "--map", mapped["map_ref"], "--node", "N7")
    resumed = call("get", "--selection", selected["selection_ref"], "--limit", "1", cwd=second)
    assert resumed["session_id"] == "chemist" and resumed["run_id"] == dataset["run_id"]
    assert resumed["membership_sha256"] == selected["membership_sha256"]
    assert resumed["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    assert len(resumed["observations"]) == 1 and resumed["next_cursor"] == 1
    selection = selected["selection_ref"]
    compared = call("compare", "--left", selection, "--right", selection, cwd=second)
    assert compared["observations"]["both"]["count"] == 3
    bundle = second / "bundle"
    exported = call("export", "--selection", selection, "--output-dir", str(bundle), cwd=second)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    assert manifest["selection_ref"] == selection and exported["csv_ref"] == manifest["csv_ref"]
    sdf = Path(exported["downloaded"]["sdf_ref"])
    assert hashlib.sha256(sdf.read_bytes()).hexdigest() == manifest["output_sha256"]["sdf"]
    assert [mol.GetProp("series_tag") for mol in Chem.SDMolSupplier(str(sdf))] == [
        "pair-A",
        "pair-B",
    ]
    with (bundle / "observations.csv").open(newline="", encoding="utf-8") as handle:
        assert [r["observation_id"] for r in csv.DictReader(handle)] == ["r01", "r02", "r03"]
    assert not (first / "data").exists() and not (second / "data").exists()


def test_workspace_override_restored_and_conflicting_output_preserved(
    tmp_path, monkeypatch, capsys
):
    from cs_copilot.storage import S3

    root = tmp_path / "override"
    original = tmp_path / "default"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(original))
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.delenv("SESSION_ID", raising=False)
    before = S3.current_prefix()

    def call(*args):
        main(["explorer", "--workspace", str(root), *args])
        return json.loads(capsys.readouterr().out)

    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    imported = call(
        "import",
        "--registry",
        str(fixture / "registry.csv"),
        "--assays",
        str(fixture / "assays.csv"),
    )
    mapped = call("map", "--dataset", imported["dataset_ref"])
    inspected = call("inspect", "--map", mapped["map_ref"], "--compound", "A")
    assert inspected["counts"]["assay_observations"] == 2
    selection = call("save", "--map", mapped["map_ref"], "--compound", "A")
    target = tmp_path / "existing"
    target.mkdir()
    (target / "structures.sdf").write_bytes(b"existing")
    with pytest.raises(SystemExit):
        call("export", "--selection", selection["selection_ref"], "--output-dir", str(target))
    assert [p.name for p in target.iterdir()] == ["structures.sdf"]
    assert (target / "structures.sdf").read_bytes() == b"existing"
    assert os.environ["CHEMSPACE_WORKSPACE"] == str(original)
    assert not original.exists()
    assert S3.current_prefix() == before
    assert imported["session_id"] == "explorer"


def test_doctor_and_context_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.delenv("CHEMSPACE_WORKSPACE", raising=False)
    main(["doctor", "--workspace", str(tmp_path / "workspace")])
    report = json.loads(capsys.readouterr().out)
    assert (
        report["workspace_writable"]
        and report["rdkit_installed"]
        and report["storage_backend"] == "local"
    )
    assert "CHEMSPACE_WORKSPACE" not in os.environ
    for args, message in [
        (["import", "--registry", "unused.csv"], "--assays is required"),
        (["get", "--selection", "unqualified"], "Expected a cscopilot"),
        (["get", "--selection", "cscopilot://runs/a/artifacts/x", "--run-id", "b"], "same run"),
    ]:
        with pytest.raises(SystemExit):
            main(["explorer", *args, "--workspace", str(tmp_path)])
        assert message in capsys.readouterr().err


def test_preview_reads_mapped_source_without_workspace_and_guards_import(
    tmp_path, monkeypatch, capsys
):
    registry = tmp_path / "registry.csv"
    assays = tmp_path / "assays.csv"
    mapping_file = tmp_path / "mapping.json"
    registry.write_text("Vendor ID,batch_id,smiles\n0007,B01,CCO\n", encoding="utf-8")
    assays.write_text(
        "observation_id,Vendor ID,batch_id,assay_id,endpoint,relation,Reported value,unit\nobs1,0007,B01,Lab,IC50,<,0.050,µM\n",
        encoding="utf-8",
    )
    mapping_file.write_text(
        json.dumps(
            {
                "registry": {"compound_id": "Vendor ID"},
                "assays": {"compound_id": "Vendor ID", "value": "Reported value"},
            }
        ),
        encoding="utf-8",
    )
    source_args = ["--registry", str(registry), "--assays", str(assays)]
    mapped_args = [*source_args, "--column-mapping", str(mapping_file)]
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "private"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("SESSION_ID", "unusable/session")
    monkeypatch.setenv("USE_S3", "true")

    def call(*args):
        main(["explorer", *args])
        return json.loads(capsys.readouterr().out)

    missing = call("preview", *source_args)
    assert not missing["ready"] and missing["issues"] and missing["preview_sha256"] is None
    ready = call("preview", *mapped_args)
    assert ready["ready"] and not ready["issues"]
    assert ready["effective_mapping"]["registry"]["compound_id"] == "Vendor ID"
    assert ready["sample"]["compounds"][0]["compound_id"] == "0007"
    row = ready["sample"]["observations"][0]
    assert (row["relation"], row["value"], row["unit"]) == ("<", "0.050", "µM")
    digest = ready["preview_sha256"]
    assert len(digest) == 64 and call("preview", "--reference")["ready"]
    assert not workspace.exists() and set(tmp_path.iterdir()) == {registry, assays, mapping_file}

    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("SESSION_ID", "reviewer")
    imported = call("import", *mapped_args, "--expected-preview-sha256", digest)
    assert imported["preview_sha256"] == digest and imported["counts"] == ready["counts"]
    assays.write_bytes(assays.read_bytes().replace(b"0.050", b"0.025"))
    stale_workspace = tmp_path / "stale"
    with pytest.raises(SystemExit) as stale:
        call(
            "import",
            *mapped_args,
            "--expected-preview-sha256",
            digest,
            "--workspace",
            str(stale_workspace),
        )
    assert stale.value.code == 1 and "preview" in capsys.readouterr().err.lower()
    assert not stale_workspace.exists()


@pytest.mark.parametrize(
    "raw, error", [("null", "JSON object"), ('{"registry": {}, "registry": {}}', "Duplicate field")]
)
def test_column_mapping_file_reports_ambiguous_json(tmp_path, capsys, raw, error):
    mapping = tmp_path / "mapping.json"
    mapping.write_text(raw, encoding="utf-8")
    with pytest.raises(SystemExit) as invalid:
        main(["explorer", "preview", "--reference", "--column-mapping", str(mapping)])
    assert invalid.value.code == 1 and error in capsys.readouterr().err
