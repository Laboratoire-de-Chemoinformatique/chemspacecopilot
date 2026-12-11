"""Exercise a packaged Explorer from an empty cwd using only its installed command."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from rdkit import Chem


def smoke(command: str, full_cli: str | None = None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        first, second = root / "first", root / "second"
        first.mkdir()
        second.mkdir()
        env = {
            **os.environ,
            "CHEMSPACE_WORKSPACE": str(root / "workspace"),
            "SESSION_ID": "release-smoke",
            "USE_S3": "false",
        }
        env.pop("PYTHONPATH", None)

        def run(*args, cwd=first, executable=command):
            result = subprocess.run(
                [executable, *args], check=True, cwd=cwd, env=env, stdout=subprocess.PIPE, text=True
            )
            return json.loads(result.stdout)

        doctor = run("doctor")
        assert doctor["distribution"] == "cs-copilot-explorer" and doctor["workspace_writable"]
        dataset = run("import", "--reference")
        mapped = run(
            "map",
            "--dataset",
            dataset["dataset_ref"],
            "--figure",
            "reference.png",
            "--html",
            "reference.html",
        )
        assert (first / "reference.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert "N7" in (first / "reference.html").read_text(encoding="utf-8")
        saved = run("save", "--map", mapped["map_ref"], "--node", "N7", "--name", "Stereo pair")
        ref = saved["selection_ref"]
        # An installed provider is optional. When supplied, test calculation before backup
        # and remove the executable from the reader's environment before restoring.
        analysis_ref = None
        if installed_provider := os.getenv("CHEMSPACE_TEST_MEDCHAIMIST"):
            env["CHEMSPACE_MEDCHAIMIST"] = installed_provider
            result = run("analyze", "--selection", ref)
            assert result["membership_sha256"] == saved["membership_sha256"]
            assert [
                (r["compound_id"], r["batch_id"], r["mw"]) for r in result["properties"]["records"]
            ] == [
                ("A", "A1", 90.1),
                ("B", "B1", 90.1),
            ]
            analysis_ref = result["analysis_ref"]
            env["CHEMSPACE_MEDCHAIMIST"] = str(root / "absent-provider")
        # All writers have exited. Restore to a new root with the original path absent.
        # This catches stored absolute filenames that a same-workspace restart would miss.
        backup = root / "cold-backup"
        Path(env["CHEMSPACE_WORKSPACE"]).rename(backup)
        restored = root / "restored-workspace"
        shutil.copytree(backup, restored)
        env["CHEMSPACE_WORKSPACE"] = str(restored)
        resumed = run("get", "--selection", ref, "--html", "selection.html", cwd=second)
        assert resumed["run_id"] == saved["run_id"] and resumed["selection_ref"] == ref
        assert resumed["dataset_ref"] == dataset["dataset_ref"]
        assert resumed["map_ref"] == mapped["map_ref"]
        assert resumed["membership_sha256"] == saved["membership_sha256"]
        if analysis_ref:
            assert resumed["analysis_ref"] == analysis_ref
            assert resumed["properties"]["operation"] == "mol_properties"
            assert "MedChAImist" in (second / "selection.html").read_text(encoding="utf-8")
        bound = resumed["measurement_evidence"]["r02"]
        assert (bound["normalized_value"], bound["normalized_relation"]) == (8.0, ">")
        assert "r02" in (second / "selection.html").read_text(encoding="utf-8")
        if full_cli:
            full = run("explorer", "get", "--selection", ref, cwd=second, executable=full_cli)
            assert full["membership_sha256"] == saved["membership_sha256"]
            if analysis_ref:
                assert full["analysis_ref"] == analysis_ref
        exported = run("export", "--selection", ref, "--output-dir", "result", cwd=second)
        output = second / "result"
        sdf, assays = output / "structures.sdf", output / "observations.csv"
        for kind, path in (("sdf", sdf), ("csv", assays)):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == exported["output_sha256"][kind]
        with assays.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [(r["observation_id"], r["relation"], r["value"], r["unit"]) for r in rows] == [
            ("r01", "=", "10", "nM"),
            ("r02", "<", "10", "nM"),
            ("r03", "=", "20", "nM"),
        ]
        mols = list(Chem.SDMolSupplier(str(sdf)))
        assert [mol.GetProp("compound_id") for mol in mols] == ["A", "B"]
        assert [mol.GetProp("series_tag") for mol in mols] == ["pair-A", "pair-B"]
        assert len({Chem.MolToSmiles(mol) for mol in mols}) == 2
        print(
            "Verified installed Explorer import, PNG, named selection, cold restore and CSV/SDF export."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="chemspace-explorer")
    parser.add_argument(
        "--full-cli", help="Also reopen the saved selection with a full cscopilot executable."
    )
    args = parser.parse_args()
    smoke(args.command, args.full_cli)
