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
        # macOS temp paths can start with /var -> /private/var. Pass the same
        # physical workspace to the CLI and to the run-completion subprocess.
        root = Path(directory).resolve(strict=True)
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
        second_selection = run(
            "save", "--map", mapped["map_ref"], "--compound", "B", "--compound", "C"
        )
        rectangle = run("save", "--map", mapped["map_ref"], "--region", "N8", "N4")
        ref = saved["selection_ref"]
        # All writers have exited. Restore to a new root with the original path absent.
        # This catches stored absolute filenames that a same-workspace restart would miss.
        backup = root / "cold-backup"
        Path(env["CHEMSPACE_WORKSPACE"]).rename(backup)
        restored = root / "restored-workspace"
        shutil.copytree(backup, restored)
        env["CHEMSPACE_WORKSPACE"] = str(restored)
        resumed = run(
            "get",
            "--selection",
            ref,
            "--html",
            "selection.html",
            "--structures-dir",
            "drawings",
            cwd=second,
        )
        assert resumed["run_id"] == saved["run_id"] and resumed["selection_ref"] == ref
        assert resumed["dataset_ref"] == dataset["dataset_ref"]
        assert resumed["map_ref"] == mapped["map_ref"]
        assert resumed["membership_sha256"] == saved["membership_sha256"]
        bound = resumed["measurement_evidence"]["r02"]
        assert (bound["normalized_value"], bound["normalized_relation"]) == (8.0, ">")
        assert "r02" in (second / "selection.html").read_text(encoding="utf-8")
        pictures = resumed["depictions"]["records"]
        assert [(r["compound_id"], r["batch_id"]) for r in pictures] == [("A", "A1"), ("B", "B1")]
        assert pictures[0]["sha256"] != pictures[1]["sha256"]
        for record in pictures:
            png = (second / "drawings" / record["filename"]).read_bytes()
            assert hashlib.sha256(png).hexdigest() == record["sha256"]
        contact_sheet = (second / "drawings" / "index.html").read_text(encoding="utf-8")
        assert contact_sheet.count("data:image/png;base64,") == 2 and "&lt; 10 nM" in contact_sheet
        reopened_region = run(
            "get", "--selection", rectangle["selection_ref"], "--html", "region.html", cwd=second
        )
        assert reopened_region["region"] == ["N4", "N8"]
        assert reopened_region["membership_sha256"] == resumed["membership_sha256"]
        assert reopened_region["observations"] == resumed["observations"]
        assert "N4 to N8" in (second / "region.html").read_text(encoding="utf-8")
        if full_cli:
            full = run("explorer", "get", "--selection", ref, cwd=second, executable=full_cli)
            assert full["membership_sha256"] == saved["membership_sha256"]
        comparison = run(
            "compare",
            "--left",
            ref,
            "--right",
            second_selection["selection_ref"],
            "--figure",
            "comparison.png",
            cwd=second,
        )
        assert comparison["left_membership_sha256"] == saved["membership_sha256"]
        assert comparison["right_membership_sha256"] == second_selection["membership_sha256"]
        assert comparison["source_compounds"]["both"] == {"count": 1, "preview": ["B"]}
        assert comparison["observations"]["right_only"]["preview"] == ["r04"]
        assert comparison["comparison_map"]["scale_max"] == 2
        assert (second / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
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
        # The CPU CLI works with completed runs from the workflow runtime. Complete
        # this test fixture using the copy shipped in exactly the wheel under test.
        subprocess.run(
            [
                doctor["executable"],
                "-I",
                "-c",
                "import sys; from pathlib import Path; import chemspace_explorer; "
                "sys.path.insert(0, str(Path(chemspace_explorer.__file__).parent / '_runtime')); "
                "from cs_copilot.workflows import RunContext; "
                "RunContext.load(sys.argv[1], session_id=sys.argv[2]).complete()",
                saved["run_id"],
                saved["session_id"],
            ],
            cwd=second,
            env=env,
            check=True,
        )
        arguments = (
            "continue",
            "--session-id",
            saved["session_id"],
            "--selection",
            ref,
            "--child-run-id",
            "stereo-followup",
        )
        child = run(*arguments, cwd=second)
        assert child["counts"] == saved["counts"] and child["source"]["selection_ref"] == ref
        child_map = run("map", "--dataset", child["dataset_ref"], cwd=second)
        child_a = run("save", "--map", child_map["map_ref"], "--compound", "A", cwd=second)
        assert [(r["observation_id"], r["relation"]) for r in child_a["observations"]] == [
            ("r01", "="),
            ("r02", "<"),
        ]
        child_export = run("export", "--selection", child_a["selection_ref"], cwd=second)
        assert child_export["counts"]["assay_observations"] == 2
        assert run(*arguments, cwd=first) == child
        if full_cli:
            assert run("explorer", *arguments, cwd=first, executable=full_cli) == child
        print(
            "Verified installed Explorer import, map, region, cold restore, selection comparison PNG, "
            "CSV/SDF export and owner continuation from a completed selection."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="chemspace-explorer")
    parser.add_argument(
        "--full-cli", help="Also reopen the saved selection with a full cscopilot executable."
    )
    args = parser.parse_args()
    smoke(args.command, args.full_cli)
