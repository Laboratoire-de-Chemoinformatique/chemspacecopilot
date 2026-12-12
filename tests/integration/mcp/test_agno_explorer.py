"""Native Agno MCPTools and direct scientific execution must agree across restarts."""

import asyncio
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.explorer.handoff import share_selection
from cs_copilot.explorer.service import get_selection, import_dataset, open_map, save_selection
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext


def test_agno_continues_a_completed_selection_in_a_new_session(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("AGNO_TELEMETRY", "false")
    with S3.scoped_session_prefix("sessions/publisher"):
        producer = RunContext.create("mcp-session", session_id="publisher")
        dataset = import_dataset(producer, *_reference_inputs())
        mapped = open_map(producer, dataset["dataset_ref"])
        parent = save_selection(producer, mapped["map_ref"], nodes=["N7"])
        inspect = share_selection(producer, parent["selection_ref"])["handoff_ref"]
        share = share_selection(producer, parent["selection_ref"], include_exports=True)
        producer.complete()
    owner = workspace / "sessions" / "publisher"

    def owner_files():
        return {
            p: hashlib.sha256(p.read_bytes()).hexdigest() for p in owner.rglob("*") if p.is_file()
        }

    before = owner_files()
    script = Path(__file__).resolve().parents[3] / "examples/agno/explorer.py"
    command = [
        sys.executable,
        str(script),
        "--workspace",
        str(workspace),
        "--continue-handoff",
        "--compound",
        "A",
    ]
    for session, link in (("viewer", inspect), ("analyst", share["handoff_ref"])):
        process = subprocess.run(
            [*command, "--session-id", session],
            input=link + "\n",
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=90,
        )
        assert link not in process.stdout + process.stderr
        if session == "viewer":
            assert process.returncode != 0
            assert "export" in process.stderr.lower()
        else:
            assert process.returncode == 0, process.stderr
            result = json.loads(process.stdout)
    assert before == owner_files()
    child = result["selection"]
    assert child["session_id"] == "analyst"
    assert child["dataset_ref"] == result["dataset_ref"] != dataset["dataset_ref"]
    assert child["map_ref"] != mapped["map_ref"]
    assert [(row["compound_id"], row["batch_id"], row["smiles"]) for row in child["compounds"]] == [
        ("A", "A1", parent["compounds"][0]["smiles"])
    ]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"]) for r in child["observations"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM")]
    assert result["export"]["counts"] == child["counts"]
    assert result["continuation_ref"] and len(result["snapshot_sha256"]) == 64


def test_agno_compares_two_shared_selections_from_a_fresh_session(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("AGNO_TELEMETRY", "false")
    with S3.scoped_session_prefix("sessions/original"):
        producer = RunContext.create("mcp-session", session_id="original")
        dataset = import_dataset(producer, *_reference_inputs())
        mapped = open_map(producer, dataset["dataset_ref"])
        left = save_selection(producer, mapped["map_ref"], nodes=["N7"])
        right = save_selection(producer, mapped["map_ref"], compounds=["B", "C"])
        links = [
            share_selection(producer, x["selection_ref"])["handoff_ref"] for x in (left, right)
        ]
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[3] / "examples/agno/explorer.py"),
        "--workspace",
        str(workspace),
        "--session-id",
        "new-reader",
        "--compare-handoffs",
    ]
    process = subprocess.run(
        command,
        input="\n".join(links) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert all(link not in process.stdout + process.stderr for link in links)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["structure_records"]["both"] == {"count": 1, "preview": [["B", "B1"]]}
    assert result["observations"]["both"] == {"count": 1, "preview": ["r03"]}
    assert result["left_membership_sha256"] == left["membership_sha256"]
    assert result["right_membership_sha256"] == right["membership_sha256"]
    assert {row["node"] for row in result["selection_nodes"]["nodes"]} == {"N3", "N7"}


def test_agno_reopens_the_saved_region(tmp_path):
    example = Path(__file__).resolve().parents[3] / "examples" / "agno" / "explorer.py"
    explore = runpy.run_path(str(example))["explore"]
    saved = asyncio.run(explore(tmp_path, "region-study", region=["N7", "N3"]))
    reopened = asyncio.run(
        explore(
            tmp_path,
            "region-study",
            run_id=saved["run_id"],
            selection_ref=saved["selection_ref"],
            structures_dir=tmp_path / "drawings",
        )
    )
    assert reopened["region"] == saved["region"] == ["N3", "N7"]
    assert reopened["membership_sha256"] == saved["membership_sha256"]
    records = reopened["depictions"]["records"]
    assert [(rec["compound_id"], rec["batch_id"]) for rec in records] == [
        ("A", "A1"),
        ("B", "B1"),
        ("C", "C1"),
    ]
    assert records[0]["sha256"] != records[1]["sha256"]
    for rec in records:
        data = (tmp_path / "drawings" / rec["filename"]).read_bytes()
        assert (
            data.startswith(b"\x89PNG\r\n\x1a\n")
            and hashlib.sha256(data).hexdigest() == rec["sha256"]
        )
        assert "data" not in rec
    assert "&lt; 10 nM" in (tmp_path / "drawings" / "index.html").read_text()
    assert [(row["compound_id"], row["batch_id"]) for row in reopened["compounds"]] == [
        ("A", "A1"),
        ("B", "B1"),
        ("C", "C1"),
    ]
    assert [
        (row["observation_id"], row["relation"], row["value"], row["unit"])
        for row in reopened["observations"]
    ] == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
        ("r04", "=", "0.05", "µM"),
    ]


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
        second = save_selection(run, saved["map_ref"], compounds=["B", "C"])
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
    compared = asyncio.run(
        explore(
            tmp_path,
            "agno-interop",
            run_id=saved["run_id"],
            selection_ref=saved["selection_ref"],
            compare_with=second["selection_ref"],
        )
    )
    assert compared["source_compounds"]["both"] == {"count": 1, "preview": ["B"]}
    assert compared["observations"]["left_only"]["preview"] == ["r01", "r02"]
    assert compared["left_membership_sha256"] == saved["membership_sha256"]
    assert compared["right_membership_sha256"] == second["membership_sha256"]
    node = next(cell for cell in compared["comparison_map"]["cells"] if cell["node"] == "N7")
    assert (node["left_compounds"], node["right_compounds"], node["both_compounds"]) == (2, 1, 1)
