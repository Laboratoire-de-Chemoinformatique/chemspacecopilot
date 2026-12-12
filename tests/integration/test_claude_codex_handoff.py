"""Installed Claude Code and Codex plugins exchange an unchanged selection through ChemSpace."""

import asyncio
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pytest

from .claude_plugin_probe import save_selection
from .test_codex_medchaimist import _offline_sandbox, codex_tools, install_codex_plugin
from .test_medchaimist_handoff import verify_native_readback


def verify_pair_sdf(sdf):
    """Check the two selected structure records, stereochemistry, and source SD tags."""
    from rdkit import Chem

    structures = [
        (
            mol.GetProp("compound_id"),
            mol.GetProp("batch_id"),
            mol.GetProp("series_tag"),
            Chem.MolToSmiles(mol),
        )
        for mol in Chem.ForwardSDMolSupplier(io.BytesIO(sdf))
    ]
    assert structures == [
        ("A", "A1", "pair-A", "C[C@H](O)C(=O)O"),
        ("B", "B1", "pair-B", "C[C@@H](O)C(=O)O"),
    ]
    return structures


def verify_n7_export(sdf, assays_csv, hashes, expected_observations):
    """Check downloaded bytes against the two original SDF records and three assay rows."""
    assert hashes == {
        "sdf": hashlib.sha256(sdf).hexdigest(),
        "csv": hashlib.sha256(assays_csv).hexdigest(),
    }
    # Digests of records A/A1, B/B1 and CSV rows r01–r03 in the shipped source files.
    assert hashes == {
        "sdf": "a8384429460f75894e33421d24e4cb9e453880f8b758c58210abd78915827c00",
        "csv": "920d196def9c53381f39143e43dd1acfd759ccf937fb4e0e3927d717106060aa",
    }
    structures = verify_pair_sdf(sdf)
    assays = list(csv.DictReader(io.StringIO(assays_csv.decode("utf-8"), newline="")))
    assert assays == expected_observations
    assert [(r["observation_id"], r["relation"], r["value"], r["unit"]) for r in assays] == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
    ]
    return structures, assays


async def _verify_in_codex(command, project, env, saved):
    selection_ref = saved["selection_ref"]
    async with codex_tools(command, project, env) as (call, read_resource):
        page = await call("explorer_get_selection", selection_ref=selection_ref)
        for key in (
            "run_id",
            "session_id",
            "selection_ref",
            "map_ref",
            "dataset_ref",
            "membership_sha256",
        ):
            assert page[key] == saved[key]
        assert page["counts"] == {
            "source_compounds": 2,
            "structure_records": 2,
            "assay_observations": 3,
        }
        original_map = saved["map_ref"]
        full_map = await call("explorer_save_selection", map_ref=original_map)
        difference = await call(
            "explorer_compare_selections",
            left_ref=selection_ref,
            right_ref=full_map["selection_ref"],
        )
        assert difference["map_ref"] == original_map
        assert difference["structure_records"] == {
            "both": {"count": 2, "preview": [["A", "A1"], ["B", "B1"]]},
            "left_only": {"count": 0, "preview": []},
            "right_only": {"count": 1, "preview": [["C", "C1"]]},
        }
        assert difference["observations"] == {
            "both": {"count": 3, "preview": ["r01", "r02", "r03"]},
            "left_only": {"count": 0, "preview": []},
            "right_only": {"count": 1, "preview": ["r04"]},
        }
        exported = await call("explorer_export_selection", selection_ref=selection_ref)
        manifest = json.loads(await read_resource(exported["manifest_ref"]))
        for key in ("map_ref", "dataset_ref", "selection_ref", "counts", "membership_sha256"):
            assert manifest[key] == page[key]
        sdf = await read_resource(manifest["sdf_ref"])
        csv_bytes = await read_resource(manifest["csv_ref"])
        assert saved["observations"] == page["observations"]
        structures, assays = verify_n7_export(
            sdf, csv_bytes, manifest["output_sha256"], page["observations"]
        )
        stored = json.loads(await read_resource(selection_ref))
        dataset = json.loads(await read_resource(page["dataset_ref"]))
        membership = {
            "source_snapshot": dataset["snapshot_sha256"],
            "structure_records": [list(identity[:2]) for identity in structures],
            "observations": [r["observation_id"] for r in assays],
        }
        assert stored["membership"] == membership
        canonical = json.dumps(membership, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == saved["membership_sha256"]


@pytest.mark.skipif(
    not (os.getenv("CHEMSPACE_TEST_CLAUDE") and os.getenv("CHEMSPACE_TEST_CODEX")),
    reason="Set CHEMSPACE_TEST_CLAUDE and CHEMSPACE_TEST_CODEX to the installed client executables",
)
def test_installed_claude_selection_reopens_and_exports_in_codex(tmp_path):
    workspace = tmp_path / "chemspace"
    session = "claude-to-codex"
    claude_project = tmp_path / "claude-project"
    env = {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "SESSION_ID": session,
        "CHEMSPACE_WORKSPACE": str(workspace),
        **{key: os.environ[key] for key in ("SystemRoot", "PATHEXT") if key in os.environ},
    }
    sandbox = _offline_sandbox(tmp_path)
    saved = save_selection(os.environ["CHEMSPACE_TEST_CLAUDE"], claude_project, env)
    assert saved["session_id"] == session
    command, codex_project, codex_env = install_codex_plugin(
        tmp_path / "codex-profile", workspace, session, saved["run_id"], sandbox
    )
    asyncio.run(_verify_in_codex(command, codex_project, codex_env, saved))
    assert not (claude_project / "data").exists()
    assert not (codex_project / "data").exists()
    if os.getenv("MEDCHAIMIST_PYTHON"):
        med_project = tmp_path / "medchaimist-project"
        med_project.mkdir()
        med_env = {**codex_env, "PYTHONPATH": os.getenv("PYTHONPATH", "")}
        verify_native_readback(
            med_project, workspace, saved, environment=med_env, command_prefix=sandbox
        )
