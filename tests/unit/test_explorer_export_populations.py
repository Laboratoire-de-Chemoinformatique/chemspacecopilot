"""The exported populations count original records and retain references to the reasons."""

import csv
import io
import json
from importlib.resources import files

import pytest
from rdkit import Chem

from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.service import export_selection, import_dataset, open_map, save_selection
from cs_copilot.workflows import RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path))
    return RunContext.create("mcp-session", session_id="export")


def test_reference_manifest_accounts_for_two_different_omissions_and_knime_join(run):
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    inputs = [
        fixture.joinpath(n).read_bytes() for n in ("registry.csv", "assays.csv", "structures.sdf")
    ]
    dataset = import_dataset(run, *inputs)
    mapped = open_map(run, dataset["dataset_ref"])
    selection = save_selection(run, mapped["map_ref"], nodes=["N7"])
    result = export_selection(run, selection["selection_ref"])
    store = ExplorerStore(run)
    manifest = json.loads(store.read(result["manifest_ref"]))
    accounting = manifest["population_accounting"]
    assert accounting["source_counts"] == dataset["counts"]
    assert manifest["counts"] == selection["counts"]
    missing_one = {"source_compounds": 1, "structure_records": 1, "assay_observations": 1}
    excluded = accounting["dataset_exclusions"]
    assert excluded["counts"] == missing_one
    assert excluded["records_pointer"] == "/exclusions"
    records = json.loads(store.read(excluded["dataset_ref"]))
    assert records["exclusions"] == [
        {"compound_id": "D", "batch_id": "D1", "reason": "invalid_smiles"}
    ]
    outside = accounting["mapped_outside_selection"]
    assert outside["counts"] == missing_one
    all_keys = {
        (p["compound_id"], p["batch_id"])
        for p in json.loads(store.read(outside["map_ref"]))["points"]
    }
    selected = json.loads(store.read(outside["selection_ref"]))["membership"]
    assert all_keys - set(map(tuple, selected["structure_records"])) == {("C", "C1")}

    # Independent readback of both file formats, using the exact two-key join in the KNIME recipe.
    molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(store.read(manifest["sdf_ref"]))))
    structure_by_key = {(m.GetProp("compound_id"), m.GetProp("batch_id")): m for m in molecules}
    assert len(molecules) == len(structure_by_key) == 2
    observed = list(csv.DictReader(io.StringIO(store.read(manifest["csv_ref"]).decode("utf-8"))))
    joined = [
        (
            r["observation_id"],
            r["relation"],
            r["value"],
            r["unit"],
            structure_by_key[(r["compound_id"], r["batch_id"])].GetProp("series_tag"),
        )
        for r in observed
    ]
    assert joined == [
        ("r01", "=", "10", "nM", "pair-A"),
        ("r02", "<", "10", "nM", "pair-A"),
        ("r03", "=", "20", "nM", "pair-B"),
    ]


def test_split_compound_batches_and_empty_selection_account_for_every_source_record(run):
    heavier_smiles = "OCC" * 10 + "O"
    registry = (
        f"compound_id,batch_id,smiles\nA,one,CCO\nA,two,{heavier_smiles}\nA,invalid,invalid-smiles\n"
    ).encode()
    assays = (
        b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\n"
        b"a1,A,one,t,e,=,4,nM\na2,A,two,t,e,=,5,nM\n"
        b"a3,A,invalid,t,e,=,6,nM\na4,A,invalid,t,e,<,7,nM\n"
    )
    imported = import_dataset(run, registry, assays)
    mapped = open_map(run, imported["dataset_ref"])
    store = ExplorerStore(run)
    points = json.loads(store.read(mapped["map_ref"]))["points"]
    first_node = next(p["node"] for p in points if p["batch_id"] == "one")

    for nodes, outside_count in [([first_node], 1), ([], 2)]:
        selected = save_selection(run, mapped["map_ref"], nodes=nodes)
        manifest = export_selection(run, selected["selection_ref"])
        accounting = manifest["population_accounting"]
        assert accounting["source_counts"] == {
            "source_compounds": 1,
            "structure_records": 3,
            "assay_observations": 4,
        }
        assert accounting["dataset_exclusions"]["counts"] == {
            "source_compounds": 1,
            "structure_records": 1,
            "assay_observations": 2,
        }
        assert accounting["mapped_outside_selection"]["counts"] == {
            "source_compounds": 1,
            "structure_records": outside_count,
            "assay_observations": outside_count,
        }
        assert manifest["counts"]["structure_records"] == 2 - outside_count
        assert manifest["counts"]["assay_observations"] == 2 - outside_count
