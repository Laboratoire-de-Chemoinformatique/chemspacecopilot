"""Check the bundled reference against source records and an independent oracle."""

import csv
import hashlib
import io
import json
import shutil
from importlib.resources import files
from pathlib import Path

import pytest
from rdkit import Chem

from cs_copilot.examples.explorer import _unique_rows, inspect_reference

ORACLE = Path(__file__).resolve().parents[1] / "fixtures" / "explorer_v1"


def assets():
    return files("cs_copilot.examples").joinpath("explorer_v1")


def csv_rows(name):
    return list(csv.DictReader(assets().joinpath(name).read_text("utf-8").splitlines()))


def test_reference_population():
    expected = json.loads((ORACLE / "expected.json").read_text())
    projection = json.loads(assets().joinpath("projection.json").read_text())
    registry = csv_rows("registry.csv")
    assays = csv_rows("assays.csv")

    assert len({row["compound_id"] for row in registry}) == len(registry) == 4
    assert len({row["observation_id"] for row in assays}) == len(assays) == 5
    ids = {(row["compound_id"], row["batch_id"]) for row in registry}
    assert all((row["compound_id"], row["batch_id"]) in ids for row in assays)
    assert {r["compound_id"] for r in registry if Chem.MolFromSmiles(r["smiles"]) is None} == {"D"}
    mapped = inspect_reference()
    assert mapped["input_sha256"] == projection["input_sha256"]
    assert {r["compound_id"]: r["node"] for r in mapped["compounds"]} == {
        "A": "N7",
        "B": "N7",
        "C": "N3",
    }
    assert mapped["source_counts"] == expected["source_counts"]
    assert mapped["selection_counts"] == expected["mapped_counts"]
    assert mapped["exclusions"] == expected["excluded"]
    assert {r["observation_id"] for r in mapped["observations"]} == {"r01", "r02", "r03", "r04"}

    for node, compounds in expected["nodes"].items():
        x, y = expected["node_coordinates"][node]
        assert projection["grid"][y][x] == node
        selection = inspect_reference(node)
        assert [r["compound_id"] for r in selection["compounds"]] == compounds
    selected = inspect_reference("N7")
    fields = ("observation_id", "compound_id", "batch_id", "relation", "value", "unit")
    assert [[r[k] for k in fields] for r in selected["observations"]] == expected["n7_observations"]
    other = inspect_reference("N3")["observations"][0]
    assert (other["observation_id"], other["value"], other["unit"]) == ("r04", "0.05", "µM")
    assert inspect_reference("N0")["selection_counts"] == {"compounds": 0, "observations": 0}
    with pytest.raises(ValueError, match="Unknown node"):
        inspect_reference("N99")


def test_sdf_preserves_source_stereo_and_properties():
    stereo = json.loads((ORACLE / "expected.json").read_text())["stereo"]
    raw = assets().joinpath("structures.sdf").read_bytes()
    by_id = {}
    for mol in Chem.ForwardSDMolSupplier(io.BytesIO(raw)):
        assert mol is not None
        identity = mol.GetProp("compound_id")
        assert identity not in by_id
        by_id[identity] = mol
    assert set(by_id) == set(stereo)
    registry = {r["compound_id"]: r["smiles"] for r in csv_rows("registry.csv")}
    for identity, mol in by_id.items():
        expected_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(stereo[identity]["smiles"]))
        assert Chem.MolToSmiles(mol) == expected_smiles
        assert Chem.MolToSmiles(Chem.MolFromSmiles(registry[identity])) == expected_smiles
        for prop in ("batch_id", "series_tag"):
            assert mol.GetProp(prop) == stereo[identity][prop]
    assert Chem.MolToSmiles(by_id["A"]) != Chem.MolToSmiles(by_id["B"])
    assert Chem.MolToSmiles(by_id["A"], False) == Chem.MolToSmiles(by_id["B"], False)


def test_frozen_bytes_match_review_fixture():
    checksums = json.loads((ORACLE / "sha256.json").read_text())
    assert set(checksums) == {"registry.csv", "assays.csv", "structures.sdf", "projection.json"}
    for name, expected in checksums.items():
        assert hashlib.sha256(assets().joinpath(name).read_bytes()).hexdigest() == expected


def test_changed_sources_cannot_attach_bundled_projection(tmp_path):
    shutil.copytree(assets(), tmp_path, dirs_exist_ok=True)
    with (tmp_path / "assays.csv").open("a") as f:
        f.write("r01,A,A1,DEMO-1,IC50,=,10,nM\n")
    with pytest.raises(ValueError, match="assays.csv"):
        inspect_reference(directory=tmp_path)
    # Replacing the accompanying manifest must not authorize changed source bytes.
    path = tmp_path / "projection.json"
    projection = json.loads(path.read_text())
    projection["input_sha256"]["assays.csv"] = hashlib.sha256(
        (tmp_path / "assays.csv").read_bytes()
    ).hexdigest()
    path.write_text(json.dumps(projection))
    with pytest.raises(ValueError, match="does not match assays.csv"):
        inspect_reference(directory=tmp_path)


def test_duplicate_observation_id_rejected():
    data = b"observation_id,value\nr01,10\nr01,20\n"
    with pytest.raises(ValueError, match="Duplicate observation_id.*r01"):
        _unique_rows(data, "observation_id")
