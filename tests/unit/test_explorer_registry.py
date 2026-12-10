import io
from importlib.resources import files

import pytest
from rdkit import Chem

from cs_copilot.explorer.registry import export_structures, parse_registry

FIXTURE = files("cs_copilot.examples").joinpath("explorer_v1")
REGISTRY = FIXTURE.joinpath("registry.csv").read_bytes()
ASSAYS = FIXTURE.joinpath("assays.csv").read_bytes()
SDF = FIXTURE.joinpath("structures.sdf").read_bytes()


def test_parse_preserves_raw_rows_stereochemistry_bounds_and_exclusions():
    parsed = parse_registry(REGISTRY, ASSAYS, SDF)
    assert [row["compound_id"] for row in parsed["compounds"]] == ["A", "B", "C", "D"]
    assert parsed["compounds"][3]["smiles"] == "invalid_structure_text"
    assert parsed["exclusions"] == [
        {"compound_id": "D", "batch_id": "D1", "reason": "invalid_smiles"}
    ]
    measurements = [
        (r["observation_id"], r["relation"], r["value"], r["unit"]) for r in parsed["observations"]
    ]
    assert measurements == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
        ("r04", "=", "0.05", "µM"),
        ("r05", "=", "30", "nM"),
    ]
    assert parse_registry(REGISTRY, ASSAYS) == parsed


def test_batches_and_source_specific_fields_survive():
    registry = b'compound_id,batch_id,smiles,label\r\nA,01,CCO,"ethanol, original"\r\nA,02,CCO,repeat\r\nA,03,,no structure\r\n'
    assays = (
        ASSAYS.splitlines(keepends=True)[0].rstrip()
        + b",raw_note\nr,A,02,t,solubility,~,01.200,mM,raw\n"
    )
    parsed = parse_registry(registry, assays)
    assert [r["label"] for r in parsed["compounds"]] == [
        "ethanol, original",
        "repeat",
        "no structure",
    ]
    obs = parsed["observations"][0]
    assert (obs["batch_id"], obs["value"], obs["raw_note"]) == ("02", "01.200", "raw")
    assert parsed["exclusions"] == [
        {"compound_id": "A", "batch_id": "03", "reason": "invalid_smiles"}
    ]
    selected = parsed["compounds"][:2]
    sdf = export_structures(selected)
    second = next(Chem.ForwardSDMolSupplier(io.BytesIO(export_structures(selected[1:], sdf))))
    assert (second.GetProp("compound_id"), second.GetProp("batch_id")) == ("A", "02")
    assert second.GetProp("label") == "repeat"


@pytest.mark.parametrize("with_companion", [True, False])
def test_export_selection_in_order_with_original_stereo_and_properties(with_companion):
    selected = parse_registry(REGISTRY, ASSAYS)["compounds"][1::-1]
    data = export_structures(selected, SDF if with_companion else None)
    molecules = list(Chem.ForwardSDMolSupplier(io.BytesIO(data)))
    assert [mol.GetProp("compound_id") for mol in molecules] == ["B", "A"]
    assert [mol.GetProp("batch_id") for mol in molecules] == ["B1", "A1"]
    assert [Chem.MolToSmiles(mol) for mol in molecules] == [
        Chem.CanonSmiles(row["smiles"]) for row in selected
    ]
    if with_companion:
        assert [mol.GetProp("series_tag") for mol in molecules] == ["pair-B", "pair-A"]
        original = SDF.split(b"$$$$\n")
        assert data == original[1] + b"$$$$\n" + original[0] + b"$$$$\n"


@pytest.mark.parametrize(
    ("registry", "assays", "error"),
    [
        (REGISTRY + b"A,A1,CCC\n", ASSAYS, "Duplicate registry"),
        (REGISTRY, ASSAYS.replace(b"r02,", b"r01,"), "Duplicate or missing observation"),
        (REGISTRY, ASSAYS.replace(b"r03,B,B1", b"r03,A,B1"), "Unknown registry"),
        (REGISTRY, ASSAYS.replace(b"r01,A,A1", b",A,A1"), "missing observation"),
        (REGISTRY.replace(b"A,A1,", b"A,,"), ASSAYS, "batch_id"),
        (REGISTRY, ASSAYS.replace(b"relation,", b"comparator,"), "missing columns"),
        (REGISTRY.replace(b"smiles\n", b"smiles,smiles\n"), ASSAYS, "duplicate column"),
        (REGISTRY.replace(b"C,C1,CCO", b"C,C1,CCO,extra"), ASSAYS, "wrong number"),
    ],
)
def test_parse_rejects_ambiguous_or_dangling_source_rows(registry, assays, error):
    with pytest.raises(ValueError, match=error):
        parse_registry(registry, assays)


def test_companion_must_identify_every_valid_batch_and_match_structure():
    with pytest.raises(ValueError, match="Missing companion"):
        parse_registry(REGISTRY, ASSAYS, SDF.split(b"$$$$\n")[0] + b"$$$$\n")
    with pytest.raises(ValueError, match="structures disagree"):
        parse_registry(REGISTRY.replace(b"[C@H]", b"[C@@H]"), ASSAYS, SDF)
    with pytest.raises(ValueError, match="Duplicate SDF"):
        parse_registry(REGISTRY, ASSAYS, SDF + SDF)
    with pytest.raises(ValueError, match="Unexpected companion"):
        parse_registry(REGISTRY.replace(b"C,C1,CCO", b"C,C1,"), ASSAYS, SDF)
    with pytest.raises(ValueError, match="delimiter"):
        parse_registry(REGISTRY, ASSAYS, SDF.removesuffix(b"$$$$\n"))


def test_export_handles_empty_selection_and_rejects_invalid_or_duplicate_members():
    compounds = parse_registry(REGISTRY, ASSAYS)["compounds"]
    assert export_structures([], SDF) == b""
    with pytest.raises(ValueError, match="Duplicate selected"):
        export_structures([compounds[0]] * 2, SDF)
    with pytest.raises(ValueError, match="Invalid SMILES"):
        export_structures(compounds, SDF)
