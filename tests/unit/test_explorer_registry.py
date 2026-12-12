import io
import json
from importlib.resources import files

import pytest
from rdkit import Chem

from cs_copilot.explorer.registry import (
    ImportValidationError,
    export_structures,
    parse_registry,
    prepare_import,
    preview_digest,
    preview_import,
)

FIXTURE = files("cs_copilot.examples").joinpath("explorer_v1")
REGISTRY = FIXTURE.joinpath("registry.csv").read_bytes()
ASSAYS = FIXTURE.joinpath("assays.csv").read_bytes()
SDF = FIXTURE.joinpath("structures.sdf").read_bytes()


def test_mapped_preview_and_import_keep_exact_values_and_source_attributes():
    registry = b'\xef\xbb\xbfLab ID,Batch,smiles,raw note\r\n001,01,CCO,"unrelated, private"\r\n'
    assays = b'Read,Lab ID,Batch,assay_id,endpoint,Qualifier,Result,u,comment\n01,001,01,exp,unknown,<=,01.200,mystery,"line 1\nline 2"\n'
    mapping = {
        "registry": {"compound_id": "Lab ID", "batch_id": "Batch"},
        "assays": {
            "observation_id": "Read",
            "compound_id": "Lab ID",
            "batch_id": "Batch",
            "relation": "Qualifier",
            "value": "Result",
            "unit": "u",
        },
    }
    rows, preview = prepare_import(registry, assays, column_mapping=mapping)
    assert preview_import(registry, assays, column_mapping=mapping) == preview
    assert preview["ready"] and not preview["issues"]
    assert preview["headers"]["registry"] == ["Lab ID", "Batch", "smiles", "raw note"]
    assert preview["effective_mapping"]["registry"] == {**mapping["registry"], "smiles": "smiles"}
    assert preview["sample"]["compounds"] == [
        {"compound_id": "001", "batch_id": "01", "smiles": "CCO"}
    ]
    assert preview["sample"]["observations"] == [
        {
            "observation_id": "01",
            "compound_id": "001",
            "batch_id": "01",
            "assay_id": "exp",
            "endpoint": "unknown",
            "relation": "<=",
            "value": "01.200",
            "unit": "mystery",
        }
    ]
    assert rows["compounds"][0]["raw note"] == "unrelated, private"
    assert rows["observations"][0]["comment"] == "line 1\nline 2"
    assert preview["sample_omissions"]["extra_columns"] == {"registry": 1, "assays": 1}
    assert preview_digest(registry, assays, column_mapping=mapping) == preview["preview_sha256"]


def test_preview_for_missing_columns_shows_both_original_headers_and_required_fields():
    registry = REGISTRY.replace(b"compound_id,", b"Drug,", 1)
    assays = ASSAYS.replace(b"relation,", b"Operator,", 1)
    preview = preview_import(registry, assays)
    assert not preview["ready"]
    assert (
        preview["headers"]["registry"][0] == "Drug" and "Operator" in preview["headers"]["assays"]
    )
    assert "compound_id" in preview["required_fields"]["registry"]
    assert "relation" in preview["required_fields"]["assays"]
    assert len(preview["issues"]) == 2
    assert all("column_mapping" in issue for issue in preview["issues"])
    assert preview["preview_sha256"] is None and preview["counts"] is None
    assert preview["sample"] == {"compounds": [], "observations": []}


@pytest.mark.parametrize(
    ("mapping", "error"),
    [
        ([], "must be an object"),
        ({"registry": None}, "must map"),
        ({"metadata": {}}, "Unknown column_mapping section"),
        ({"registry": {"typo": "compound_id"}}, "Unknown canonical field"),
        ({"registry": {"compound_id": 123}}, "nonempty source header"),
        ({"registry": {"compound_id": " "}}, "nonempty source header"),
        ({"registry": {"compound_id": "batch_id"}}, "same source column"),
        ({"registry": {"compound_id": "Compound"}}, "missing columns"),
        ({"registry": {"compound_id": "other"}}, "overwrite extra"),
    ],
)
def test_invalid_or_ambiguous_mapping_never_yields_a_preview_digest(mapping, error):
    registry = b"compound_id,batch_id,smiles,other\nA,A1,CCO,B\n"
    preview = preview_import(registry, ASSAYS, column_mapping=mapping)
    assert not preview["ready"] and preview["preview_sha256"] is None
    assert error in " ".join(preview["issues"])
    with pytest.raises(ImportValidationError, match=error):
        prepare_import(registry, ASSAYS, column_mapping=mapping)


def test_ready_preview_digest_binds_all_files_and_effective_column_choices():
    identity = {"registry": {"compound_id": "compound_id"}, "assays": {"value": "value"}}
    ready = preview_import(REGISTRY, ASSAYS, SDF)
    key = ready["preview_sha256"]
    assert key == preview_digest(REGISTRY, ASSAYS, SDF, column_mapping=identity)
    swap = {"compound_id": "batch_id", "batch_id": "compound_id"}
    swapped = preview_import(REGISTRY, ASSAYS, column_mapping={"assays": swap, "registry": swap})
    assert swapped["ready"] and swapped["sample"]["compounds"][0]["compound_id"] == "A1"
    assert swapped["preview_sha256"] != preview_digest(REGISTRY, ASSAYS)
    for reg, obs, sdf in (
        (REGISTRY + b"\n", ASSAYS, SDF),
        (REGISTRY, ASSAYS + b"\n", SDF),
        (REGISTRY, ASSAYS, SDF + b"\n"),
        (REGISTRY, ASSAYS, None),
    ):
        changed = preview_import(reg, obs, sdf)
        assert changed["ready"] and changed["preview_sha256"] != key


def test_preview_bounds_rows_cells_and_diagnostics_without_changing_records(capfd):
    private_smiles = "never_log_this_structure_" + "X" * 600
    registry = (
        "compound_id,batch_id,smiles\n" + "".join(f"C{i},01,{private_smiles}\n" for i in range(7))
    ).encode()
    assays = ASSAYS.splitlines(keepends=True)[0]
    records, preview = prepare_import(registry, assays)
    assert preview["counts"] == {
        "source_compounds": 7,
        "structure_records": 7,
        "assay_observations": 0,
    }
    assert preview["excluded_records"] == 7 and preview["exclusion_counts"] == {"invalid_smiles": 7}
    assert len(preview["exclusions"]) == len(preview["sample"]["compounds"]) == 5
    assert "smiles" not in preview["sample"]["compounds"][0]
    assert preview["sample_omissions"]["oversized_cells"][0] == {
        "table": "compounds",
        "row": 1,
        "field": "smiles",
        "characters": len(private_smiles),
    }
    assert records["compounds"][-1]["smiles"] == private_smiles
    assert private_smiles not in capfd.readouterr().err
    invalid = preview_import(
        registry, assays, column_mapping={f"unknown_{i}": {} for i in range(20)}
    )
    assert len(invalid["issues"]) == 11 and "omitted" in invalid["issues"][-1]


def test_preview_data_errors_keep_headers_and_reject_acceptance():
    different_batch = ASSAYS.replace(b"r03,B,B1", b"r03,A,B1")
    for reg, obs, sd, error in (
        (REGISTRY, different_batch, SDF, "Unknown registry"),
        (REGISTRY, ASSAYS, b"broken", "delimiter"),
        (REGISTRY, b"\xff", None, "UTF-8"),
    ):
        preview = preview_import(reg, obs, sd)
        assert not preview["ready"] and preview["headers"]["registry"] == [
            "compound_id",
            "batch_id",
            "smiles",
        ]
        assert error in " ".join(preview["issues"])


def test_wide_table_preview_keeps_late_required_headers_and_full_import_binding():
    extras = [f"descriptor_{i:04d}_" + "x" * 48 for i in range(2048)]
    long_name = "external_identifier_" + "a" * 512
    header = [*extras, "Batch number", long_name, "smiles"]
    registry = (
        ",".join(header) + "\n" + ",".join(["7"] * len(extras) + ["01", "0001", "CCO"]) + "\n"
    ).encode()
    assays = ASSAYS.splitlines(keepends=True)[0]
    mapping = {"registry": {"compound_id": long_name, "batch_id": "Batch number"}}
    public = preview_import(registry, assays, column_mapping=mapping)
    records, internal = prepare_import(registry, assays, column_mapping=mapping)
    assert public["ready"] and public["preview_sha256"] == internal[
        "preview_sha256"
    ] == preview_digest(registry, assays, column_mapping=mapping)
    assert (
        internal["headers"]["registry"] == header
        and internal["effective_mapping"]["registry"]["compound_id"] == long_name
    )
    assert all(records["compounds"][0][key] == "7" for key in extras)
    assert public["headers"]["registry"] == [*extras[:30], "Batch number", "smiles"]
    assert public["effective_mapping"]["registry"] == {
        "batch_id": "Batch number",
        "smiles": "smiles",
    }
    summary = public["header_summary"]["registry"]
    assert (summary["total"], summary["omitted"], summary["oversized"]) == (
        len(header),
        len(header) - 32,
        1,
    )
    assert summary["mapped_fields"]["compound_id"] == {
        "present": True,
        "displayed": False,
        "source_characters": len(long_name),
    }
    assert len(json.dumps(public).encode()) < 12_000
    assert long_name not in json.dumps(public)
    missing = preview_import(
        registry,
        assays,
        column_mapping={
            "registry": {"compound_id": long_name + "missing", "batch_id": "Batch number"}
        },
    )
    assert (
        not missing["ready"]
        and not missing["header_summary"]["registry"]["mapped_fields"]["compound_id"]["present"]
    )
    assert long_name not in json.dumps(missing)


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
