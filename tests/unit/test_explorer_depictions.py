"""Opt-in structure images remain tied to one original page and preserve its stereo."""

import base64
import hashlib
import io
import json

import pytest
from PIL import Image, ImageChops
from rdkit import rdBase
from rdkit.Chem.Draw import rdMolDraw2D

from cs_copilot.explorer import depiction, service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.explorer.handoff import open_handoff, share_selection
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


def row(compound, batch, smiles):
    return {"compound_id": compound, "batch_id": batch, "smiles": smiles}


def decoded(record, source):
    assert (record["compound_id"], record["batch_id"]) == (
        source["compound_id"],
        source["batch_id"],
    )
    assert (
        record["source_smiles_sha256"]
        == hashlib.sha256(source["smiles"].encode("utf-8")).hexdigest()
    )
    binary = base64.b64decode(record["data"], validate=True)
    assert len(binary) <= 48 * 1024 and record["sha256"] == hashlib.sha256(binary).hexdigest()
    assert record["mime_type"] == "image/png"
    assert (record["width"], record["height"]) == (320, 220)
    with Image.open(io.BytesIO(binary)) as png:
        assert png.size == (320, 220) and png.format == "PNG"
        assert not png.text  # No hidden molecule pickle or source properties.
        return png.convert("RGB")


def test_draws_assigned_stereo_and_preserves_unassigned_center(monkeypatch):
    drawn = []
    draw = rdMolDraw2D.PrepareAndDrawMolecule

    def capture(drawer, mol):
        # Check the actual molecule supplied to the drawer, independent of text/antialiasing.
        drawn.append(
            (
                [a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")],
                [b.GetProp("_CIPCode") for b in mol.GetBonds() if b.HasProp("_CIPCode")],
                mol.GetConformer().Is3D(),
            )
        )
        assert drawer.drawOptions().addStereoAnnotation
        return draw(drawer, mol)

    monkeypatch.setattr(rdMolDraw2D, "PrepareAndDrawMolecule", capture)
    structures = [
        row("stereo", "01", "C[C@H](O)C(=O)O"),
        row("stereo", "02", "C[C@@H](O)C(=O)O"),
        row("alkene", "01", "F/C=C/F"),
        row("alkene", "02", r"F/C=C\F"),
    ]
    images = depiction.depict_page(structures)
    assert images["page_structure_count"] == 4
    rendered = [
        decoded(image, source) for image, source in zip(images["records"], structures, strict=True)
    ]
    assert {drawn[0][0][0], drawn[1][0][0]} == {"R", "S"}
    assert {drawn[2][1][0], drawn[3][1][0]} == {"E", "Z"}
    assert not any(three_d for _, _, three_d in drawn)
    assert ImageChops.difference(rendered[0], rendered[1]).getbbox()
    assert ImageChops.difference(rendered[2], rendered[3]).getbbox()
    unspecified = row("stereo", "03", "CC(O)C(=O)O")
    decoded(depiction.depict_page([unspecified])["records"][0], unspecified)
    assert drawn[-1] == ([], [], False)


def test_bound_work_to_four_rows_and_exact_cell_bytes(monkeypatch):
    structures = [
        row("001", str(i), s) for i, s in enumerate([" CCO ", "CCO", "[13CH3]CO", "CC[NH3+]", "N"])
    ]
    parsed = []
    read = depiction._read_smiles

    def capture(text):
        parsed.append(text)
        return read(text)

    monkeypatch.setattr(depiction, "_read_smiles", capture)
    response = depiction.depict_page(structures)
    assert response["page_structure_count"] == 5 and len(response["records"]) == 4
    assert parsed == [r["smiles"] for r in structures[:4]]
    for image, source in zip(response["records"], structures[:4], strict=True):
        decoded(image, source)
    a, b = response["records"][:2]
    assert a["source_smiles_sha256"] != b["source_smiles_sha256"] and a["sha256"] == b["sha256"]
    assert response["renderer"] == {"name": "RDKit", "version": rdBase.rdkitVersion}
    assert depiction.depict_page([]) == {
        "renderer": response["renderer"],
        "page_structure_count": 0,
        "records": [],
    }


def test_unavailable_structures_do_not_replace_originals_or_other_images(monkeypatch):
    rows = [row("A", str(i), s) for i, s in enumerate(["C" * 4097, "C" * 129, "bad_smiles", "CC"])]
    records = depiction.depict_page(rows)["records"]
    for i, reason in enumerate(["4096-byte", "128-atom", "Invalid"]):
        assert set(records[i]) == {"compound_id", "batch_id", "source_smiles_sha256", "unavailable"}
        assert (
            records[i]["source_smiles_sha256"]
            == hashlib.sha256(rows[i]["smiles"].encode()).hexdigest()
        )
        assert reason in records[i]["unavailable"]
    decoded(records[3], rows[3])

    draw = depiction._draw_png

    def fail_some(mol):
        if mol.GetNumAtoms() == 1:
            raise RuntimeError("drawing library failed")
        if mol.GetNumAtoms() == 2:
            return b"x" * (48 * 1024 + 1)
        return draw(mol)

    monkeypatch.setattr(depiction, "_draw_png", fail_some)
    rows = [row("A", str(i), "C" * i) for i in (1, 2, 3)]
    a, b, c = depiction.depict_page(rows)["records"]
    assert "RDKit" in a["unavailable"] and "48 KiB" in b["unavailable"]
    assert "data" not in a and "data" not in b
    decoded(c, rows[2])


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path.resolve() / "workspace"))
    return RunContext.create("mcp-session", session_id="producer")


def test_terminal_page_and_foreign_handoff_only_depict_visible_batches(run, monkeypatch):
    dataset = service.import_dataset(run, *_reference_inputs())
    mapped = service.open_map(run, dataset["dataset_ref"])
    saved = service.save_selection(run, mapped["map_ref"], nodes=["N7"])
    receipt = share_selection(run, saved["selection_ref"])
    run.complete()
    before = [e.event_id for e in run.events]
    parsed = []
    read = depiction._read_smiles

    def capture(text):
        parsed.append(text)
        return read(text)

    monkeypatch.setattr(depiction, "_read_smiles", capture)

    def get(**kw):
        return service.get_selection(run, saved["selection_ref"], **kw)

    def inspect(**kw):
        return service.inspect_view(run, mapped["map_ref"], nodes=["N7"], **kw)

    def shared(**kw):
        return open_handoff(receipt["handoff_ref"], **kw)

    with S3.scoped_session_prefix("sessions/recipient"):
        for operation in (get, inspect, shared):
            plain = operation(cursor=1, limit=1)
            assert "depictions" not in plain and plain == operation(
                cursor=1, limit=1, include_depictions=False
            )
            plus = operation(cursor=1, limit=1, include_depictions=True)
            images = plus.pop("depictions")
            assert plus == plain and images["page_structure_count"] == 1
            [compound] = plus["compounds"]
            assert (compound["compound_id"], compound["batch_id"]) == ("B", "B1")
            decoded(images["records"][0], compound)
            assay = plus["observations"][0]
            assert (assay["observation_id"], assay["relation"], assay["value"], assay["unit"]) == (
                "r02",
                "<",
                "10",
                "nM",
            )
            empty = operation(cursor=2, limit=1, include_depictions=True)
            assert empty["depictions"] == {
                "renderer": images["renderer"],
                "page_structure_count": 0,
                "records": [],
            }
            assert empty["observations"][0]["observation_id"] == "r03"
            assert S3.current_prefix() == "sessions/recipient"
    assert parsed == [saved["compounds"][1]["smiles"]] * 3
    assert [e.event_id for e in run.events] == before


def test_source_registry_digest_is_verified_on_original_maps_before_drawing(run, monkeypatch):
    imported = service.import_dataset(run, *_reference_inputs())
    mapped = service.open_map(run, imported["dataset_ref"])
    saved = service.save_selection(run, mapped["map_ref"], nodes=["N7"])
    store = ExplorerStore(run)
    dataset = json.loads(store.read(imported["dataset_ref"]))
    registry = dataset["source_refs"]["registry.csv"].rsplit("/", 1)[1]
    with S3.scoped_session_prefix("sessions/producer"):
        with S3.open(
            run.layout.artifact_rel_path(run.run.artifacts[registry].relative_path), "wb"
        ) as handle:
            handle.write(b"changed original")
    monkeypatch.setattr(
        depiction, "_draw_png", lambda mol: pytest.fail("cannot draw unverified SMILES")
    )
    for operation in (
        lambda: service.inspect_view(run, mapped["map_ref"], include_depictions=True),
        lambda: service.get_selection(run, saved["selection_ref"], include_depictions=True),
    ):
        with pytest.raises(ArtifactIntegrityError):
            operation()


def test_checksum_valid_dataset_cannot_substitute_a_different_structure(run):
    imported = service.import_dataset(run, *_reference_inputs())
    ref = imported["dataset_ref"]
    store = ExplorerStore(run)
    altered = json.loads(store.read(ref))
    altered["compounds"][0]["smiles"] = "CC"
    changed_ref = store.put(
        "explorer_dataset",
        service._json(altered),
        mime_type="application/json",
        parents=tuple(store.describe(ref)["parents"]),
    )
    mapped = service.open_map(run, changed_ref)
    with pytest.raises(ValueError, match="differs from the original registry"):
        service.inspect_view(run, mapped["map_ref"], compounds=["A"], include_depictions=True)


def test_mapped_structure_uses_reviewed_smiles_column_and_exact_original_cell(run):
    registry, assays, _ = _reference_inputs()
    registry = registry.replace(
        b"compound_id,batch_id,smiles", b"Compound,Lot,Stored structure"
    ).replace(b"C[C@H](O)C(=O)O", b" C[C@H](O)C(=O)O ")
    mapped_input = service.import_dataset(
        run,
        registry,
        assays,
        column_mapping={
            "registry": {"compound_id": "Compound", "batch_id": "Lot", "smiles": "Stored structure"}
        },
    )
    map_ref = service.open_map(run, mapped_input["dataset_ref"])["map_ref"]
    result = service.inspect_view(run, map_ref, compounds=["A"], include_depictions=True)
    [structure] = result["compounds"]
    assert structure["smiles"] == " C[C@H](O)C(=O)O "
    decoded(result["depictions"]["records"][0], structure)
