"""Mapped datasets preserve an explicit interpretation and the original selected source files."""

import copy
import hashlib
import json

import pytest

from cs_copilot.explorer import projection, service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.explorer.handoff import export_handoff, share_selection
from cs_copilot.explorer.registry import preview_import
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path.resolve() / "workspace"))
    with S3.scoped_session_prefix("sessions/legacy-mapping"):
        return RunContext.create("mcp-session", session_id="legacy-mapping", run_id="original")


@pytest.fixture
def lab_files():
    registry, _, sdf = _reference_inputs()
    registry = registry.replace(b"compound_id,batch_id,smiles", b"Material,Lot,Line notation")
    header = b'\xef\xbb\xbf"Lab note",Units,Read ID,Mol,Lot,Screen,Endpoint,Comparator,Amount,Backup Amount\r\n'
    first = '"mixed, “” and\r\nnew line",nM,001,A,A1,DEMO,IC50,<,0010,0070\r\n'.encode()
    omitted = b'"outside selection",nM,002,C,C1,DEMO,IC50,=,25,50\r\n'
    repeated = b'"second reading",nM,003,A,A1,DEMO,IC50,=,012,015'
    mapping = {
        "registry": {"compound_id": "Material", "batch_id": "Lot", "smiles": "Line notation"},
        "assays": {
            "observation_id": "Read ID",
            "compound_id": "Mol",
            "batch_id": "Lot",
            "assay_id": "Screen",
            "endpoint": "Endpoint",
            "relation": "Comparator",
            "value": "Amount",
            "unit": "Units",
        },
    }
    return (registry, header + first + omitted + repeated, sdf), mapping, header + first + repeated


def test_identity_import_matches_historical_artifacts_and_snapshot(run):
    files = _reference_inputs()
    original = service.import_dataset(run, *files)
    ref = original["dataset_ref"]
    assert (
        ref
        == "cscopilot://runs/original/artifacts/explorer-195f81e6c17d126ac92cd6cdcf0839f38d687322733ea5c2b75990527f6cb537"
    )
    assert (
        original["snapshot_sha256"]
        == "45a496506b61b51938a1a13541e499dda57364e32ef902db32b4e8271681a0c6"
    )
    assert "column_mapping" not in json.loads(ExplorerStore(run).read(ref))
    explicit = service.import_dataset(
        run,
        *files,
        column_mapping=original["effective_mapping"],
        expected_preview_sha256=original["preview_sha256"],
    )
    assert explicit == original
    mapped = service.open_map(run, ref)
    assert mapped["method"]["name"] == "illustrative-reference/v1"
    saved = service.save_selection(run, mapped["map_ref"], nodes=["N7"])
    assert (
        saved["membership_sha256"]
        == "36af15931b79df5b7c942478ae8d447b3ea54bc9f2f4977de5279a563e25398a"
    )


def test_changed_inputs_and_mapping_are_rejected_before_service_writes(run, lab_files):
    files, mapping, _ = lab_files
    review = preview_import(*files, column_mapping=mapping)
    before = list(run.events)
    alternate = copy.deepcopy(mapping)
    alternate["assays"]["value"] = "Backup Amount"
    for changed, mapped in [
        (files, alternate),
        ((files[0], files[1].replace(b"DEMO", b"OTHER"), files[2]), mapping),
    ]:
        with pytest.raises(ValueError, match="preview SHA-256"):
            service.import_dataset(
                run,
                *changed,
                column_mapping=mapped,
                expected_preview_sha256=review["preview_sha256"],
            )
        assert not run.run.artifacts
        assert run.events == before


def test_mapped_interpretations_remain_distinct_and_export_source_rows_across_runs(run, lab_files):
    files, mapping, original_csv = lab_files
    alternate = copy.deepcopy(mapping)
    alternate["assays"]["value"] = "Backup Amount"
    imports = []
    selections = []
    for active, value in ((mapping, "0010"), (alternate, "0070")):
        review = preview_import(*files, column_mapping=active)
        imported = service.import_dataset(
            run, *files, column_mapping=active, expected_preview_sha256=review["preview_sha256"]
        )
        data = projection.verified_dataset(run, imported["dataset_ref"])
        assert data["column_mapping"] == imported["effective_mapping"] == active
        assert data["preview_sha256"] == imported["preview_sha256"] == review["preview_sha256"]
        for name, raw in zip(("registry.csv", "assays.csv", "structures.sdf"), files, strict=True):
            assert data["source_sha256"][name] == hashlib.sha256(raw).hexdigest()
            assert ExplorerStore(run).read(data["source_refs"][name]) == raw
        mapped = service.open_map(run, imported["dataset_ref"])
        saved = service.save_selection(run, mapped["map_ref"], compounds=["A"])
        assert saved["observations"][0]["value"] == value
        assert saved["measurement_evidence"]["001"]["normalized_relation"] == ">"
        assert saved["observations"][0]["Lab note"] == "mixed, “” and\r\nnew line"
        imports.append(data)
        selections.append(saved)
    assert imports[0]["source_refs"] == imports[1]["source_refs"]
    assert imports[0]["snapshot_sha256"] != imports[1]["snapshot_sha256"]
    left, right = selections
    assert left["dataset_ref"] != right["dataset_ref"]
    assert left["map_ref"] != right["map_ref"]
    assert left["membership_sha256"] != right["membership_sha256"]
    assert left["measurement_evidence"] != right["measurement_evidence"]
    with pytest.raises(ValueError, match="common reference map"):
        service.compare_selections(run, left["selection_ref"], right["selection_ref"])
    with S3.scoped_session_prefix("sessions/legacy-mapping"):
        restarted = RunContext.resume("original", session_id="legacy-mapping")
    for saved in selections:
        assert (
            service.get_selection(restarted, saved["selection_ref"])["observations"]
            == saved["observations"]
        )
        encoded = service.read_selection_export(restarted, saved["selection_ref"])
        assert encoded["csv"] == original_csv
        assert encoded["sdf"] == files[2].split(b"$$$$\n", 1)[0] + b"$$$$\n"
    source_export = service.export_selection(restarted, right["selection_ref"])
    assert source_export["column_mapping"] == alternate
    assert source_export["preview_sha256"] == imports[1]["preview_sha256"]
    shared = share_selection(restarted, right["selection_ref"], include_exports=True)
    with S3.scoped_session_prefix("sessions/receiver"):
        receiver = RunContext.create("mcp-session", session_id="receiver")
        handed = export_handoff(receiver, shared["handoff_ref"])
    assert handed["output_sha256"] == source_export["output_sha256"]
    assert "column_mapping" not in handed and "preview_sha256" not in handed
    assert ExplorerStore(receiver).read(handed["csv_ref"]) == original_csv


def test_reinterpreted_bundled_bytes_use_descriptor_map(run):
    files = _reference_inputs()
    changed = service.import_dataset(
        run, *files, column_mapping={"assays": {"assay_id": "endpoint", "endpoint": "assay_id"}}
    )
    mp = service.open_map(run, changed["dataset_ref"])
    assert mp["method"]["name"] == "rdkit-descriptor-grid/v1"
    saved = service.save_selection(run, mp["map_ref"], compounds=["A"])
    assert saved["observations"][0]["endpoint"] == "DEMO-1"
    original_rows = files[1].splitlines(keepends=True)
    assert service.read_selection_export(run, saved["selection_ref"])["csv"] == b"".join(
        original_rows[:3]
    )


def test_fitted_reconciliation_rejects_an_unbound_review_digest(run, lab_files):
    files, mapping, _ = lab_files
    imported = service.import_dataset(run, *files, column_mapping=mapping)
    store = ExplorerStore(run)
    ref = imported["dataset_ref"]
    doc = json.loads(store.read(ref))
    doc["preview_sha256"] = "0" * 64
    altered = store.put(
        "explorer_dataset",
        service._json(doc),
        mime_type="application/json",
        parents=tuple(store.describe(ref)["parents"]),
    )
    with pytest.raises(ValueError, match="preview digest differs"):
        projection.verified_dataset(run, altered)


def test_mapped_public_operations_reject_corrupted_source_registry_before_writes(run, lab_files):
    files, mapping, _ = lab_files
    imported = service.import_dataset(run, *files, column_mapping=mapping)
    dataset = imported["dataset_ref"]
    mapped = service.open_map(run, dataset)["map_ref"]
    selection = service.save_selection(run, mapped, compounds=["A"])["selection_ref"]
    other = service.save_selection(run, mapped, compounds=["B"])["selection_ref"]
    doc = json.loads(ExplorerStore(run).read(dataset))
    registry_id = doc["source_refs"]["registry.csv"].rsplit("/", 1)[-1]
    registry = run.run.artifacts[registry_id]
    with S3.scoped_session_prefix("sessions/legacy-mapping"):
        with S3.open(run.layout.artifact_rel_path(registry.relative_path), "wb") as handle:
            handle.write(files[0].replace(b"CCO", b"CCC"))
        reopened = RunContext.load(run.layout.run_id, session_id=run.layout.session_id)
    event_ids = [e.event_id for e in reopened.events]
    for invoke in (
        lambda: service.open_map(reopened, dataset),
        lambda: service.inspect_view(reopened, mapped),
        lambda: service.save_selection(reopened, mapped, compounds=["C"]),
        lambda: service.get_selection(reopened, selection),
        lambda: service.compare_selections(reopened, selection, other),
        lambda: service.read_selection_export(reopened, selection),
        lambda: service.export_selection(reopened, selection),
    ):
        with pytest.raises(ArtifactIntegrityError, match="checksum"):
            invoke()
    assert [e.event_id for e in reopened.events] == event_ids


def test_mapped_export_reuses_each_verified_original_once(run, lab_files, monkeypatch):
    files, mapping, original_csv = lab_files
    imported = service.import_dataset(run, *files, column_mapping=mapping)
    sources = json.loads(ExplorerStore(run).read(imported["dataset_ref"]))["source_refs"]
    mapped = service.open_map(run, imported["dataset_ref"])
    selected = service.save_selection(run, mapped["map_ref"], compounds=["A"])
    calls = []
    read = ExplorerStore.read

    def counted(store, ref):
        calls.append(ref)
        return read(store, ref)

    monkeypatch.setattr(ExplorerStore, "read", counted)
    assert service.read_selection_export(run, selected["selection_ref"])["csv"] == original_csv
    assert all(calls.count(ref) == 1 for ref in sources.values())


def test_oversized_display_alias_remains_exact_in_reviewed_dataset_and_export(run, lab_files):
    files, mapping, original = lab_files
    alias = "Measurement " + "x" * 540
    inputs = (files[0], files[1].replace(b",Amount,", b"," + alias.encode() + b","), files[2])
    mapping["assays"]["value"] = alias
    review = preview_import(*inputs, column_mapping=mapping)
    imported = service.import_dataset(
        run, *inputs, column_mapping=mapping, expected_preview_sha256=review["preview_sha256"]
    )
    doc = projection.verified_dataset(run, imported["dataset_ref"])
    assert doc["column_mapping"]["assays"]["value"] == alias
    mp = service.open_map(run, imported["dataset_ref"])
    selected = service.save_selection(run, mp["map_ref"], compounds=["A"])
    assert service.read_selection_export(run, selected["selection_ref"])["csv"] == original.replace(
        b",Amount,", b"," + alias.encode() + b","
    )
