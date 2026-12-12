"""Membership comparisons count original identifiers on the common immutable grid."""

import hashlib
import json
from collections import Counter

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.comparison import compare_memberships, selection_label
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path.resolve() / "workspace"))
    return RunContext.create("mcp-session", session_id="comparison")


@pytest.fixture
def mapped(run):
    registry = (
        b"compound_id,lot,smiles\nA,01,CCO\nA,02,CCO\nA,03,CCCCCCCC\nB,01,CCO\nC,01,CCCCCCCC\n"
    )
    assays = (
        b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\n"
        b"o1,A,01,test,IC50,<,10,nM\no2,A,01,test,IC50,=,5,nM\no3,A,03,test,IC50,>,4,nM\n"
    )
    dataset = service.import_dataset(
        run, registry, assays, column_mapping={"registry": {"batch_id": "lot"}}
    )
    return service.open_map(run, dataset["dataset_ref"])


def test_distinct_compounds_with_different_batches_on_both_sides(run, mapped, monkeypatch):
    left = service.save_selection(run, mapped["map_ref"], nodes=["N0"], name="Mutable alias")
    right = service.save_selection(run, mapped["map_ref"], nodes=["N6"])
    reopened = RunContext.resume(run.layout.run_id, session_id=run.layout.session_id)
    source_refs = json.loads(ExplorerStore(reopened).read(mapped["dataset_ref"]))["source_refs"]
    initial_events = [event.event_id for event in reopened.events]

    reads = Counter()
    read = ExplorerStore.read

    def counted(store, ref):
        reads[ref] += 1
        return read(store, ref)

    monkeypatch.setattr(ExplorerStore, "read", counted)
    comparison = service.compare_selections(reopened, left["selection_ref"], right["selection_ref"])
    assert reads == Counter(
        [
            *source_refs.values(),
            mapped["dataset_ref"],
            mapped["map_ref"],
            left["selection_ref"],
            right["selection_ref"],
        ]
    )
    assert [event.event_id for event in reopened.events] == initial_events
    assert comparison["dataset_ref"] == mapped["dataset_ref"]
    assert (comparison["left_label"], comparison["right_label"]) == ("Node N0", "Node N6")
    for side, saved in (("left", left), ("right", right)):
        assert comparison[f"{side}_membership_sha256"] == saved["membership_sha256"]
    assert comparison["source_compounds"] == {
        "both": {"count": 1, "preview": ["A"]},
        "left_only": {"count": 1, "preview": ["B"]},
        "right_only": {"count": 1, "preview": ["C"]},
    }
    assert comparison["structure_records"]["both"] == {"count": 0, "preview": []}
    assert comparison["structure_records"]["left_only"]["count"] == 3
    assert comparison["structure_records"]["right_only"]["count"] == 2
    assert comparison["observations"] == {
        "both": {"count": 0, "preview": []},
        "left_only": {"count": 2, "preview": ["o1", "o2"]},
        "right_only": {"count": 1, "preview": ["o3"]},
    }
    summary = comparison["comparison_map"]
    assert summary["method"] == "rdkit-descriptor-grid/v1"
    assert summary["x"] == left["map_summary"]["x"] and summary["y"] == left["map_summary"]["y"]
    assert summary["origin"] == "lower-left" and summary["grid_shape"] == [3, 3]
    assert summary["count_unit"] == "distinct_source_compounds" and summary["scale_max"] == 2
    assert summary["cell_preview"] == {"total_cells": 9, "returned_cells": 9, "complete": True}
    assert [
        (
            c["node"],
            c["x"],
            c["y"],
            c["left_compounds"],
            c["right_compounds"],
            c["both_compounds"],
            c["total_compounds"],
        )
        for c in summary["cells"]
        if c["total_compounds"]
    ] == [("N0", 0, 0, 2, 0, 0, 2), ("N6", 0, 2, 0, 2, 0, 2)]

    right = service.save_selection(run, mapped["map_ref"], compounds=["B", "A"])
    comparison = service.compare_selections(run, left["selection_ref"], right["selection_ref"])
    assert comparison["right_label"] == "Compounds A, B"
    occupied = [cell for cell in comparison["comparison_map"]["cells"] if cell["total_compounds"]]
    assert [(c["both_compounds"], c["right_compounds"]) for c in occupied] == [(2, 2), (0, 1)]


def test_empty_comparison_and_legacy_selection_without_view(run, mapped):
    store = ExplorerStore(run)
    map_doc = json.loads(store.read(mapped["map_ref"]))
    del map_doc["view_ref"]
    map_ref = store.put(
        "explorer_map",
        service._json(map_doc),
        mime_type="application/json",
        parents=(mapped["dataset_ref"], mapped["figure_ref"]),
    )
    saved = service.save_selection(run, map_ref, compounds=[])
    old = json.loads(store.read(saved["selection_ref"]))
    del old["view_ref"]
    old_ref = store.put(
        "explorer_selection", service._json(old), mime_type="application/json", parents=(map_ref,)
    )
    result = service.compare_selections(run, old_ref, old_ref)
    assert result["left_label"] == result["right_label"] == "No compounds selected"
    assert result["comparison_map"]["scale_max"] == 0
    assert all(c["both_compounds"] == 0 for c in result["comparison_map"]["cells"])
    assert sum(c["total_compounds"] for c in result["comparison_map"]["cells"]) == 4
    assert result["observations"]["both"] == {"count": 0, "preview": []}
    standard = service.save_selection(run, mapped["map_ref"], compounds=[])
    with pytest.raises(ValueError, match="common reference map"):
        service.compare_selections(run, old_ref, standard["selection_ref"])


@pytest.mark.parametrize("modified_side", ["left", "right"])
def test_even_a_self_consistent_digest_cannot_change_saved_filter_membership(
    run, mapped, modified_side
):
    store = ExplorerStore(run)
    ref = service.save_selection(run, mapped["map_ref"], nodes=["N0"])["selection_ref"]
    selection = json.loads(store.read(ref))
    selection["membership"]["observations"].remove("o1")
    selection["membership_sha256"] = hashlib.sha256(
        service._json(selection["membership"])
    ).hexdigest()
    forged = store.put(
        "explorer_selection",
        service._json(selection),
        mime_type="application/json",
        parents=tuple(store.describe(ref)["parents"]),
    )
    pair = [forged, ref] if modified_side == "left" else [ref, forged]
    with pytest.raises(ValueError, match="Saved membership differs"):
        service.compare_selections(run, *pair)


def test_even_unmapped_source_bytes_must_verify(run):
    from cs_copilot.explorer.cli import _reference_inputs

    inputs = _reference_inputs()
    dataset = service.import_dataset(run, *inputs)
    mapped = service.open_map(run, dataset["dataset_ref"])
    selection = service.save_selection(run, mapped["map_ref"], nodes=["N7"])["selection_ref"]
    source = json.loads(ExplorerStore(run).read(dataset["dataset_ref"]))["source_refs"][
        "assays.csv"
    ]
    path = run.run.artifacts[source.rsplit("/", 1)[1]].relative_path
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        with S3.open(run.layout.artifact_rel_path(path), "wb") as out:
            out.write(inputs[1].replace(b"nM", b"pM"))
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        service.compare_selections(run, selection, selection)


def test_largest_occupancy_outside_preview_still_sets_scale_and_exact_group_counts():
    nodes = [f"N{i}" for i in range(300)]
    records = [(f"A{i:03}", "1") for i in range(301)]
    points = [
        {"compound_id": compound, "batch_id": batch, "node": nodes[min(i, 299)]}
        for i, (compound, batch) in enumerate(records)
    ]
    map_doc = {
        "grid": [nodes],
        "method": {"name": "test-geometry"},
        "node_counts": {node: 1 if node != "N299" else 2 for node in nodes},
        "points": points,
    }
    left = {"structure_records": records, "observations": []}
    right = {"structure_records": [], "observations": []}
    result = compare_memberships(map_doc, left, right, 256)
    summary = result["comparison_map"]
    assert summary["scale_max"] == 2 and summary["grid_shape"] == [1, 300]
    assert summary["cell_preview"] == {"total_cells": 300, "returned_cells": 256, "complete": False}
    assert [c["node"] for c in summary["cells"]] == nodes[:256]
    assert result["source_compounds"]["left_only"] == {
        "count": 301,
        "preview": [c for c, _ in records[:100]],
    }


@pytest.mark.parametrize(
    ("selector", "label"),
    [
        ({}, "All mapped records"),
        ({"nodes": []}, "No nodes selected"),
        ({"compounds": ["A"]}, "Compound A"),
        ({"nodes": ["N1", "N2", "N3", "N4"]}, "Nodes N1, N2, N3 (+1 more)"),
        ({"compounds": ["A", "x" * 500]}, "2 compounds selected (IDs omitted)"),
        ({"compounds": ["A\nB"]}, "1 compound selected (IDs omitted)"),
    ],
)
def test_selector_labels_remain_bounded_and_do_not_truncate_source_ids(selector, label):
    assert selection_label(selector) == label
