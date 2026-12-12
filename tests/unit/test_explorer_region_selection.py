"""A saved grid rectangle keeps its exact geometry and original scientific evidence."""

import json

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.workflows import RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path.resolve() / "workspace"))
    return RunContext.create("mcp-session", session_id="region")


@pytest.fixture
def map_ref(run):
    dataset = service.import_dataset(run, *_reference_inputs())
    return service.open_map(run, dataset["dataset_ref"])["map_ref"]


def test_region_corners_and_membership_reopen_under_original_node_filter(run, map_ref):
    cells = ["N3", "N4", "N6", "N7"]
    ref_nodes = service.save_selection(run, map_ref, nodes=cells)
    store = ExplorerStore(run)
    assert "region" not in ref_nodes
    assert "region_bounds" not in ref_nodes
    assert "region_corner_nodes" not in ref_nodes
    assert "region" not in json.loads(store.read(ref_nodes["selection_ref"]))
    saved = service.save_selection(run, map_ref, region=["N6", "N4"], name="Review")
    assert saved["region"] == ["N3", "N7"]
    assert saved["region_bounds"] == [0, 1, 1, 2]
    assert saved["region_corner_nodes"] == ["N3", "N4", "N6", "N7"]
    assert saved["membership_sha256"] == ref_nodes["membership_sha256"]
    doc = json.loads(store.read(saved["selection_ref"]))
    assert doc["schema_version"] == 1 and doc["region"] == saved["region"]
    assert doc["selector"] == {"nodes": cells}
    assert "region_bounds" not in doc
    assert "region_corner_nodes" not in doc
    assert saved["counts"] == {
        "source_compounds": 3,
        "structure_records": 3,
        "assay_observations": 4,
    }
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"]) for r in saved["observations"]
    ] == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
        ("r04", "=", "0.05", "µM"),
    ]
    assert (
        service.save_selection(run, map_ref, region=["N7", "N3"])["selection_ref"]
        == saved["selection_ref"]
    )
    reopened = RunContext.resume(run.layout.run_id, session_id=run.layout.session_id)
    events_before = tuple(e.event_id for e in reopened.events)
    old_page = service.inspect_view(reopened, map_ref, nodes=cells, cursor=2, limit=1)
    assert service.inspect_view(reopened, map_ref, region=["N4", "N6"], cursor=2, limit=1) == {
        **old_page,
        "region": ["N3", "N7"],
        "region_bounds": [0, 1, 1, 2],
        "region_corner_nodes": ["N3", "N4", "N6", "N7"],
    }
    page = service.get_selection(reopened, saved["selection_ref"], cursor=3, limit=1)
    assert page["region"] == ["N3", "N7"] and [
        r["observation_id"] for r in page["observations"]
    ] == ["r04"]
    assert page["region_bounds"] == saved["region_bounds"]
    assert page["region_corner_nodes"] == saved["region_corner_nodes"]
    result = service.compare_selections(
        reopened, saved["selection_ref"], ref_nodes["selection_ref"]
    )
    assert result["left_label"] == "Region N3 to N7"
    assert result["source_compounds"]["both"] == {"count": 3, "preview": ["A", "B", "C"]}
    assert service.read_selection_export(
        reopened, saved["selection_ref"]
    ) == service.read_selection_export(reopened, ref_nodes["selection_ref"])
    assert tuple(e.event_id for e in reopened.events) == events_before


def test_single_node_and_region_of_empty_nodes_remain_distinct(run, map_ref):
    single = service.save_selection(run, map_ref, region=["N7", "N7"])
    assert single["region_corner_nodes"] == ["N7", "N7", "N7", "N7"]
    explicit = service.save_selection(run, map_ref, nodes=["N7"])
    assert (
        single["region"] == ["N7", "N7"]
        and single["membership_sha256"] == explicit["membership_sha256"]
    )
    assert (
        service.compare_selections(run, single["selection_ref"], explicit["selection_ref"])[
            "left_label"
        ]
        == "Region N7"
    )

    first = service.save_selection(run, map_ref, region=["N0", "N1"])
    assert first["region_corner_nodes"] == ["N0", "N1", "N0", "N1"]
    column = service.inspect_view(run, map_ref, region=["N6", "N3"])
    assert column["region_corner_nodes"] == ["N3", "N3", "N6", "N6"]
    second = service.save_selection(run, map_ref, region=["N2", "N2"])
    assert first["counts"] == {
        "source_compounds": 0,
        "structure_records": 0,
        "assay_observations": 0,
    }
    assert first["membership_sha256"] == second["membership_sha256"]
    assert first["selection_ref"] != second["selection_ref"]
    assert service.get_selection(run, first["selection_ref"])["region"] == ["N0", "N1"]
    result = service.export_selection(run, first["selection_ref"])
    store = ExplorerStore(run)
    assert (
        store.read(result["sdf_ref"]) == b""
        and len(store.read(result["csv_ref"]).splitlines()) == 1
    )


@pytest.mark.parametrize(
    "selector",
    [
        {"region": []},
        {"region": ["N3"]},
        {"region": ["N3", "N4", "N5"]},
        {"region": ["N3", None]},
        {"region": "N3"},
        {"region": ["", "N3"]},
        {"region": ["N99", "N3"]},
        {"region": ["N3", "N7"], "nodes": []},
        {"region": ["N3", "N7"], "compounds": []},
    ],
)
def test_invalid_rectangles_fail_before_publishing(run, map_ref, selector):
    events_before = tuple(e.event_id for e in run.events)
    for operation in (service.inspect_view, service.save_selection):
        with pytest.raises(ValueError, match=r"region|selector"):
            operation(run, map_ref, **selector)
    assert tuple(e.event_id for e in run.events) == events_before


@pytest.mark.parametrize(
    ("grid", "counts"),
    [
        ([], {}),
        ([[]], {}),
        ([["N0"], []], {"N0": 0}),
        ([["N0", "N0"]], {"N0": 0}),
        ([["N0", "N1"]], {"N0": 0}),
    ],
)
def test_empty_or_inconsistent_grid_has_no_unambiguous_region(grid, counts):
    with pytest.raises(ValueError, match="grid|registered"):
        service._region_nodes({"grid": grid, "node_counts": counts}, ["N0", "N0"])


@pytest.mark.parametrize(
    ("region", "stored_nodes"),
    [
        (["N7", "N6"], ["N6", "N7"]),  # correct expanded nodes, reversed persisted corners
        (["N6", "N7"], ["N7"]),  # missing empty node, scientific rows still match
        (["N7", "N7"], ["N6", "N7"]),  # surplus empty node, scientific rows still match
    ],
)
def test_persisted_region_must_agree_with_all_canonical_nodes(run, map_ref, region, stored_nodes):
    saved = service.save_selection(run, map_ref, region=["N6", "N7"])
    store = ExplorerStore(run)
    doc = json.loads(store.read(saved["selection_ref"]))
    doc["region"], doc["selector"] = region, {"nodes": stored_nodes}
    forged = store.put(
        "explorer_selection",
        service._json(doc),
        mime_type="application/json",
        parents=tuple(store.describe(saved["selection_ref"])["parents"]),
    )
    for read in (
        lambda: service.get_selection(run, forged),
        lambda: service.compare_selections(run, saved["selection_ref"], forged),
        lambda: service.read_selection_export(run, forged),
    ):
        with pytest.raises(ValueError, match="Saved region"):
            read()


def test_rectangle_uses_descriptor_geometry_and_preserves_distinct_batches(run):
    registry = b"compound_id,batch_id,smiles\nA,1,CCO\nA,2,CCO\nA,3,CCCCCCCC\nB,1,CCO\n"
    assay_header = _reference_inputs()[1].splitlines(keepends=True)[0]
    dataset = service.import_dataset(run, registry, assay_header)
    mp = service.open_map(run, dataset["dataset_ref"])
    rect = service.inspect_view(run, mp["map_ref"], region=["N1", "N6"], limit=1)
    assert rect["region"] == ["N0", "N7"]
    assert rect["map_summary"]["method"] == "rdkit-descriptor-grid/v1"
    assert rect["counts"] == {
        "source_compounds": 2,
        "structure_records": 4,
        "assay_observations": 0,
    }
    assert rect["next_cursor"] == 1
