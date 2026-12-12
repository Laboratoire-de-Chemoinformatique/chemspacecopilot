"""A registered source selection must survive a new context and round-trip to RDKit."""

import csv
import io
import json
from importlib.resources import files

import pytest
from rdkit import Chem

from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.service import (
    compare_selections,
    export_selection,
    get_selection,
    import_dataset,
    inspect_view,
    open_map,
    read_selection_export,
    save_selection,
)
from cs_copilot.workflows import RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "store"))
    return RunContext.create("mcp-session", session_id="lab")


def source():
    root = files("cs_copilot.examples").joinpath("explorer_v1")
    return tuple(
        root.joinpath(name).read_bytes()
        for name in ("registry.csv", "assays.csv", "structures.sdf")
    )


def test_save_restart_and_export(run, tmp_path, monkeypatch):
    inputs = source()
    dataset = import_dataset(run, *inputs)
    assert dataset["counts"] == {
        "source_compounds": 4,
        "structure_records": 4,
        "assay_observations": 5,
    }
    assert dataset["excluded_records"] == 1
    mapped = open_map(run, dataset["dataset_ref"])
    assert mapped["method"]["name"] == "illustrative-reference/v1"
    assert ExplorerStore(run).read(mapped["figure_ref"]).startswith(b"\x89PNG\r\n")
    assert open_map(run, dataset["dataset_ref"])["map_ref"] == mapped["map_ref"]
    saved = save_selection(run, mapped["map_ref"], nodes=["N7"], name="Stereo pair")
    assert saved["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    all_records = save_selection(run, mapped["map_ref"])
    difference = compare_selections(run, saved["selection_ref"], all_records["selection_ref"])
    assert difference["observations"]["right_only"]["preview"] == ["r04"]

    other = tmp_path / "independent-client"
    other.mkdir()
    monkeypatch.chdir(other)
    reopened = RunContext.resume(run.layout.run_id, session_id="lab")
    assert reopened.resolve_working_reference("Stereo pair")["ref"] == saved["selection_ref"]
    observed = get_selection(reopened, saved["selection_ref"], limit=2)
    assert observed["membership_sha256"] == saved["membership_sha256"]
    assert observed["measurement_evidence"]["r02"]["normalized_relation"] == ">"
    assert observed["measurement_evidence"]["r02"]["normalized_value"] == pytest.approx(8.0)
    assert ExplorerStore(reopened).describe(observed["view_ref"])["mime_type"] == "text/html"
    assert observed["next_cursor"] == 2
    assert (
        get_selection(reopened, saved["selection_ref"], cursor=2)["observations"][0][
            "observation_id"
        ]
        == "r03"
    )
    result = export_selection(reopened, saved["selection_ref"])
    store = ExplorerStore(reopened)
    sd = list(Chem.ForwardSDMolSupplier(io.BytesIO(store.read(result["sdf_ref"]))))
    assert [r.GetProp("series_tag") for r in sd] == ["pair-A", "pair-B"]
    assert Chem.MolToSmiles(sd[0]) != Chem.MolToSmiles(sd[1])
    rows = list(csv.DictReader(io.StringIO(store.read(result["csv_ref"]).decode())))
    assert [(r["observation_id"], r["relation"], r["unit"]) for r in rows] == [
        ("r01", "=", "nM"),
        ("r02", "<", "nM"),
        ("r03", "=", "nM"),
    ]
    assert export_selection(reopened, saved["selection_ref"]) == result


def test_arbitrary_input_computes_descriptor_map(run):
    registry, assays, _ = source()
    dataset = import_dataset(run, registry, assays)
    mapped = open_map(run, dataset["dataset_ref"])
    assert mapped["method"]["name"] == "rdkit-descriptor-grid/v1"
    with pytest.raises(ValueError, match="Unknown or excluded"):
        save_selection(run, mapped["map_ref"], compounds=["D"])
    select = save_selection(run, mapped["map_ref"], compounds=["A"])
    assert select["counts"]["assay_observations"] == 2
    assert [r["observation_id"] for r in select["observations"]] == ["r01", "r02"]
    empty = save_selection(run, mapped["map_ref"], compounds=[])
    out = export_selection(run, empty["selection_ref"])
    assert out["counts"]["structure_records"] == 0
    assert ExplorerStore(run).read(out["csv_ref"]).decode().splitlines() == [
        assays.decode().splitlines()[0]
    ]
    with pytest.raises(ValueError, match="Invalid cursor"):
        inspect_view(run, mapped["map_ref"], limit=0)


def test_read_selection_export_preserves_csv_layout_and_original_sd_blocks(run):
    registry, _, sdf = source()
    header = b"note,unit,observation_id,compound_id,batch_id,assay_id,endpoint,relation,value"
    selected = b'"two lines,\r\nquoted",nM,01,A,A1,assay,IC50,<,010'
    other = b"private outside record,nM,02,C,C1,assay,IC50,=,15"
    raw_csv = b"\xef\xbb\xbf" + b"\r\n".join((header, selected, other, b""))
    dataset = import_dataset(run, registry, raw_csv, sdf)
    mapped = open_map(run, dataset["dataset_ref"])
    first_sd_block = sdf.split(b"$$$$\n", 1)[0] + b"$$$$\n"

    for compounds, selected_csv, selected_sdf in (
        (["A"], selected + b"\n", first_sd_block),
        ([], b"", b""),
    ):
        saved = save_selection(run, mapped["map_ref"], compounds=compounds)
        reference = saved["selection_ref"]
        before = tuple(event.event_id for event in run.events)
        rendered = read_selection_export(run, reference)
        assert rendered == {"csv": header + b"\n" + selected_csv, "sdf": selected_sdf}
        run.refresh()
        assert tuple(event.event_id for event in run.events) == before
        normal = export_selection(run, reference)
        store = ExplorerStore(run)
        assert {kind: store.read(normal[f"{kind}_ref"]) for kind in rendered} == rendered


def test_reference_summary_reopens_with_full_membership_on_every_page(run):
    imported = import_dataset(run, *source())
    mapped = open_map(run, imported["dataset_ref"])
    saved = save_selection(run, mapped["map_ref"], compounds=["A"])
    summary = saved["map_summary"]
    assert summary["method"] == "illustrative-reference/v1"
    assert summary["origin"] == "lower-left"
    assert summary["count_unit"] == "distinct_source_compounds"
    assert summary["x"] == {"label": "Grid column", "ticks": ["0", "1", "2"]}
    assert summary["y"] == {"label": "Grid row", "ticks": ["0", "1", "2"]}
    assert [
        (cell["x"], cell["y"], cell["node"], cell["selected_compounds"], cell["total_compounds"])
        for cell in summary["cells"]
    ] == [
        (x, y, node, int(node == "N7"), {"N3": 1, "N7": 2}.get(node, 0))
        for y, line in enumerate(mapped["grid"])
        for x, node in enumerate(line)
    ]
    later = get_selection(run, saved["selection_ref"], cursor=1, limit=1)
    assert later["compounds"] == []
    assert later["map_summary"] == summary
    assert inspect_view(run, mapped["map_ref"], compounds=["A"], limit=1)["map_summary"] == summary


def test_descriptor_summary_counts_distinct_compounds_in_each_selected_cell(run):
    registry = b"compound_id,batch_id,smiles\nA,1,CCO\nA,2,CCO\nA,3,CCCCCCCC\nB,1,CCO\n"
    assays = source()[1].splitlines(keepends=True)[0]
    dataset = import_dataset(run, registry, assays)
    mapped = open_map(run, dataset["dataset_ref"])
    result = inspect_view(run, mapped["map_ref"], nodes=["N0"], limit=1)
    assert result["counts"] == {
        "source_compounds": 2,
        "structure_records": 3,
        "assay_observations": 0,
    }
    summary = result["map_summary"]
    assert summary["method"] == "rdkit-descriptor-grid/v1"
    assert summary["x"] == {
        "label": "molecular weight (Da)",
        "ticks": ["< 200", "[200, 400)", "≥ 400"],
    }
    assert summary["y"] == {"label": "Crippen logP", "ticks": ["< 1", "[1, 3)", "≥ 3"]}
    assert len(summary["cells"]) == 9
    populated = {
        cell["node"]: (cell["selected_compounds"], cell["total_compounds"])
        for cell in summary["cells"]
        if cell["total_compounds"]
    }
    assert populated == {"N0": (2, 2), "N6": (0, 1)}
    empty = inspect_view(run, mapped["map_ref"], nodes=[])["map_summary"]
    assert all(cell["selected_compounds"] == 0 for cell in empty["cells"])


@pytest.mark.parametrize("legacy", ["large", "unknown_method"])
def test_maps_without_supported_inline_geometry_still_return_rows_and_figures(run, legacy):
    imported = import_dataset(run, *source())
    mapped = open_map(run, imported["dataset_ref"])
    store = ExplorerStore(run)
    doc = json.loads(store.read(mapped["map_ref"]))
    if legacy == "large":
        doc["grid"] = [[f"N{i}" for i in range(257)]]
        doc["node_counts"].update({f"N{i}": 0 for i in range(9, 257)})
    else:
        doc["method"] = {"name": "prior-layout"}
    ref = store.put(
        "explorer_map",
        json.dumps(doc).encode(),
        mime_type="application/json",
        parents=(mapped["dataset_ref"], mapped["figure_ref"], mapped["view_ref"]),
    )
    page = inspect_view(run, ref, nodes=["N7"], limit=1)
    assert "map_summary" not in page
    assert page["counts"]["source_compounds"] == 2
    assert page["figure_ref"] == mapped["figure_ref"]
    assert page["next_cursor"] == 1
