"""A registered source selection must survive a new context and round-trip to RDKit."""

import csv
import io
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
