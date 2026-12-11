"""Check that only successful, selection-bound property analyses become visible."""

from importlib.resources import files

import pytest

from cs_copilot.explorer import medchaimist, service
from cs_copilot.explorer.analysis import analyze_properties
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.workflows import RunContext


@pytest.fixture
def selected(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "store"))
    run = RunContext.create("mcp-session", session_id="lab")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = service.import_dataset(
        run,
        *(
            fixture.joinpath(n).read_bytes()
            for n in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    mapped = service.open_map(run, dataset["dataset_ref"])
    left = service.save_selection(run, mapped["map_ref"], nodes=["N7"], name="Stereo pair")
    right = service.save_selection(run, mapped["map_ref"], nodes=["N3"])
    return run, left, right


def provider(version):
    def compute(rows):
        return {
            "provider": "MedChAImist",
            "version": version,
            "operation": "mol_properties",
            "units": {"mw": "Da", "tpsa": "Å²"},
            "records": [
                {
                    **r,
                    "mw": 90.08,
                    "logp": -0.55,
                    "hbd": 2,
                    "hba": 2,
                    "tpsa": 57.53,
                    "rotatable_bonds": 1,
                    "rings": 0,
                    "aromatic_rings": 0,
                    "qed": 0.454,
                    "lipinski_violations": 0,
                }
                for r in rows
            ],
        }

    return compute


def test_reopen_automatically_and_pin_an_older_analysis(selected, monkeypatch):
    run, left, right = selected
    selection = left["selection_ref"]
    assert "properties" not in service.get_selection(run, selection)
    monkeypatch.setattr(medchaimist, "compute_mol_properties", provider("0.5.3"))
    first = analyze_properties(run, selection)
    monkeypatch.setattr(medchaimist, "compute_mol_properties", provider("0.5.4"))
    second = analyze_properties(run, selection)
    assert first["analysis_ref"] != second["analysis_ref"]
    reopened = RunContext.resume(run.layout.run_id, session_id="lab")
    current = service.get_selection(reopened, selection, cursor=1, limit=1)
    assert current["analysis_ref"] == second["analysis_ref"]
    assert current["membership_sha256"] == left["membership_sha256"]
    assert current["properties"]["records"] == second["properties"]["records"][1:2]
    assert current["observations"][0]["relation"] == "<"
    assert reopened.resolve_working_reference("selection")["ref"] == right["selection_ref"]
    original = service.get_selection(reopened, selection, analysis_ref=first["analysis_ref"])
    assert original["properties"]["version"] == "0.5.3"
    assert "properties" not in service.get_selection(reopened, right["selection_ref"])
    with pytest.raises(ValueError, match="not accepted"):
        service.get_selection(reopened, right["selection_ref"], analysis_ref=first["analysis_ref"])
    store = ExplorerStore(reopened)
    assert store.describe(first["analysis_ref"])["parents"] == [
        selection,
        first["property_data_ref"],
        first["view_ref"],
    ]
    assert b"MedChAImist" in store.read(first["view_ref"])


def test_failed_recalculation_preserves_previous_result(selected, monkeypatch):
    run, left, _ = selected
    monkeypatch.setattr(medchaimist, "compute_mol_properties", provider("0.5.3"))
    accepted = analyze_properties(run, left["selection_ref"])

    def incomplete(rows):
        data = provider("0.6")(rows)
        data["records"] = data["records"][:1]
        return data

    monkeypatch.setattr(medchaimist, "compute_mol_properties", incomplete)
    with pytest.raises(ValueError, match="do not match"):
        analyze_properties(run, left["selection_ref"])
    reopened = service.get_selection(run, left["selection_ref"])
    assert reopened["analysis_ref"] == accepted["analysis_ref"]
    assert reopened["properties"]["records"] == accepted["properties"]["records"]
