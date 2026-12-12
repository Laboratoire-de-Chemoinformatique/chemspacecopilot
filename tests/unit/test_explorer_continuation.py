"""A continuation pins its scientific origin while becoming independent of the parent."""

import codecs
import json

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.explorer.continuation import import_continuation, read_completed_selection
from cs_copilot.explorer.handoff import (
    export_handoff,
    open_handoff,
    share_selection,
    verify_continuation_source,
)
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "private"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    monkeypatch.setenv("USE_S3", "false")
    registry, _, sdf = _reference_inputs()
    registry = registry.replace(
        b"compound_id,batch_id,smiles", b"Sample,Lot,Original SMILES,internal"
    ).splitlines()
    registry = b"\n".join([registry[0], *(row + b",internal-only" for row in registry[1:])]) + b"\n"
    header = codecs.BOM_UTF8 + b"Note,Read,Sample,Lot,assay_id,endpoint,Bound,Value,unit\r\n"
    obs_a = b'"two\r\nlines",ra,A,A1,Test,IC50,<,001.50,nM\r\n'
    obs_b = b"B,rb,B,B1,Test,IC50,=,2.00,nM\r\n"
    obs_c = b"unselected,rc,C,C1,Test,IC50,>,3,nM\r\n"
    mapping = {
        "registry": {"compound_id": "Sample", "batch_id": "Lot", "smiles": "Original SMILES"},
        "assays": {
            "observation_id": "Read",
            "compound_id": "Sample",
            "batch_id": "Lot",
            "relation": "Bound",
            "value": "Value",
        },
    }
    with S3.scoped_session_prefix("sessions/owner"):
        run = RunContext.create("mcp-session", session_id="owner")
        data = service.import_dataset(
            run, registry, header + obs_a + obs_c + obs_b, sdf, column_mapping=mapping
        )
        mapped = service.open_map(run, data["dataset_ref"])
        saved = service.save_selection(run, mapped["map_ref"], compounds=["A", "B"])
    return root, run, saved, (header, obs_a, obs_b, sdf)


def test_owner_validates_before_child_creation_then_reopens_independently(source, tmp_path):
    root, run, saved, (header, a, b, sdf) = source
    with pytest.raises(ValueError, match="completed"):
        read_completed_selection(run, saved["selection_ref"])
    with S3.scoped_session_prefix("sessions/owner"):
        run.transition_run("running")
        run.complete()
        prepared = read_completed_selection(run, saved["selection_ref"])
        child = RunContext.create(
            "mcp-session",
            session_id="owner",
            constraints={"explorer_continuation": prepared.source},
        )
    result = import_continuation(child, prepared)
    store = ExplorerStore(child)
    dataset = json.loads(store.read(result["dataset_ref"]))
    assert dataset["derived_from"] == {**prepared.source, "counts": saved["counts"]}
    assert result["continuation_ref"] == dataset["continuation_ref"]
    assert store.describe(result["continuation_ref"])["parents"] == []
    assert store.describe(result["dataset_ref"])["parents"] == [
        dataset["source_refs"]["registry.csv"],
        dataset["source_refs"]["assays.csv"],
        dataset["source_refs"]["structures.sdf"],
        result["continuation_ref"],
    ]
    assert (
        store.read(dataset["source_refs"]["registry.csv"])
        == b"compound_id,batch_id,smiles\r\nA,A1,C[C@H](O)C(=O)O\r\nB,B1,C[C@@H](O)C(=O)O\r\n"
    )
    assert store.read(dataset["source_refs"]["assays.csv"]) == header + a + b
    assert (
        store.read(dataset["source_refs"]["structures.sdf"])
        == b"$$$$\n".join(sdf.split(b"$$$$\n")[:2]) + b"$$$$\n"
    )
    assert dataset["column_mapping"]["assays"]["observation_id"] == "Read"
    assert dataset["column_mapping"]["registry"]["smiles"] == "smiles"

    # The child is usable after the owner's storage disappears. Its completed
    # parent supplied neither a model nor read access to any further records.
    source_path = root / "sessions/owner" / run.layout.run_root
    source_path.rename(tmp_path / "detached-parent")
    with S3.scoped_session_prefix("sessions/owner"):
        child = RunContext.resume(child.layout.run_id, session_id="owner")
        mapped = service.open_map(child, result["dataset_ref"])
        assert mapped["method"]["name"] == "rdkit-descriptor-grid/v1"
        edited = service.save_selection(
            child, mapped["map_ref"], compounds=["A"], name="New selection"
        )
        page = service.get_selection(child, edited["selection_ref"], include_depictions=True)
        assert (
            page["derived_from"] == dataset["derived_from"]
            and page["continuation_ref"] == result["continuation_ref"]
        )
        assert [r["relation"] for r in page["observations"]] == ["<"]
        exported = service.export_selection(child, edited["selection_ref"])
        assert store.read(exported["csv_ref"]) == header + a
        assert b"C[C@H](O)C(=O)O" in store.read(dataset["source_refs"]["registry.csv"])
        before = list(child.events)
        assert import_continuation(child, prepared) == result
        assert (
            child.events == before
            and child.run.working_set["current"]["selection"] == edited["selection_ref"]
        )


def test_handoff_continuation_restricts_grants_links_equal_memberships_and_detects_damage(source):
    root, run, saved, _ = source
    with S3.scoped_session_prefix("sessions/owner"):
        # A different immutable selector with identical rows and membership digest.
        alldata = service.save_selection(run, saved["map_ref"], compounds=["A", "B", "C"])
        same = service.save_selection(run, saved["map_ref"])
        assert alldata["membership_sha256"] == same["membership_sha256"]
        assert alldata["selection_ref"] != same["selection_ref"]
    with S3.scoped_session_prefix("sessions/receiver"):
        child = RunContext.create("mcp-session", session_id="receiver")
    read = share_selection(run, saved["selection_ref"])
    with pytest.raises(PermissionError, match="read-only"):
        export_handoff(child, read["handoff_ref"], continue_analysis=True)
    with S3.scoped_session_prefix("sessions/receiver"):
        assert not child.refresh().artifacts
    handles = [
        share_selection(run, s["selection_ref"], include_exports=True)["handoff_ref"]
        for s in (alldata, same)
    ]
    outputs = [export_handoff(child, h, continue_analysis=True) for h in handles]
    assert outputs[0]["dataset_ref"] != outputs[1]["dataset_ref"]
    assert outputs[0]["snapshot_sha256"] != outputs[1]["snapshot_sha256"]
    assert outputs[0]["continuation_ref"] != outputs[1]["continuation_ref"]
    assert outputs[0]["output_sha256"] == outputs[1]["output_sha256"]
    ordinary = export_handoff(child, handles[0])
    assert ordinary == {
        k: v
        for k, v in outputs[0].items()
        if k not in {"dataset_ref", "continuation_ref", "snapshot_sha256"}
    }
    with S3.scoped_session_prefix("sessions/receiver"):
        store = ExplorerStore(child)
        for record in child.refresh().artifacts.values():
            body = store.read(
                f"cscopilot://runs/{child.layout.run_id}/artifacts/{record.artifact_id}"
            )
            assert b"cscopilot://handoffs/" not in body
        repeat = export_handoff(child, handles[0], continue_analysis=True)
        assert (
            repeat == outputs[0]
            and child.run.working_set["current"]["dataset"] == outputs[1]["dataset_ref"]
        )
        verify_continuation_source(handles[0], outputs[0]["source"])
        with pytest.raises(ValueError, match="differs"):
            verify_continuation_source(handles[1], outputs[0]["source"])
        item = store.describe(outputs[0]["continuation_ref"])
        record = child.run.artifacts[item["ref"].rsplit("/", 1)[-1]]
        (
            root / "sessions/receiver" / child.layout.artifact_rel_path(record.relative_path)
        ).write_bytes(b"broken")
        with pytest.raises(ArtifactIntegrityError, match="checksum"):
            service.open_map(child, outputs[0]["dataset_ref"])
    assert "derived_from" not in open_handoff(handles[0])


def test_empty_child_has_no_manufactured_companion_and_canonical_assay_header_survives(source):
    _, run, _, _ = source
    assay = (
        codecs.BOM_UTF8
        + b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\r\n"
    )
    with S3.scoped_session_prefix("sessions/owner"):
        imported = service.import_dataset(
            run,
            b"compound_id,batch_id,smiles,private\nx,x-1,CCO,do-not-copy\n",
            assay + b"q,x,x-1,a,value,=,0.10,nM\r\n",
        )
        grid = service.open_map(run, imported["dataset_ref"])
        empty = service.save_selection(run, grid["map_ref"], compounds=[])
        run.transition_run("running")
        run.complete()
        prepared = read_completed_selection(run, empty["selection_ref"])
        child = RunContext.create(
            "mcp-session",
            session_id="owner",
            constraints={"explorer_continuation": prepared.source},
        )
        result = import_continuation(child, prepared)
        assert result["counts"] == {
            "source_compounds": 0,
            "structure_records": 0,
            "assay_observations": 0,
        }
        store = ExplorerStore(child)
        doc = json.loads(store.read(result["dataset_ref"]))
        assert set(doc["source_refs"]) == {"registry.csv", "assays.csv"}
        assert "private" not in repr(doc) and "do-not-copy" not in repr(doc)
        mapped = service.open_map(child, result["dataset_ref"])
        saved = service.save_selection(child, mapped["map_ref"])
        exported = service.export_selection(child, saved["selection_ref"])
        assert store.read(exported["csv_ref"]) == assay and store.read(exported["sdf_ref"]) == b""
