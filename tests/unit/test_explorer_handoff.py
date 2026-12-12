"""Selection handoffs pin one immutable source within the configured local workspace."""

import hashlib
import json
import os
import secrets
import shutil
import sqlite3
import stat
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.explorer.comparison import compare_shared_memberships
from cs_copilot.explorer.handoff import (
    compare_local_handoffs,
    export_handoff,
    open_handoff,
    share_selection,
)
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, RunContext


@pytest.fixture
def example(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "workspace"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    monkeypatch.setenv("USE_S3", "false")
    with S3.scoped_session_prefix("sessions/producer"):
        run = RunContext.create("mcp-session", session_id="producer")
        imported = service.import_dataset(run, *_reference_inputs())
        mapped = service.open_map(run, imported["dataset_ref"])
        saved = service.save_selection(run, mapped["map_ref"], nodes=["N7"])
    return root, run, saved


def test_independent_reader_pages_only_the_saved_selection(example, tmp_path):
    root, run, saved = example
    receipt = share_selection(run, saved["selection_ref"])
    assert "workspace" not in receipt
    assert receipt["membership_sha256"] == saved["membership_sha256"]
    script = """
import json, sys
from cs_copilot.explorer.handoff import open_handoff
from cs_copilot.storage import S3
default = S3._fallback_prefix
with S3.scoped_session_prefix("sessions/consumer"):
    page = open_handoff(sys.stdin.read(), cursor=1, limit=1)
    assert S3.current_prefix() == "sessions/consumer"
assert S3._fallback_prefix == default
print(json.dumps(page))
"""
    consumer = tmp_path / "separate project"
    consumer.mkdir()
    events = root / "sessions/producer/workflows" / run.layout.run_id / "events"
    before = set(events.iterdir())
    other = subprocess.run(
        [sys.executable, "-c", script],
        input=receipt["handoff_ref"],
        text=True,
        cwd=consumer,
        capture_output=True,
        env={**os.environ, "SESSION_ID": "consumer"},
        timeout=45,
        check=True,
    )
    page = json.loads(other.stdout)
    assert set(events.iterdir()) == before
    assert not (root / "sessions/consumer").exists()
    assert page["selection_ref"] == saved["selection_ref"]
    assert page["selection_sha256"] == receipt["selection_sha256"]
    assert page["membership_sha256"] == receipt["membership_sha256"]
    assert [r["compound_id"] for r in page["compounds"]] == ["B"]
    assert [(r["observation_id"], r["relation"]) for r in page["observations"]] == [("r02", "<")]
    assert page["next_cursor"] == 2 and page["counts"] == saved["counts"]
    assert page["selection_nodes"] == {
        "complete": True,
        "nodes": [{"node": "N7", "compound_count": 2}],
    }
    assert "map_summary" not in page and "workspace" not in page
    assert open_handoff(receipt["handoff_ref"], cursor=2)["next_cursor"] is None


def test_racing_retries_are_stable_and_other_selections_get_new_handles(example):
    _, run, saved = example
    with ThreadPoolExecutor(max_workers=2) as workers:
        grants = list(workers.map(lambda _: share_selection(run, saved["selection_ref"]), range(2)))
    assert grants[0] == grants[1]
    with S3.scoped_session_prefix("sessions/producer"):
        empty = service.save_selection(run, saved["map_ref"], compounds=[])
    other = share_selection(run, empty["selection_ref"])
    assert other["handoff_ref"] != grants[0]["handoff_ref"]
    opened = open_handoff(other["handoff_ref"])
    assert opened["counts"]["source_compounds"] == 0
    assert opened["selection_nodes"] == {"complete": True, "nodes": []}
    with pytest.raises(ValueError, match="saved Explorer selection"):
        share_selection(run, saved["map_ref"])


def test_handles_refuse_wrong_workspaces_malformed_inputs_and_altered_source(
    example, tmp_path, monkeypatch
):
    root, run, saved = example
    ref = share_selection(run, saved["selection_ref"])["handoff_ref"]
    with pytest.raises(ValueError, match="Unknown selection handoff"):
        open_handoff("cscopilot://handoffs/" + secrets.token_hex(32))
    for value in (saved["selection_ref"], ref + "/more", ref + "?cursor=1", "../../notes.txt"):
        with pytest.raises(ValueError) as error:
            open_handoff(value)
        assert value not in str(error.value)
    copy = tmp_path / "different workspace"
    shutil.copytree(root, copy)
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(copy))
    with pytest.raises(ValueError, match="different workspace"):
        open_handoff(ref)
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    source = next(a for a in run.run.artifacts.values() if a.artifact_type == "explorer_source")
    raw = root / "sessions/producer" / run.layout.artifact_rel_path(source.relative_path)
    raw.write_bytes(b"changed source")
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        open_handoff(ref)


def test_private_store_verified_target_and_link_boundaries(example, tmp_path, monkeypatch):
    root, run, saved = example
    ref = share_selection(run, saved["selection_ref"])["handoff_ref"]
    private = root / ".chemspace-handoffs"
    database = private / "selections.sqlite3"
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert stat.S_IMODE(database.stat().st_mode) == 0o600
    first_event = next((root / "sessions/producer" / run.layout.events_rel_path).glob("*.jsonl"))
    moved = tmp_path / "elsewhere"
    first_event.rename(moved)
    first_event.symlink_to(moved)
    with pytest.raises((PermissionError, ValueError), match="symbolic link|symlink"):
        open_handoff(ref)
    first_event.unlink()
    moved.rename(first_event)
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(alias))
    with pytest.raises(PermissionError, match="symlink"):
        open_handoff(ref)
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    with sqlite3.connect(database) as db:
        target = json.loads(db.execute("SELECT target FROM selections_v1").fetchone()[0])
        target["selection_sha256"] = "0" * 64
        db.execute("UPDATE selections_v1 SET target=?", (json.dumps(target),))
    with pytest.raises(ValueError, match="Invalid selection handoff record"):
        open_handoff(ref)
    database.chmod(0o644)
    with pytest.raises(PermissionError, match="owned by you"):
        open_handoff(ref)


def test_readonly_store_and_live_publisher_do_not_block_readback(example, monkeypatch):
    root, run, saved = example
    ref = share_selection(run, saved["selection_ref"])["handoff_ref"]
    directory = root / ".chemspace-handoffs"
    database = directory / "selections.sqlite3"
    with sqlite3.connect(database) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert open_handoff(ref, limit=1)["membership_sha256"] == saved["membership_sha256"]
    directory.chmod(0o500)
    database.chmod(0o400)
    try:
        assert open_handoff(ref, limit=1)["membership_sha256"] == saved["membership_sha256"]
    finally:
        directory.chmod(0o700)
        database.chmod(0o600)
    monkeypatch.setenv("USE_S3", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "example")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "example")
    monkeypatch.setenv("S3_BUCKET_NAME", "example")
    with pytest.raises(ValueError, match="absolute local workspace"):
        open_handoff(ref)


@pytest.mark.skipif(os.name == "nt", reason="POSIX parent directory permissions")
def test_untrusted_workspace_names_selection_handoffs_and_offers_recovery(example):
    root, run, saved = example
    mode = stat.S_IMODE(root.stat().st_mode)
    root.chmod(mode | 0o020)
    try:
        with pytest.raises(PermissionError) as failure:
            share_selection(run, saved["selection_ref"])
    finally:
        root.chmod(mode)
    message = str(failure.value)
    assert "private selection handoff storage" in message and str(root) in message
    assert "Create the source run in a private local workspace" in message
    assert not (root / ".chemspace-handoffs").exists()


@pytest.fixture
def recipient(example):
    with S3.scoped_session_prefix("sessions/recipient"):
        return RunContext.create("mcp-session", session_id="recipient")


def test_legacy_grants_remain_read_only_after_explicit_export_permission(example, recipient):
    root, run, saved = example
    selection = saved["selection_ref"]
    legacy = share_selection(run, selection)
    database = root / ".chemspace-handoffs/selections.sqlite3"
    # Independently reproduce the v1 serialized target and token.
    record = json.dumps(
        {
            "workspace": str(root),
            "session_id": run.layout.session_id,
            "run_id": run.layout.run_id,
            "selection_ref": selection,
            "selection_sha256": ExplorerStore(run).describe(selection)["sha256"],
            "membership_sha256": saved["membership_sha256"],
        },
        sort_keys=True,
    )
    with sqlite3.connect(database) as db:
        [(stored, nonce, token)] = db.execute("SELECT target, nonce, token FROM selections_v1")
    assert stored == record
    assert hashlib.sha256(nonce + record.encode()).hexdigest() == token
    assert legacy["handoff_ref"] == "cscopilot://handoffs/" + token
    grant = share_selection(run, selection, include_exports=True)
    assert grant["handoff_ref"] != legacy["handoff_ref"]
    assert share_selection(run, selection, include_exports=False) == legacy
    assert share_selection(run, selection, include_exports=True) == grant
    for receipt in (legacy, grant):
        assert open_handoff(receipt["handoff_ref"])["include_exports"] is receipt["include_exports"]
    assert legacy["include_exports"] is False and grant["include_exports"] is True
    with pytest.raises(PermissionError, match="read-only"):
        export_handoff(recipient, legacy["handoff_ref"])
    with pytest.raises(ValueError, match="boolean"):
        share_selection(run, selection, include_exports="true")
    assert not recipient.run.artifacts


def test_export_from_completed_source_publishes_only_selected_artifacts_in_recipient(
    example, recipient
):
    root, source, saved = example
    with S3.scoped_session_prefix("sessions/producer"):
        original = service.export_selection(source, saved["selection_ref"])
        source.transition_run("running")
        source.complete()
    source_events = root / "sessions/producer" / source.layout.events_rel_path
    before = set(source_events.iterdir())
    grant = share_selection(source, saved["selection_ref"], include_exports=True)
    handle = grant["handoff_ref"]
    result = export_handoff(recipient, handle)
    assert result["run_id"] == recipient.layout.run_id and result["session_id"] == "recipient"
    assert set(result) == {
        "session_id",
        "run_id",
        "source",
        "membership_sha256",
        "provenance_ref",
        "counts",
        "csv_ref",
        "sdf_ref",
        "output_sha256",
        "manifest_ref",
    }
    assert result["source"] == {
        key: grant[key]
        for key in (
            "run_id",
            "session_id",
            "selection_ref",
            "selection_sha256",
            "membership_sha256",
        )
    }
    assert result["counts"] == saved["counts"]
    assert result["membership_sha256"] == original["membership_sha256"]
    assert result["output_sha256"] == original["output_sha256"]
    store = ExplorerStore(recipient)
    provenance = result["provenance_ref"]
    assert store.describe(provenance)["parents"] == []
    assert json.loads(store.read(provenance)) == {"schema_version": 1, "source": result["source"]}
    for kind in ("sdf", "csv"):
        ref = result[kind + "_ref"]
        assert ref.startswith(f"cscopilot://runs/{recipient.layout.run_id}/artifacts/")
        assert store.describe(ref)["parents"] == [provenance]
        data = store.read(ref)
        assert data == ExplorerStore(source).read(original[kind + "_ref"])
        assert hashlib.sha256(data).hexdigest() == result["output_sha256"][kind]
    assert store.describe(result["manifest_ref"])["parents"] == [
        provenance,
        result["csv_ref"],
        result["sdf_ref"],
    ]
    assert json.loads(store.read(result["manifest_ref"])) == {
        **{key: value for key, value in result.items() if key != "manifest_ref"},
        "schema_version": 1,
    }
    for ref in (result["manifest_ref"], result["csv_ref"], result["sdf_ref"], provenance):
        assert handle.encode() not in store.read(ref)
    assert "population_accounting" not in result and "source_sha256" not in result
    with pytest.raises(ValueError, match="separate recipient"):
        export_handoff(source, handle)
    assert set(source_events.iterdir()) == before


def test_partial_export_retries_reuse_files_and_reverify_source(example, recipient, monkeypatch):
    root, source, saved = example
    handle = share_selection(source, saved["selection_ref"], include_exports=True)["handoff_ref"]
    working_set = dict(recipient.run.working_set)
    put = ExplorerStore.put
    with monkeypatch.context() as patch:

        def interrupted(self, kind, *args, **kwargs):
            if kind == "explorer_structure_export":
                raise OSError("interrupted export")
            return put(self, kind, *args, **kwargs)

        patch.setattr(ExplorerStore, "put", interrupted)
        with pytest.raises(OSError, match="interrupted export"):
            export_handoff(recipient, handle)
    partial = set(recipient.run.artifacts)
    assert len(partial) == 2
    assert {r.artifact_type for r in recipient.run.artifacts.values()} == {
        "explorer_handoff_provenance",
        "explorer_assay_export",
    }
    exported = export_handoff(recipient, handle)
    assert len(recipient.run.artifacts) == 4 and partial <= recipient.run.artifacts.keys()
    assert export_handoff(recipient, handle) == exported
    assert recipient.run.working_set == working_set
    original = next(
        a for a in source.run.artifacts.values() if a.artifact_type == "explorer_source"
    )
    raw = root / "sessions/producer" / source.layout.artifact_rel_path(original.relative_path)
    raw.write_bytes(b"damaged")
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        export_handoff(recipient, handle)
    assert len(recipient.run.artifacts) == 4


def test_compare_grants_verifies_one_shared_source_and_changes_neither_run(
    example, recipient, monkeypatch
):
    root, run, left = example
    with S3.scoped_session_prefix("sessions/producer"):
        right = service.save_selection(run, left["map_ref"], compounds=["B", "C"])
        run.transition_run("running")
        run.complete()
    grants = [
        share_selection(run, left["selection_ref"]),
        share_selection(run, right["selection_ref"], include_exports=True),
    ]
    handles = [g["handoff_ref"] for g in grants]
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    reads = Counter()
    read = ExplorerStore.read

    def counted_read(store, ref):
        reads[ref] += 1
        return read(store, ref)

    monkeypatch.setattr(ExplorerStore, "read", counted_read)
    fallback = S3._fallback_prefix
    with S3.scoped_session_prefix("sessions/recipient"):
        data = compare_local_handoffs(*handles)
        assert S3.current_prefix() == "sessions/recipient"
    assert S3._fallback_prefix == fallback
    assert {f: f.read_bytes() for f in root.rglob("*") if f.is_file()} == before
    assert reads[left["map_ref"]] == reads[left["dataset_ref"]] == 1
    assert set(reads.values()) == {1}
    assert len(reads) == 7  # Two selections, one map, one dataset, its three original files.
    assert data["session_id"] == "producer" and data["run_id"] == run.layout.run_id
    assert data["map_ref"] == left["map_ref"] and data["dataset_ref"] == left["dataset_ref"]
    for side, grant in zip(("left", "right"), grants, strict=True):
        assert data[side + "_ref"] == grant["selection_ref"]
        assert data[side + "_selection_sha256"] == grant["selection_sha256"]
        assert data[side + "_membership_sha256"] == grant["membership_sha256"]
    expected = {
        "source_compounds": (["B"], ["A"], ["C"]),
        "structure_records": ([("B", "B1")], [("A", "A1")], [("C", "C1")]),
        "observations": (["r03"], ["r01", "r02"], ["r04"]),
    }
    for group, partitions in expected.items():
        for name, ids in zip(("both", "left_only", "right_only"), partitions, strict=True):
            assert data[group][name] == {"count": len(ids), "preview": ids}
    assert data["selection_nodes"] == {
        "count_unit": "distinct_source_compounds",
        "complete": True,
        "scale_max": 2,
        "total_nodes": 2,
        "returned_nodes": 2,
        "nodes": [
            {
                "node": "N3",
                "left_compounds": 0,
                "right_compounds": 1,
                "both_compounds": 0,
                "union_compounds": 1,
            },
            {
                "node": "N7",
                "left_compounds": 2,
                "right_compounds": 1,
                "both_compounds": 1,
                "union_compounds": 2,
            },
        ],
    }
    assert set(data) == {
        "session_id",
        "run_id",
        "dataset_ref",
        "map_ref",
        "left_ref",
        "right_ref",
        "left_selection_sha256",
        "right_selection_sha256",
        "left_membership_sha256",
        "right_membership_sha256",
        *expected,
        "selection_nodes",
    }
    assert all(token not in json.dumps(data) for token in [*handles, "r05", "D1", str(root)])


def test_compare_same_selection_and_empty_do_not_disclose_other_node_members(example):
    _, run, reference = example
    with S3.scoped_session_prefix("sessions/producer"):
        a = service.save_selection(run, reference["map_ref"], compounds=["A"])
        empty = service.save_selection(run, reference["map_ref"], nodes=[])
    a_read = share_selection(run, a["selection_ref"])["handoff_ref"]
    a_export = share_selection(run, a["selection_ref"], include_exports=True)["handoff_ref"]
    empty_ref = share_selection(run, empty["selection_ref"])["handoff_ref"]
    result = compare_local_handoffs(a_read, a_read)
    assert compare_local_handoffs(a_export, a_read) == result
    assert result["selection_nodes"]["nodes"] == [
        {
            "node": "N7",
            "left_compounds": 1,
            "right_compounds": 1,
            "both_compounds": 1,
            "union_compounds": 1,
        }
    ]
    assert all(
        content not in json.dumps(result) for content in ('"B"', '"C"', "N3", "r03", "r04", a_read)
    )
    partial = compare_local_handoffs(empty_ref, a_read)
    assert partial["source_compounds"]["right_only"] == {"count": 1, "preview": ["A"]}
    assert compare_local_handoffs(empty_ref, empty_ref)["selection_nodes"] == {
        "count_unit": "distinct_source_compounds",
        "total_nodes": 0,
        "returned_nodes": 0,
        "complete": True,
        "scale_max": 0,
        "nodes": [],
    }


def test_compare_refuses_different_sessions_and_maps_and_rechecks_both_graphs(example):
    root, run, left = example
    first = share_selection(run, left["selection_ref"])["handoff_ref"]
    with S3.scoped_session_prefix("sessions/producer"):
        right = service.save_selection(run, left["map_ref"], compounds=["B"])
        # Removing the optional SDF changes the dataset and the map even though IDs are identical.
        imported = service.import_dataset(run, *_reference_inputs()[:2])
        another_map = service.open_map(run, imported["dataset_ref"])
        other = service.save_selection(run, another_map["map_ref"], compounds=["B"])
    different_map = share_selection(run, other["selection_ref"])["handoff_ref"]
    with S3.scoped_session_prefix("sessions/different"):
        second_run = RunContext.create(
            "mcp-session", run_id=run.layout.run_id, session_id="different"
        )
        copied = service.import_dataset(second_run, *_reference_inputs())
        mapped = service.open_map(second_run, copied["dataset_ref"])
        same = service.save_selection(second_run, mapped["map_ref"], nodes=["N7"])
    different_session = share_selection(second_run, same["selection_ref"])["handoff_ref"]
    for wrong in (different_map, different_session):
        with pytest.raises(ValueError, match="same source session, run and map"):
            compare_local_handoffs(first, wrong)
    for invalid in (first + "?bad", "cscopilot://handoffs/" + secrets.token_hex(32)):
        with pytest.raises(ValueError) as error:
            compare_local_handoffs(first, invalid)
        assert first not in str(error.value) and invalid not in str(error.value)
    second = share_selection(run, right["selection_ref"])["handoff_ref"]
    assert compare_local_handoffs(first, second)["observations"]["both"]["count"] == 1
    record = run.run.artifacts[right["view_ref"].rsplit("/", 1)[1]]
    view = root / "sessions/producer" / run.layout.artifact_rel_path(record.relative_path)
    view.write_bytes(b"changed view")
    with pytest.raises(ArtifactIntegrityError, match="checksum") as error:
        compare_local_handoffs(first, second)
    assert record.relative_path not in str(error.value) and second not in str(error.value)
    assert compare_local_handoffs(first, first)["observations"]["both"]["count"] == 3


def test_compare_shared_occupancy_counts_all_granted_nodes_before_bounding_display():
    names = [f"node-{n:03d}" for n in range(301)]
    assignments = [
        {"node": name, "compound_id": f"C{i:03d}", "batch_id": "b1"} for i, name in enumerate(names)
    ]
    # Another batch of C000 on a different node is independently authorized on the right.
    assignments.extend(
        [
            {"node": names[299], "compound_id": "C000", "batch_id": "b2"},
            {"node": names[299], "compound_id": "C000", "batch_id": "b3"},
            {"node": names[299], "compound_id": "C299", "batch_id": "b2"},
            {"node": names[299], "compound_id": "C-hidden", "batch_id": "private"},
        ]
    )
    map_doc = {"grid": [names], "points": assignments, "node_counts": dict.fromkeys(names, 1)}
    map_doc["node_counts"][names[299]] = 3
    left = {
        "structure_records": [(f"C{i:03d}", "b1") for i in range(300)],
        "observations": [f"r{i}" for i in range(301)],
    }
    right = {
        "structure_records": [("C000", "b2"), ("C000", "b3"), ("C299", "b2")],
        "observations": [],
    }
    data = compare_shared_memberships(map_doc, left, right, 256)
    summary = data["selection_nodes"]
    assert (
        summary["total_nodes"] == 300
        and summary["returned_nodes"] == 256
        and not summary["complete"]
    )
    assert summary["scale_max"] == 2
    assert [row["node"] for row in summary["nodes"]] == names[:256]
    assert summary["nodes"][0]["both_compounds"] == 0
    assert data["source_compounds"]["both"] == {"count": 2, "preview": ["C000", "C299"]}
    assert data["structure_records"]["both"]["count"] == 0
    assert data["source_compounds"]["left_only"]["count"] == 298
    assert len(data["source_compounds"]["left_only"]["preview"]) == 100
    assert data["observations"]["left_only"]["count"] == 301
    full = compare_shared_memberships(map_doc, left, right, 300)["selection_nodes"]
    assert full["complete"] and full["nodes"][-1] == {
        "node": names[299],
        "left_compounds": 1,
        "right_compounds": 2,
        "both_compounds": 1,
        "union_compounds": 2,
    }
    assert names[300] not in json.dumps(data) and "C-hidden" not in json.dumps(data)
