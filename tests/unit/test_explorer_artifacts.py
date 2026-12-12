"""The Explorer store keeps authoritative bytes and lineage in the workflow ledger."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Barrier

import pytest

import cs_copilot.storage.client as storage_client
from cs_copilot.execution.tracing import _bind_tool_span
from cs_copilot.explorer.artifacts import ExplorerStore, explorer_registration
from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactIntegrityError, InvalidTransitionError, RunContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setattr(storage_client, "LOCAL_STORAGE_ROOT", tmp_path)
    with S3.scoped_session_prefix("sessions/local"):
        yield RunContext.create("mcp-session", session_id="local", run_id="explore-01")


def test_reopen_preserves_bytes_metadata_and_ordered_parent_refs(run):
    store = ExplorerStore(run)
    left = store.put("dataset", b"A,B\n", mime_type="text/csv")
    right = store.put("dataset", b"A,C\n", mime_type="text/csv")
    projection = store.put("projection", b"{}", mime_type="application/json", parents=(left, right))
    reopened = ExplorerStore(RunContext.resume(run.layout.run_id, session_id=run.layout.session_id))
    assert reopened.read(projection) == b"{}"
    assert reopened.describe(projection) == {
        "ref": projection,
        "kind": "projection",
        "mime_type": "application/json",
        "sha256": sha256(b"{}").hexdigest(),
        "size_bytes": 2,
        "parents": [left, right],
    }
    assert (
        reopened.put("projection", b"{}", mime_type="application/json", parents=(left, right))
        == projection
    )
    assert (
        reopened.put("projection", b"{}", mime_type="application/json", parents=(right, left))
        != projection
    )
    assert (
        reopened.put("summary", b"{}", mime_type="application/json", parents=(left, right))
        != projection
    )


def test_ref_scope_and_process_storage_context(run):
    store = ExplorerStore(run)
    fallback = S3._fallback_prefix
    with S3.scoped_session_prefix("sessions/unrelated"):
        ref = store.put("dataset", b"x", mime_type="text/csv")
        assert store.read(ref) == b"x"
        assert store.describe(ref)["kind"] == "dataset"
        assert S3.current_prefix() == "sessions/unrelated"
        assert S3._fallback_prefix == fallback
        foreign = ref.replace("/explore-01/", "/unrelated/")
        for unsupported in (foreign, ref + "?query=1", ref + " ", "../data", ref + "/extra"):
            with pytest.raises(ValueError):
                store.read(unsupported)
            with pytest.raises(ValueError):
                store.put("plot", b"new", mime_type="text/plain", parents=(unsupported,))
        unknown = "cscopilot://runs/explore-01/artifacts/missing"
        with pytest.raises(KeyError):
            store.describe(unknown)
        with pytest.raises(KeyError):
            store.put("plot", b"new", mime_type="text/plain", parents=(unknown,))


def test_read_and_retry_detect_changed_bytes(run):
    store = ExplorerStore(run)
    ref = store.put("dataset", b"data", mime_type="text/plain")
    record = run.run.artifacts[ref.rsplit("/", 1)[1]]
    with S3.open(run.layout.artifact_rel_path(record.relative_path), "wb") as handle:
        handle.write(b"xxxx")
    with pytest.raises(ArtifactIntegrityError):
        store.read(ref)
    with pytest.raises(ArtifactIntegrityError):
        store.put("dataset", b"data", mime_type="text/plain")
    with pytest.raises(ArtifactIntegrityError):
        store.put("derived", b"output", mime_type="text/plain", parents=(ref,))


def test_concurrent_independent_contexts_record_one_artifact(run):
    stores = [ExplorerStore(RunContext.load(run.layout.run_id)) for _ in range(6)]
    start = Barrier(len(stores))

    def publish(store):
        start.wait()
        return store.put("dataset", b"data", mime_type="text/plain")

    with ThreadPoolExecutor(max_workers=len(stores)) as executor:
        refs = list(executor.map(publish, stores))
    assert len(set(refs)) == 1
    run.refresh()
    assert sum(event.event_type == "artifact_registered" for event in run.events) == 1


def test_retry_after_publication_and_after_terminal_transition(run, monkeypatch):
    store = ExplorerStore(run)
    with monkeypatch.context() as patch:

        def interrupt(*args, **kwargs):
            raise OSError("worker interrupted between publication and registration")

        patch.setattr(run, "register_artifact", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            store.put("dataset", b"saved", mime_type="text/plain")

    ref = store.put("dataset", b"saved", mime_type="text/plain")
    run.complete()
    assert store.put("dataset", b"saved", mime_type="text/plain") == ref
    with pytest.raises(InvalidTransitionError):
        store.put("dataset", b"changed", mime_type="text/plain")
    assert store.read(ref) == b"saved"


def test_kernel_publication_is_attributed_and_reusable_by_local_client(run):
    store = ExplorerStore(run)
    trace = {"span_id": "span-01", "tool_name": "explorer_import"}
    run.append_event("tool_progress", {**trace, "stage": "started"})
    with _bind_tool_span(trace):
        with pytest.raises(ValueError, match="active execution span"):
            store.put("dataset", b"csv", mime_type="text/csv")
        with explorer_registration(tool_name="explorer_import", task_id=None, span_id="span-01"):
            ref = store.put("dataset", b"csv", mime_type="text/csv")
    record = run.run.artifacts[ref.rsplit("/", 1)[1]]
    assert record.producer_tool == "explorer_import"
    assert record.provenance["invocation_span_id"] == "span-01"
    assert record.provenance["registration"] == "automatic"
    run.append_event("tool_progress", {**trace, "stage": "completed"})
    assert store.put("dataset", b"csv", mime_type="text/csv") == ref
    with _bind_tool_span(trace):
        with explorer_registration(tool_name="explorer_import", task_id=None, span_id="span-01"):
            with pytest.raises(ValueError, match="no longer active"):
                store.put("dataset", b"new", mime_type="text/csv")
