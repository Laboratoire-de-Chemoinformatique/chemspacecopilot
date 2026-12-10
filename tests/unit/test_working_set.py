"""Run-scoped working references and pending tasks survive real ledger replays."""

import json

import pytest

import cs_copilot.storage.client as storage_client
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.mcp.session import BootstrapConfig, bootstrap
from cs_copilot.storage import S3
from cs_copilot.workflows import (
    ArtifactIntegrityError,
    EventReplayError,
    InvalidTransitionError,
    RunContext,
)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setattr(storage_client, "LOCAL_STORAGE_ROOT", tmp_path)
    with S3.scoped_session_prefix("sessions/bench"):
        yield bootstrap(BootstrapConfig(session_id="bench"))


def resume(ctx):
    return bootstrap(BootstrapConfig(session_id="bench", run_id=ctx.run_context.layout.run_id))


def test_working_memory_and_external_request_survive_reopen(ctx):
    run = ctx.run_context
    ref = ExplorerStore(run).put("map", b"sample", mime_type="text/plain")
    run.update_working_set(current={"map": ref}, aliases={"lab map": [ref]})
    task = ctx.llm.create_task(task_type="caption", prompt_text="Count selected observations")
    other = resume(ctx)
    working = other.session_state["working_set"]
    assert working["current"] == {"map": ref}
    assert working["pending"] == [task["task_id"]]
    assert task["prompt_text"] not in json.dumps(working)
    assert other.llm.list_tasks() == [task]
    assert other.run_context.resolve_working_reference("LAB MAP") == {
        "status": "resolved",
        "ref": ref,
    }
    assert other.run_context.resolve_working_reference("map") == {"status": "resolved", "ref": ref}
    other.llm.submit_task_result(task_id=task["task_id"], result={"observations": 4})
    assert resume(ctx).llm.list_tasks() == []
    assert ctx.llm.list_tasks() == []


def test_independent_updates_merge_and_conflicting_revision_requires_refresh(ctx):
    run = ctx.run_context
    peer = resume(ctx).run_context
    ref = ExplorerStore(run).put("dataset", b"science", mime_type="text/plain")
    state = run.update_working_set(aliases={"sample": [ref]}, expected_revision=0)
    updated = peer.update_working_set(current={"dataset": ref})
    assert updated["aliases"] == state["aliases"]
    assert peer.update_working_set(current={"dataset": ref})["revision"] == updated["revision"]
    with pytest.raises(InvalidTransitionError, match="revision"):
        run.update_working_set(current={"dataset": None}, expected_revision=state["revision"])
    assert run.update_working_set(current={"dataset": None})["current"] == {}
    assert peer.resolve_working_reference("dataset")["status"] == "not_found"
    run.complete()
    with pytest.raises(InvalidTransitionError, match="terminal"):
        run.update_working_set(aliases={"sample": None})


def test_ambiguous_missing_foreign_and_changed_targets(ctx):
    run = ctx.run_context
    store = ExplorerStore(run)
    ref = store.put("map", b"one", mime_type="text/plain")
    other = store.put("map", b"two", mime_type="text/plain")
    run.update_working_set(aliases={"region": [ref, other]})
    assert run.resolve_working_reference("region") == {
        "status": "ambiguous",
        "matches": sorted([ref, other]),
    }
    with pytest.raises(ValueError, match="this run"):
        run.update_working_set(current={"map": ref.replace(run.layout.run_id, "foreign")})
    with pytest.raises(KeyError):
        run.update_working_set(current={"map": ref.rsplit("/", 1)[0] + "/missing"})
    record = run.run.artifacts[ref.rsplit("/", 1)[1]]
    with S3.open(run.layout.artifact_rel_path(record.relative_path), "wb") as handle:
        handle.write(b"bad")
    with pytest.raises(ArtifactIntegrityError):
        run.resolve_working_reference("region")


def test_old_runs_and_malformed_working_events(ctx):
    run = ctx.run_context
    first_path = run.layout.event_rel_path("00000001")
    with S3.open(first_path, "r") as handle:
        first = json.load(handle)
    del first["payload"]["run"]["working_set"]
    with S3.open(first_path, "w") as handle:
        json.dump(first, handle)
    old = RunContext.resume(run.layout.run_id, session_id="bench")
    state = old.update_working_set(pending={"choice": {"description": "Choose a map"}})
    assert state["pending"]["choice"]["description"] == "Choose a map"
    event_path = old.layout.event_rel_path(f"{state['revision']:08d}")
    with S3.open(event_path, "r") as handle:
        event = json.load(handle)
    event["payload"]["version"] = 999
    with S3.open(event_path, "w") as handle:
        json.dump(event, handle)
    with pytest.raises(EventReplayError):
        RunContext.resume(run.layout.run_id, session_id="bench")


def test_working_update_and_tool_acceptance_are_one_commit(ctx):
    run = ctx.run_context
    ref = ExplorerStore(run).put("map", b"m", mime_type="text/plain")
    patch = {"scope": "run", "version": 1, "current": {"map": ref}}
    for stage in ("started", "failed", "cache_hit"):
        with pytest.raises(EventReplayError):
            run.append_event("tool_progress", {"stage": stage, "working_set_update": patch})
    accepted = run.append_event(
        "tool_progress", {"stage": "result_accepted", "working_set_update": patch}
    )
    assert run.run.working_set["revision"] == accepted.sequence
    with S3.open(run.layout.manifest_rel_path, "r") as handle:
        assert json.load(handle)["working_set"]["current"] == {"map": ref}
    assert resume(ctx).session_state["working_set"]["current"] == {"map": ref}


def test_agno_migrates_only_unambiguous_verified_refs(ctx):
    from cs_copilot.agents.session_runs import _migrate_selected_objects

    run = ctx.run_context
    ref = ExplorerStore(run).put("map", b"m", mime_type="text/plain")
    artifact_id = ref.rsplit("/", 1)[1]
    state = {
        "session_objects": {
            "current": {"map": "map_001", "dataset": "ds_004"},
            "maps": {"map_001": {"artifact_id": artifact_id}},
            "datasets": {"ds_004": {"dataset_path": "/unknown/old-dataset"}},
        }
    }
    _migrate_selected_objects(run, state)
    assert run.resolve_working_reference("map_001")["ref"] == ref
    assert run.resolve_working_reference("map")["ref"] == ref
    assert run.resolve_working_reference("dataset")["status"] == "not_found"
    assert state["working_set_migration"] == {
        "unresolved": ["dataset: ds_004"],
        "unresolved_count": 1,
    }
