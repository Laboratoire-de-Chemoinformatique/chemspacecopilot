"""Exercise concurrent and interrupted local continuation through independent CLI processes."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.cli import _reference_inputs
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext


@pytest.fixture
def completed_sources(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    selections = []
    with S3.scoped_session_prefix("sessions/author"):
        for compound in ("A", "B"):
            run = RunContext.create("mcp-session", session_id="author")
            dataset = service.import_dataset(run, *_reference_inputs())
            mapped = service.open_map(run, dataset["dataset_ref"])
            saved = service.save_selection(run, mapped["map_ref"], compounds=[compound])
            run.complete()
            selections.append(saved["selection_ref"])
    return workspace, selections


def continue_process(workspace, selection, child, *, stop_after=0):
    # Exit without cleanup immediately after a real artifact registration. Retrying
    # must recover using only the existing immutable objects and durable run ledger.
    script = """
import os, sys
from cs_copilot.commands import main
from cs_copilot.explorer.artifacts import ExplorerStore

remaining = int(os.environ['STOP_AFTER_REGISTRATIONS'])
original = ExplorerStore.put

def put(self, *args, **kwargs):
    global remaining
    ref = original(self, *args, **kwargs)
    remaining -= 1
    if remaining == 0:
        os._exit(88)
    return ref

if remaining:
    ExplorerStore.put = put
main(sys.argv[1:])
"""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "explorer",
            "continue",
            "--session-id",
            "author",
            "--child-run-id",
            child,
            "--selection",
            selection,
        ],
        cwd=workspace.parent,
        env={**os.environ, "STOP_AFTER_REGISTRATIONS": str(stop_after)},
        timeout=90,
        capture_output=True,
        text=True,
    )


def load_child(child):
    with S3.scoped_session_prefix("sessions/author"):
        return RunContext.load(child, session_id="author", verify_artifacts=True)


def test_process_death_partway_through_registration_can_resume(completed_sources):
    workspace, (source, another) = completed_sources
    child_id = "interrupted-child"
    interrupted = continue_process(workspace, source, child_id, stop_after=2)
    assert interrupted.returncode == 88, interrupted.stderr
    partial = load_child(child_id).run
    assert partial.constraints["explorer_continuation"]["selection_ref"] == source
    assert len(partial.artifacts) == 2
    assert not any(partial.working_set["current"].values())
    wrong = continue_process(workspace, another, child_id)
    assert wrong.returncode != 0
    assert set(load_child(child_id).run.artifacts) == set(partial.artifacts)

    # Two fresh processes resume the same incomplete child concurrently.
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: continue_process(workspace, source, child_id), range(2)))
    assert all(p.returncode == 0 for p in results), [p.stderr for p in results]
    receipt = json.loads(results[0].stdout)
    assert receipt == json.loads(results[1].stdout)
    finished = load_child(child_id)
    assert set(partial.artifacts) <= set(finished.run.artifacts)
    assert finished.run.working_set["current"]["dataset"] == receipt["dataset_ref"]
    assert (
        len([event for event in finished.events if event.event_type == "working_set_updated"]) == 1
    )
    assert receipt["source"]["selection_ref"] == source


def test_competing_parent_runs_cannot_retarget_one_child(completed_sources):
    workspace, sources = completed_sources
    child_id = "competing-child"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda ref: continue_process(workspace, ref, child_id), sources))
    (winner,) = [index for index, result in enumerate(results) if result.returncode == 0]
    receipt = json.loads(results[winner].stdout)
    child = load_child(child_id)
    assert child.run.constraints["explorer_continuation"] == receipt["source"]
    assert receipt["source"]["selection_ref"] == sources[winner]
    assert all(sources[1 - winner] not in str(event.to_dict()) for event in child.events)
    assert len([event for event in child.events if event.event_type == "run_created"]) == 1
