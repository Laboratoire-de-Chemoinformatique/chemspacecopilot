"""Private local project pins, exercised across independent CLI processes."""

import json
import os
import sqlite3
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from cs_copilot.explorer import service
from cs_copilot.explorer.cli import _reference_inputs, _workspace_scope
from cs_copilot.explorer.project_pins import _location
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-profile"))
    root = tmp_path / "workspace"
    with _workspace_scope(root, local=True), S3.scoped_session_prefix("sessions/alice"):
        run = RunContext.create("mcp-session", session_id="alice")
        dataset = service.import_dataset(run, *_reference_inputs())
        mapped = service.open_map(run, dataset["dataset_ref"])
        left, right = [
            service.save_selection(run, mapped["map_ref"], nodes=[node]) for node in ("N7", "N3")
        ]
    return root, run, left, right


def _call(cwd, *args, good=True):
    proc = subprocess.run(
        [sys.executable, "-m", "cs_copilot.commands", "explorer", "project", *args],
        cwd=cwd,
        env={
            **os.environ,
            "SESSION_ID": "fresh-client",
            "USE_S3": "true",
            "CHEMSPACE_WORKSPACE": str(cwd / "unrelated"),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    if good:
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)
    return proc


def _pin_args(root, ref, name="Selected", session="alice", project="Analysis"):
    return [
        "pin",
        name,
        "--project",
        project,
        "--selection",
        ref,
        "--workspace",
        str(root),
        "--session-id",
        session,
    ]


def test_two_fresh_clients_reopen_pins_across_project_runs(tmp_path, saved):
    root, run, left, right = saved
    first, second = tmp_path / "first client", tmp_path / "later client"
    first.mkdir()
    second.mkdir()
    args = ["--project", "Analysis"]
    assert not _call(first, "list", *args)["pins"]
    assert not _location()[1].exists()
    for ref, session in [(left["map_ref"], "alice"), (left["selection_ref"], "other")]:
        failed = _call(first, *_pin_args(root, ref, session=session), good=False)
        assert failed.returncode != 0
    assert not _location()[1].exists()
    pin = _call(first, *_pin_args(root, left["selection_ref"]))
    assert pin["workspace"] == str(root) and pin["session_id"] == "alice"
    assert (
        pin["run_id"] == run.layout.run_id
        and pin["selection_sha256"]
        == run.run.artifacts[left["selection_ref"].rsplit("/", 1)[1]].sha256
    )
    assert _call(second, *_pin_args(root, left["selection_ref"])) == pin
    assert _call(second, "list", *args)["pins"] == [pin]
    assert _call(second, "list", "--project", "analysis")["pins"] == []
    reopened = _call(second, "resolve", "Selected", *args, "--limit", "1")
    assert reopened["selection"]["counts"] == left["counts"]
    assert reopened["membership_sha256"] == left["membership_sha256"]
    assert len(reopened["selection"]["observations"]) == 1
    assert not (second / "unrelated").exists()

    # Another workspace and session may deliberately contribute to this project.
    other_root = tmp_path / "other workspace"
    with _workspace_scope(other_root, local=True), S3.scoped_session_prefix("sessions/bob"):
        other = RunContext.create("mcp-session", session_id="bob")
        ds = service.import_dataset(other, *_reference_inputs())
        mp = service.open_map(other, ds["dataset_ref"])
        third = service.save_selection(other, mp["map_ref"], nodes=["N3"])
    pin2 = _call(second, *_pin_args(other_root, third["selection_ref"], "Later", "bob"))
    assert {p["session_id"] for p in _call(first, "list", *args)["pins"]} == {"alice", "bob"}
    resolved = _call(first, "resolve", "Later", *args)
    assert (
        resolved["revision"] == pin2["revision"]
        and resolved["selection"]["counts"] == third["counts"]
    )

    conflict = _call(second, *_pin_args(root, right["selection_ref"]), good=False)
    assert conflict.returncode != 0 and "already names another selection" in conflict.stderr
    _call(second, "unpin", "Selected", *args, "--if-revision", str(pin["revision"]))
    assert _call(first, "resolve", "Selected", *args, good=False).returncode != 0
    rebind = _call(first, *_pin_args(root, right["selection_ref"]))
    stale = _call(
        second, "unpin", "Selected", *args, "--if-revision", str(pin["revision"]), good=False
    )
    assert stale.returncode != 0 and "revision changed" in stale.stderr
    assert _call(first, "resolve", "Selected", *args)["revision"] == rebind["revision"]
    with _workspace_scope(root, local=True), S3.scoped_session_prefix("sessions/alice"):
        assert service.get_selection(run, left["selection_ref"])["counts"] == left["counts"]


def test_competing_pin_writers_and_revalidation(tmp_path, saved):
    root, run, left, right = saved
    cwd = tmp_path

    def race(refs):
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(lambda ref: _call(cwd, *_pin_args(root, ref), good=False), refs))

    responses = race([left["selection_ref"], right["selection_ref"]])
    assert sorted(p.returncode for p in responses) == [0, 1]
    winner = json.loads(next(p.stdout for p in responses if p.returncode == 0))
    assert "already names" in next(p.stderr for p in responses if p.returncode != 0)
    assert [json.loads(p.stdout)["revision"] for p in race([winner["selection_ref"]] * 2)] == [
        winner["revision"]
    ] * 2

    # Damage a transitive raw scientific input: list and removal still work,
    # while both re-pin and resolution must verify the original source bytes.
    with _workspace_scope(root, local=True), S3.scoped_session_prefix("sessions/alice"):
        record = next(r for r in run.run.artifacts.values() if r.artifact_type == "explorer_source")
        with S3.open(run.layout.artifact_rel_path(record.relative_path), "wb") as out:
            out.write(b"changed")
    for params in [
        _pin_args(root, winner["selection_ref"]),
        ["resolve", "Selected", "--project", "Analysis"],
    ]:
        proc = _call(cwd, *params, good=False)
        assert proc.returncode != 0 and "checksum" in proc.stderr
    listed = _call(cwd, "list", "--project", "Analysis")
    assert listed["pins"] == [winner]
    assert "observations" not in json.dumps(listed)
    _call(cwd, "unpin", "Selected", "--project", "Analysis")
    assert _call(cwd, "list", "--project", "Analysis")["pins"] == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX ownership and mode checks")
def test_private_ledger_permissions_and_unsafe_paths(tmp_path, saved):
    root, _, left, _ = saved
    _call(tmp_path, *_pin_args(root, left["selection_ref"]))
    owner, directory = _location()
    database = directory / "pins.sqlite3"
    assert owner == f"uid:{os.geteuid()}"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(database.stat().st_mode) == 0o600
    database.chmod(0o644)
    assert (
        "Private pin storage must be owned by you"
        in _call(tmp_path, "list", "--project", "Analysis", good=False).stderr
    )
    database.chmod(0o600)
    other = directory / "old"
    database.rename(other)
    database.symlink_to(other)
    assert "symbolic link" in _call(tmp_path, "list", "--project", "Analysis", good=False).stderr


def test_stored_digest_and_local_owner_are_checked_on_reopen(tmp_path, saved):
    root, _, left, _ = saved
    pin = _call(tmp_path, *_pin_args(root, left["selection_ref"]))
    database = _location()[1] / "pins.sqlite3"
    with sqlite3.connect(database) as db:
        target = json.loads(
            db.execute("SELECT target FROM events WHERE revision=?", (pin["revision"],)).fetchone()[
                0
            ]
        )
        target["selection_sha256"] = "0" * 64
        db.execute(
            "UPDATE events SET target=? WHERE revision=?", (json.dumps(target), pin["revision"])
        )
    result = _call(tmp_path, "resolve", "Selected", "--project", "Analysis", good=False)
    assert result.returncode != 0 and "verified identity or digest" in result.stderr

    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE events SET owner=? WHERE revision=?", ("different OS account", pin["revision"])
        )
    assert not _call(tmp_path, "list", "--project", "Analysis")["pins"]
    not_mine = _call(tmp_path, "unpin", "Selected", "--project", "Analysis", good=False)
    assert not_mine.returncode != 0 and "No active pin" in not_mine.stderr
