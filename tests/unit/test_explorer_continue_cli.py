import hashlib
import json
import os

import pytest

from cs_copilot.commands import main
from cs_copilot.examples.explorer import reference_inputs
from cs_copilot.explorer import child_run, service
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="local continuation uses POSIX directory descriptors"
)


def _files(directory):
    return {
        str(p.relative_to(directory)): (
            p.stat().st_mtime_ns,
            hashlib.sha256(p.read_bytes()).digest(),
        )
        for p in directory.rglob("*")
        if p.is_file()
    }


@pytest.fixture
def source(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "workspace"
    session = "source-chat"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("SESSION_ID", session)
    with S3.scoped_session_prefix(f"sessions/{session}"):
        parent = RunContext.create("mcp-session", session_id=session, run_id="source")
        dataset = service.import_dataset(parent, *reference_inputs())
        mapped = service.open_map(parent, dataset["dataset_ref"])
        saved = service.save_selection(parent, mapped["map_ref"], nodes=["N7"])

        def cli(*args):
            main(["explorer", *args])
            return json.loads(capsys.readouterr().out)

        yield workspace, parent, saved, cli


def _args(ref, child="new-analysis"):
    return ("continue", "--session-id", "source-chat", "--selection", ref, "--child-run-id", child)


def test_owner_can_continue_a_completed_source_and_resume_child_after_more_work(source):
    workspace, parent, saved, cli = source
    parent.complete()
    parent_dir = workspace / "sessions/source-chat/workflows/source"
    original = _files(parent_dir)
    args = _args(saved["selection_ref"])
    result = cli(*args)
    assert result["run_id"] == "new-analysis" and result["counts"] == saved["counts"]
    assert result["source"]["selection_ref"] == saved["selection_ref"]
    assert result["membership_sha256"] == saved["membership_sha256"]
    assert result["continuation_ref"].startswith("cscopilot://runs/new-analysis/artifacts/")
    assert cli(*args) == result
    child = RunContext.load("new-analysis", session_id="source-chat")
    assert child.events[0].payload["run"]["constraints"] == {
        "explorer_continuation": result["source"]
    }
    child_dir = parent_dir.with_name("new-analysis")
    assert (child_dir / "manifest.json").is_file() and (
        child_dir / "artifacts/index.json"
    ).is_file()
    mapped = cli("map", "--dataset", result["dataset_ref"])
    selected = cli("save", "--map", mapped["map_ref"], "--compound", "A")
    exported = cli("export", "--selection", selected["selection_ref"])
    assert exported["counts"]["assay_observations"] == 2
    assert [(r["observation_id"], r["relation"]) for r in selected["observations"]] == [
        ("r01", "="),
        ("r02", "<"),
    ]
    child.update_working_set(
        current={"map": mapped["map_ref"], "selection": selected["selection_ref"]}
    )
    later = child.refresh().working_set
    before_retry = _files(child_dir)
    assert cli(*args) == result
    assert child.refresh().working_set == later and _files(child_dir) == before_retry
    child.complete()
    closed = _files(child_dir)
    assert cli(*args) == result and _files(child_dir) == closed
    assert _files(parent_dir) == original


def test_unrelated_child_and_unbound_sources_are_refused_before_mutation(source, capsys):
    workspace, parent, saved, cli = source
    ref = saved["selection_ref"]
    workflows = workspace / "sessions/source-chat/workflows"

    def reject(arguments, message):
        with pytest.raises(SystemExit):
            cli(*arguments)
        assert message in capsys.readouterr().err

    reject(_args(ref), "completed source")
    parent.complete()
    reject(("continue", "--selection", ref, "--child-run-id", "new-analysis"), "--session-id")
    reject(_args(ref, child="source"), "different from the completed")
    for unsupported in ("cscopilot://handoffs/private", "my project pin"):
        reject(_args(unsupported), "Expected a cscopilot://runs/")
    assert not (workflows / "new-analysis").exists()
    with pytest.raises(SystemExit):
        cli(
            "continue", "--selection", ref, "--child-run-id", "elsewhere", "--session-id", "missing"
        )
    capsys.readouterr()
    assert not (workspace / "sessions/missing").exists()
    unrelated = RunContext.create("mcp-session", session_id="source-chat", run_id="new-analysis")
    unrelated_dir = workflows / unrelated.layout.run_id
    before = _files(unrelated_dir)
    reject(_args(ref), "already belongs to different work")
    assert _files(unrelated_dir) == before
    (workflows / "unbound-empty").mkdir()
    reject(_args(ref, "unbound-empty"), "no events")
    assert not list((workflows / "unbound-empty").iterdir())


def test_owner_retry_after_creation_interrupted_and_untrusted_workspace(
    source, monkeypatch, capsys
):
    workspace, parent, saved, cli = source
    parent.complete()
    args = _args(saved["selection_ref"])
    with monkeypatch.context() as m:

        def interrupted(*args):
            raise RuntimeError("simulated interruption")

        m.setattr(child_run, "import_continuation", interrupted)
        with pytest.raises(SystemExit):
            cli(*args)
        assert "simulated interruption" in capsys.readouterr().err
    assert cli(*args)["counts"] == saved["counts"]
    alias = workspace.with_name("alias")
    alias.symlink_to(workspace, target_is_directory=True)
    with pytest.raises(SystemExit):
        cli(*_args(saved["selection_ref"], "linked"), "--workspace", str(alias))
    assert "symlink" in capsys.readouterr().err
    workspace.chmod(0o770)
    try:
        with pytest.raises(SystemExit):
            cli(*_args(saved["selection_ref"], "shared"))
        assert "owned by you" in capsys.readouterr().err
    finally:
        workspace.chmod(0o700)
    assert not (workspace / "sessions/source-chat/workflows/shared").exists()
