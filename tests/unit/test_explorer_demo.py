"""The CLI can inspect the bundled map before loading the Agno runtime."""

import json
import os
import socket
import sys
import webbrowser
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from cs_copilot.commands import main


def test_no_arguments_keep_interactive_entrypoint(monkeypatch):
    repl = ModuleType("cs_copilot.cli")
    repl.main = Mock()
    monkeypatch.setitem(sys.modules, "cs_copilot.cli", repl)
    main([])
    repl.main.assert_called_once_with()


def test_demo_displays_map_and_original_observations(capsys):
    main(["demo", "--node", "N7"])
    output = capsys.readouterr().out
    assert "[N7:2]" in output
    assert "2 compounds" in output and "3 observations" in output
    assert "r01" in output and "= 10 nM" in output
    assert "r02" in output and "< 10 nM" in output
    assert "r04" not in output


def test_demo_json_and_empty_node(capsys):
    main(["demo", "--json"])
    view = json.loads(capsys.readouterr().out)
    assert view["selection_counts"] == {"compounds": 3, "observations": 4}
    assert view["exclusions"] == {"D": "invalid_structure"}
    main(["demo", "--node", "N0", "--json"])
    empty = json.loads(capsys.readouterr().out)
    assert empty["node"] == "N0" and empty["observations"] == []


def test_demo_rejects_unknown_node(capsys):
    with pytest.raises(SystemExit) as error:
        main(["demo", "--node", "N77"])
    assert error.value.code != 0
    assert "Unknown node" in capsys.readouterr().err


def test_html_demo_reopens_the_same_selection_and_view(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "lab records"
    target = tmp_path / "new folder" / "selection.html"
    monkeypatch.setenv("USE_S3", "true")
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("network call")))
    monkeypatch.setattr(webbrowser, "open", Mock(side_effect=AssertionError("browser launch")))
    main(
        [
            "demo",
            "--node",
            "N7",
            "--html",
            str(target),
            "--workspace",
            str(workspace),
            "--session-id",
            "review",
            "--json",
        ]
    )
    saved = json.loads(capsys.readouterr().out)
    assert saved["node"] == "N7"
    assert saved["workspace"] == str(workspace) and saved["storage_backend"] == "local"
    assert saved["session_id"] == "review" and saved["run_id"] in saved["selection_ref"]
    assert saved["downloaded"] == {"view_ref": str(target)}
    assert saved["exclusions"] == [
        {"compound_id": "D", "batch_id": "D1", "reason": "invalid_smiles"}
    ]
    assert saved["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    assert os.environ["USE_S3"] == "true"

    monkeypatch.setenv("USE_S3", "false")
    elsewhere = tmp_path / "second"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    main(
        [
            "explorer",
            "get",
            "--selection",
            saved["selection_ref"],
            "--workspace",
            str(workspace),
            "--session-id",
            saved["session_id"],
            "--html",
            "reopened.html",
        ]
    )
    reopened = json.loads(capsys.readouterr().out)
    assert reopened["view_ref"] == saved["view_ref"]
    assert reopened["membership_sha256"] == saved["membership_sha256"]
    assert [(row["observation_id"], row["relation"]) for row in reopened["observations"]] == [
        ("r01", "="),
        ("r02", "<"),
        ("r03", "="),
    ]
    assert Path("reopened.html").read_bytes() == target.read_bytes()
    assert b"Saved selection" in target.read_bytes()


def test_html_demo_empty_region_and_no_overwrite(tmp_path, monkeypatch, capsys):
    root = tmp_path / "lab"
    output = tmp_path / "empty.html"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    monkeypatch.setenv("SESSION_ID", "chosen")
    args = ["demo", "--html", str(output), "--node", "N0"]
    main(args)
    message = capsys.readouterr().out
    assert all(
        label in message for label in ("N0", str(output), str(root), "chosen", "cscopilot://runs/")
    )
    assert b"No assay observations in this selection." in output.read_bytes()
    original = output.read_bytes()
    previous = set(root.rglob("manifest.json"))
    assert len(previous) == 1
    with pytest.raises(SystemExit):
        main(args)
    assert "Output already exists" in capsys.readouterr().err
    assert output.read_bytes() == original and set(root.rglob("manifest.json")) == previous
    with pytest.raises(SystemExit):
        main(["demo", "--html", str(tmp_path / "unknown.html"), "--node", "N77"])
    assert "Unknown node" in capsys.readouterr().err
    assert set(root.rglob("manifest.json")) == previous
