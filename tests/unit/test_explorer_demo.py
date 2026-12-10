"""The CLI can inspect the bundled map before loading the Agno runtime."""

import json
import sys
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
