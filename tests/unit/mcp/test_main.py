"""Tests for the MCP command-line entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


def test_main_loads_dotenv_before_bootstrap(monkeypatch):
    from cs_copilot.mcp import __main__ as entrypoint
    from cs_copilot.mcp import server as server_module

    calls: list[str] = []

    class FakeServer:
        def run(self, transport: str, **kwargs) -> None:
            calls.append(f"run:{transport}")

    def fake_build_server(*args, **kwargs):
        calls.append("build_server")
        return FakeServer()

    monkeypatch.setattr(entrypoint, "load_dotenv", lambda: calls.append("load_dotenv"))
    monkeypatch.setattr(entrypoint, "require_mcp", lambda: calls.append("require_mcp"))
    monkeypatch.setattr(
        entrypoint,
        "configure_logging",
        lambda log_level: calls.append(f"configure_logging:{log_level}"),
    )
    monkeypatch.setattr(
        entrypoint,
        "apply_session_id",
        lambda session_id: calls.append(f"apply_session_id:{session_id}"),
    )
    monkeypatch.setattr(entrypoint, "bootstrap", lambda config: calls.append("bootstrap") or {})
    monkeypatch.setattr(server_module, "build_server", fake_build_server)

    entrypoint.main(
        [
            "--session-id",
            "dotenv-test",
            "--log-level",
            "warning",
            "--no-tools",
            "--no-prompts",
            "--no-resources",
            "--no-chatgpt-compat",
        ]
    )

    assert calls[:5] == [
        "load_dotenv",
        "require_mcp",
        "configure_logging:warning",
        "apply_session_id:dotenv-test",
        "bootstrap",
    ]
    assert calls[-2:] == ["build_server", "run:stdio"]


def test_profile_precedence_for_direct_and_plugin_launchers(monkeypatch):
    from cs_copilot.mcp.__main__ import _parse_args

    plugin = ["--default-profile", "explorer"]
    monkeypatch.delenv("CS_COPILOT_MCP_PROFILE", raising=False)
    assert _parse_args([]).profile == "standard"
    assert _parse_args(plugin).profile == "explorer"
    monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", "standard")
    assert _parse_args(plugin).profile == "standard"
    monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", "explorer-readonly")
    assert _parse_args(plugin).profile == "explorer-readonly"
    assert _parse_args([*plugin, "--profile", "reporting"]).profile == "reporting"


def test_workspace_fallback_requires_an_absolute_selected_directory(monkeypatch, tmp_path, capsys):
    from cs_copilot.mcp.__main__ import _parse_args

    monkeypatch.delenv("CHEMSPACE_WORKSPACE", raising=False)
    assert _parse_args([]).default_workspace is None
    with pytest.raises(SystemExit) as rejected:
        _parse_args(["--default-workspace", "relative"])
    assert rejected.value.code == 2 and "absolute directory" in capsys.readouterr().err
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", "relative-override")
    with pytest.raises(SystemExit):
        _parse_args(["--default-workspace", str(tmp_path)])


@pytest.mark.parametrize("mode", ["plugin", "override", "direct"])
def test_fresh_launcher_honors_workspace_and_inherited_session(tmp_path, mode):
    pytest.importorskip("mcp.server.fastmcp")
    cwd = tmp_path / "unrelated"
    cwd.mkdir()
    default = tmp_path / "plugin data"
    override = tmp_path / "host data"
    env = {
        **os.environ,
        "SESSION_ID": "inherited-lab",
        "USE_S3": "false",
        "PYTHON_DOTENV_DISABLED": "1",
    }
    env.pop("CHEMSPACE_WORKSPACE", None)
    env.pop("CS_COPILOT_RUN_ID", None)
    args = [
        "--profile",
        "explorer",
        "--llm-policy",
        "disabled",
        "--no-tools",
        "--no-resources",
        "--no-prompts",
        "--no-chatgpt-compat",
    ]
    if mode != "direct":
        args.extend(["--default-workspace", str(default)])
    if mode == "override":
        env["CHEMSPACE_WORKSPACE"] = str(override)

    def launch(directory):
        subprocess.run(
            [sys.executable, "-m", "cs_copilot.mcp", *args],
            input="",
            text=True,
            cwd=directory,
            env=env,
            capture_output=True,
            timeout=60,
            check=True,
        )

    launch(cwd)
    expected = {"plugin": default, "override": override, "direct": cwd / "data"}[mode]
    manifests = list(tmp_path.rglob("manifest.json"))
    assert len(manifests) == 1
    assert manifests[0].parent.parent == expected / "sessions/inherited-lab/workflows"
    run = json.loads(manifests[0].read_bytes())
    assert run["session_id"] == "inherited-lab"
    if mode == "plugin":
        env["CS_COPILOT_RUN_ID"] = run["run_id"]
        reconnect = tmp_path / "another host"
        reconnect.mkdir()
        launch(reconnect)
        assert list(tmp_path.rglob("manifest.json")) == manifests
