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


@pytest.mark.parametrize("standalone", [True, False])
def test_local_handoffs_validate_before_bootstrap(monkeypatch, tmp_path, standalone):
    from cs_copilot.mcp import __main__ as entrypoint
    from cs_copilot.mcp import profiles

    monkeypatch.setattr(profiles, "_supports_local_handoffs", lambda: True)
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", "explorer")
    monkeypatch.setattr(entrypoint, "bootstrap", lambda config: pytest.fail("created a run"))
    assert not entrypoint._parse_args([], explorer_only=standalone).local_handoffs
    for option in ("--local-handoffs", "--local-handoffs-if-explorer"):
        assert entrypoint._parse_args([option], explorer_only=standalone).local_handoffs
        for transport in ("sse", "streamable-http"):
            with pytest.raises(SystemExit) as failed:
                entrypoint.main([option, "--transport", transport], explorer_only=standalone)
            assert failed.value.code == 2
        with monkeypatch.context() as s3:
            s3.setenv("USE_S3", "true")
            with pytest.raises(SystemExit):
                entrypoint.main([option], explorer_only=standalone)
    with pytest.raises(SystemExit):
        entrypoint.main(["--local-handoffs", "--profile", "standard"], explorer_only=standalone)
    assert not (tmp_path / "workspace").exists()


def test_generated_handoff_flag_respects_full_standard_override(monkeypatch):
    from cs_copilot.mcp.__main__ import _parse_args

    monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", "standard")
    monkeypatch.setenv("USE_S3", "false")
    args = _parse_args(["--default-profile", "explorer", "--local-handoffs-if-explorer"])
    assert args.profile == "standard" and not args.local_handoffs


@pytest.mark.parametrize("missing", ["supports_dir_fd", "O_NOFOLLOW", "O_NONBLOCK"])
def test_generated_local_handoffs_degrade_when_filesystem_support_is_missing(
    monkeypatch, missing, capsys
):
    from cs_copilot.mcp import __main__ as entrypoint
    from cs_copilot.mcp import profiles

    if missing == "supports_dir_fd":
        monkeypatch.setattr(profiles.os, missing, set())
    else:
        monkeypatch.delattr(profiles.os, missing, raising=False)
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", "explorer")
    assert not entrypoint._parse_args(["--local-handoffs-if-explorer"]).local_handoffs
    with pytest.raises(SystemExit):
        entrypoint._parse_args(["--local-handoffs"])
    assert "Launch without --local-handoffs" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        entrypoint._parse_args(["--local-handoffs-if-explorer", "--transport=sse"])
    monkeypatch.setenv("USE_S3", "true")
    with pytest.raises(SystemExit):
        entrypoint._parse_args(["--local-handoffs-if-explorer"])


def test_local_handoffs_cannot_mount_as_http_app(monkeypatch):
    from cs_copilot.mcp import profiles
    from cs_copilot.mcp.context import MCPAgentContext
    from cs_copilot.mcp.server import build_server

    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setattr(profiles, "_supports_local_handoffs", lambda: True)
    server = build_server(MCPAgentContext(), profile="explorer", local_handoffs=True)
    for mount in (server.sse_app, server.streamable_http_app):
        with pytest.raises(ValueError, match="stdio"):
            mount()
    with pytest.raises(ValueError, match="profile"):
        build_server(MCPAgentContext(), profile="standard", local_handoffs=True)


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


@pytest.mark.parametrize(
    ("args", "environment_profile", "expected"),
    [
        ([], None, "explorer"),
        ([], "explorer-readonly", "explorer-readonly"),
        (["--default-profile=explorer-readonly"], None, "explorer-readonly"),
        (["--default-profile=standard"], "explorer", "explorer"),
        (["--profile", "standard", "--profile=explorer-readonly"], None, "explorer-readonly"),
        (["--profile=explorer"], "reporting", "explorer"),
        (["--workflow-slug=mcp-session", "--llm-policy=disabled"], None, "explorer"),
    ],
)
def test_lean_profile_uses_the_resolved_cli_or_environment_value(
    monkeypatch, args, environment_profile, expected
):
    from cs_copilot.mcp.__main__ import _parse_args

    monkeypatch.delenv("CS_COPILOT_MCP_PROFILE", raising=False)
    monkeypatch.delenv("CS_COPILOT_MCP_LLM_POLICY", raising=False)
    if environment_profile:
        monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", environment_profile)
    parsed = _parse_args(args, explorer_only=True)
    assert parsed.profile == expected
    assert parsed.workflow_slug is None


@pytest.mark.parametrize(
    ("args", "env", "reason"),
    [
        (["--profile=reporting"], {}, "explorer-readonly profiles"),
        (["--profile", "explorer", "--profile=standard"], {}, "explorer-readonly profiles"),
        (["--default-profile", "reporting"], {}, "explorer-readonly profiles"),
        (
            ["--default-profile=explorer-readonly"],
            {"CS_COPILOT_MCP_PROFILE": "standard"},
            "explorer-readonly profiles",
        ),
        ([], {"CS_COPILOT_MCP_PROFILE": "invalid-profile"}, "explorer-readonly profiles"),
        (["--llm-policy=agno-model"], {}, "cannot run an Agno team"),
        ([], {"CS_COPILOT_MCP_LLM_POLICY": "agno-model"}, "cannot run an Agno team"),
        (["--enable-agno-team-tool"], {}, "cannot run an Agno team"),
        (["--workflow-slug=dataset-normalization"], {}, "catalog workflows"),
    ],
)
def test_lean_server_rejects_unsupported_modes_before_bootstrap(
    monkeypatch, capsys, args, env, reason
):
    from cs_copilot.mcp import __main__ as launcher

    monkeypatch.setattr(launcher, "load_dotenv", lambda: None)
    monkeypatch.setattr(launcher, "require_mcp", lambda: None)
    monkeypatch.setattr(launcher, "bootstrap", lambda cfg: pytest.fail("unexpected bootstrap"))
    monkeypatch.delenv("CS_COPILOT_MCP_PROFILE", raising=False)
    monkeypatch.delenv("CS_COPILOT_MCP_LLM_POLICY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as rejected:
        launcher.main(args, explorer_only=True, prog="chemspace-explorer-mcp")
    assert rejected.value.code == 2
    assert reason in capsys.readouterr().err


def test_lean_resume_checks_run_type_and_preserves_compatibility_tools(monkeypatch, tmp_path):
    from cs_copilot.mcp import __main__ as launcher
    from cs_copilot.mcp import server

    selections = {}
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("CS_COPILOT_MCP_PROFILE", raising=False)
    monkeypatch.delenv("CS_COPILOT_MCP_LLM_POLICY", raising=False)
    monkeypatch.setattr(launcher, "load_dotenv", lambda: None)
    monkeypatch.setattr(launcher, "require_mcp", lambda: None)
    monkeypatch.setattr(launcher, "configure_logging", lambda level: None)
    monkeypatch.setattr(launcher, "bootstrap", lambda config: config)

    class Server:
        def run(self, transport):
            selections["transport"] = transport

    def build(config, **kw):
        selections.update(kw)
        assert config.run_id == "saved" and config.workflow_slug == "mcp-session"
        return Server()

    monkeypatch.setattr(server, "build_server", build)
    monkeypatch.setenv("CS_COPILOT_RUN_ID", "saved")
    launcher.main(["--profile=explorer-readonly"], explorer_only=True)
    assert selections["profile"] == "explorer-readonly"
    assert selections["workflow_slug"] is None
    assert selections["include_chatgpt_compat"] and selections["include_resources"]
    assert not selections["include_prompts"] and not selections["enable_agno_team_tool"]
    assert selections["transport"] == "stdio"
