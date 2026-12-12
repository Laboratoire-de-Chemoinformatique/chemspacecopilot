import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from cs_copilot import client_setup, commands


def _plugin(root, client):
    market = ".agents/plugins" if client == "codex" else ".claude-plugin"
    catalog = json.loads((root / market / "marketplace.json").read_bytes())
    assert catalog["name"] == "chemspace-local"
    [entry] = catalog["plugins"]
    source = entry["source"]["path"] if client == "codex" else entry["source"]
    return root / source


@pytest.fixture
def hosts(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user data"))
    monkeypatch.delenv("CHEMSPACE_WORKSPACE", raising=False)
    server = str(tmp_path / "python env" / "cscopilot-mcp")
    monkeypatch.setattr(client_setup, "_mcp_executable", lambda distribution: server)
    monkeypatch.setattr(
        client_setup, "_template_root", lambda distribution: Path(__file__).resolve().parents[2]
    )
    monkeypatch.setattr(client_setup.shutil, "which", lambda name: name)
    markets = {}
    versions = {}
    writes = []

    def native(client, *args, as_json=False):
        codex = client == "codex"
        if args == ("marketplace", "list", "--json"):
            catalog = []
            if client in markets:
                item = {"name": "chemspace-local"}
                if codex:
                    item.update(
                        root=str(markets[client]), marketplaceSource={"sourceType": "local"}
                    )
                else:
                    item.update(path=str(markets[client]), source="directory")
                catalog.append(item)
            return {"marketplaces": catalog} if codex else catalog
        if args == ("list", "--json"):
            installed = []
            if client in versions:
                key = "pluginId" if codex else "id"
                installed.append(
                    {
                        key: client_setup.SELECTOR,
                        "version": versions[client],
                        "enabled": True,
                        "scope": "user",
                    }
                )
            return {"installed": installed} if codex else installed
        writes.append((client, args[0]))
        if args[:2] == ("marketplace", "add"):
            markets[client] = Path(args[2])
        elif args[0] in ("add", "install", "update"):
            assert args[1] == client_setup.SELECTOR
            assert args[2:] == (() if codex else ("--scope", "user"))
            plugin = _plugin(markets[client], client)
            versions[client] = json.loads((plugin / f".{client}-plugin/plugin.json").read_bytes())[
                "version"
            ]
        else:
            pytest.fail(f"Unexpected host operation: {args}")

    monkeypatch.setattr(client_setup, "_native", native)
    return markets, versions, writes, server


def test_setup_cli_install_repeat_and_independent_upgrade(tmp_path, hosts, capsys):
    markets, versions, writes, server = hosts
    target = tmp_path / "space one"
    commands.main(["setup", "codex", "claude", "--workspace", str(target)])
    assert "Restart claude" in capsys.readouterr().out
    assert markets["codex"] == markets["claude"] == client_setup._market_location()
    assert writes == [
        ("codex", "marketplace"),
        ("codex", "add"),
        ("claude", "marketplace"),
        ("claude", "install"),
    ]
    first = versions["codex"]
    assert versions["claude"] == first and "+local." in first
    root = markets["codex"]
    source = _plugin(root, "codex")
    assert source == _plugin(root, "claude")
    for manifest in (".mcp.json", ".codex-plugin/plugin.json"):
        spec = json.loads((source / manifest).read_bytes())["mcpServers"]["chemspace-copilot"]
        assert spec["command"] == server and spec["env"]["USE_S3"] == "false"
        assert spec["args"] == [
            "--default-profile",
            "explorer",
            "--default-workspace",
            str(target),
            "--local-handoffs-if-explorer",
        ]
    writes.clear()
    commands.main(["setup", "codex", "claude", "--workspace", str(target)])
    assert not writes
    commands.main(["setup", "claude", "--workspace", str(tmp_path / "space two")])
    assert writes == [("claude", "update")] and versions["claude"] != first
    assert _plugin(root, "codex") == source and versions["codex"] == first
    assert _plugin(root, "claude") != source


def test_updated_skill_refreshes_both_installed_host_caches(tmp_path, monkeypatch, hosts):
    _, versions, writes, _ = hosts
    repository = client_setup._template_root("cs-copilot")
    templates = tmp_path / "templates"
    skill = Path("plugins/chemspace-copilot/skills/chemspace-explorer/SKILL.md")
    for source in (
        *client_setup._MARKETS,
        *(client_setup._PLUGIN_DIR / p for p in client_setup._PLUGIN_FILES),
    ):
        target = templates / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repository / source).read_bytes())
    (templates / skill).write_text("Previous Explorer skill")
    monkeypatch.setattr(client_setup, "_template_root", lambda distribution: templates)
    client_setup.setup_clients(["codex", "claude"])
    previous = versions.copy()
    writes.clear()

    (templates / skill).write_bytes((repository / skill).read_bytes())
    client_setup.setup_clients(["codex", "claude"])
    assert writes == [("codex", "add"), ("claude", "update")]
    assert versions["codex"] == versions["claude"] != previous["codex"]
    root = client_setup._market_location()
    for client in versions:
        current = _plugin(root, client) / "skills/chemspace-explorer/SKILL.md"
        assert current.read_bytes() == (repository / skill).read_bytes()


def test_generated_full_server_preserves_profile_overrides(tmp_path, hosts, monkeypatch):
    from cs_copilot.mcp.__main__ import _parse_args

    client_setup.setup_clients(["codex", "claude"], tmp_path / "workspace")
    root = client_setup._market_location()
    for client, manifest in (("codex", ".codex-plugin/plugin.json"), ("claude", ".mcp.json")):
        document = json.loads((_plugin(root, client) / manifest).read_bytes())
        spec = document["mcpServers"]["chemspace-copilot"]
        monkeypatch.setenv("USE_S3", spec["env"]["USE_S3"])
        for profile in ("explorer", "explorer-readonly", "standard"):
            monkeypatch.setenv("CS_COPILOT_MCP_PROFILE", profile)
            effective = _parse_args(spec["args"])
            assert effective.profile == profile
            assert effective.local_handoffs is (profile != "standard")


def test_refuse_other_market_and_modified_generated_files(tmp_path, hosts):
    markets, _, writes, _ = hosts
    root = client_setup._market_location()
    markets["claude"] = tmp_path / "unrelated publisher"
    with pytest.raises(RuntimeError, match="another marketplace"):
        client_setup.setup_clients(["codex", "claude"])
    assert not writes and not root.exists()
    markets.clear()
    root.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Move it aside"):
        client_setup.setup_clients(["codex"])
    assert not writes and not list(root.iterdir())
    root.rmdir()
    client_setup.setup_clients(["codex"])
    source = _plugin(root, "codex")
    (source / "user-content").write_text("local edit")
    writes.clear()
    with pytest.raises(RuntimeError, match="templates have changed"):
        client_setup.setup_clients(["codex"])
    assert not writes and (source / "user-content").read_text() == "local edit"


def test_partial_install_retries_known_marketplace(tmp_path, monkeypatch, hosts):
    _, versions, writes, _ = hosts
    native = client_setup._native

    def fail_install(client, *args, **kwargs):
        if client == "claude" and args[0] == "install":
            raise RuntimeError("Claude installation interrupted")
        return native(client, *args, **kwargs)

    monkeypatch.setattr(client_setup, "_native", fail_install)
    with pytest.raises(RuntimeError, match="interrupted"):
        client_setup.setup_clients(["codex", "claude"])
    assert set(versions) == {"codex"}
    writes.clear()
    monkeypatch.setattr(client_setup, "_native", native)
    client_setup.setup_clients(["codex", "claude"])
    assert writes == [("claude", "install")]


def test_full_and_cpu_console_scripts_and_packaged_data_are_independent(tmp_path, monkeypatch):
    full = tmp_path / "env/share/chemspace-copilot/client-setup"
    private = tmp_path / "site/chemspace_explorer/_runtime/client-setup"
    for directory in (full, private):
        directory.mkdir(parents=True)
    monkeypatch.setattr(
        client_setup, "__file__", str(private.parent / "cs_copilot/client_setup.py")
    )
    scripts = str(tmp_path / "scripts")
    monkeypatch.setattr(
        client_setup.sysconfig,
        "get_path",
        lambda key: scripts if key == "scripts" else str(tmp_path / "env"),
    )
    assert client_setup._template_root("cs-copilot-explorer") == private
    assert client_setup._template_root("cs-copilot") == full
    mock = Mock(side_effect=lambda name, *, path: os.path.join(path, name))
    monkeypatch.setattr(client_setup.shutil, "which", mock)
    monkeypatch.setattr(client_setup.importlib.util, "find_spec", lambda name: object())
    for distribution, script in (
        ("cs-copilot", "cscopilot-mcp"),
        ("cs-copilot-explorer", "chemspace-explorer-mcp"),
    ):
        assert client_setup._mcp_executable(distribution) == os.path.join(scripts, script)
        mock.assert_called_with(script, path=scripts)
    mock.reset_mock()
    monkeypatch.setattr(client_setup.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match=r"cs-copilot-explorer wheel with its \[mcp\] extra"):
        client_setup.setup_clients(["claude"], distribution="cs-copilot-explorer")
    mock.assert_called_once_with("chemspace-explorer-mcp", path=scripts)


def test_workspace_matches_explorer_default_and_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("CHEMSPACE_WORKSPACE", raising=False)
    assert (
        client_setup._workspace(None) == (Path.home() / ".local/share/chemspace-copilot").resolve()
    )
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "own"))
    assert client_setup._workspace(None) == tmp_path / "own"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", "relative")
    with pytest.raises(ValueError, match="absolute"):
        client_setup._workspace(None)
    monkeypatch.chdir(tmp_path)
    assert client_setup._workspace(Path("chosen")) == tmp_path / "chosen"
