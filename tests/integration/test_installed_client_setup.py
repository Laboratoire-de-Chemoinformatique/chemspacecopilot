"""Exercise first-time and repeat setup from an installed ChemSpace wheel."""

import asyncio
import json
import os
import shutil
import subprocess
import threading
import tomllib
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from .claude_plugin_probe import _messages, _prompt, _SelectionTurn
from .test_codex_medchaimist import EXPLORER_TOOLS, codex_tools

PLUGIN = "chemspace-copilot@chemspace-local"
READONLY_TOOLS = {
    "explorer_inspect_view",
    "explorer_get_selection",
    "explorer_compare_selections",
    "search",
    "fetch",
}
OPT_IN = ("CHEMSPACE_TEST_SETUP_CLI", "CHEMSPACE_TEST_CLAUDE", "CHEMSPACE_TEST_CODEX")
pytestmark = pytest.mark.skipif(
    not all(os.getenv(k) for k in OPT_IN),
    reason="Set CHEMSPACE_TEST_SETUP_CLI to the wheel CLI and CHEMSPACE_TEST_CLAUDE and CHEMSPACE_TEST_CODEX to the installed clients",
)


def _run(command, project, env, *, check=True):
    result = subprocess.run(
        command, cwd=project, env=env, capture_output=True, text=True, timeout=120
    )
    if check:
        assert result.returncode == 0, result.stderr or result.stdout
    return result


def _test_environment(tmp_path):
    commands = [shutil.which(os.environ[k]) for k in OPT_IN]
    assert all(commands), "All three opt-in paths must point to installed executables"
    cli, claude, codex = [os.path.abspath(p) for p in commands]
    # Native npm launchers can use /usr/bin/env node. Keep just the client
    # directories and the Node/system utilities on the host's PATH.
    paths = [str(Path(p).parent) for p in (claude, codex, shutil.which("node")) if p]
    path = os.pathsep.join(dict.fromkeys([*paths, *os.defpath.split(os.pathsep)]))
    for executable in (
        "cscopilot",
        "cscopilot-mcp",
        "chemspace-explorer",
        "chemspace-explorer-mcp",
    ):
        assert not shutil.which(executable, path=path), f"The host PATH must exclude {executable}"
    project = tmp_path / "new project"
    home = tmp_path / "user"
    codex_home = home / "codex"
    claude_home = home / "claude"
    for directory in (project, codex_home, claude_home):
        directory.mkdir(parents=True)
    (codex_home / "config.toml").write_text(
        'model_provider = "local-test"\ncheck_for_update_on_startup = false\n'
        "[analytics]\nenabled = false\n[model_providers.local-test]\n"
        'name = "Setup acceptance test"\nbase_url = "http://127.0.0.1:9/v1"\nwire_api = "responses"\n'
    )
    (claude_home / "settings.json").write_text(json.dumps({"language": "English"}))
    env = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "CODEX_HOME": str(codex_home),
        "CLAUDE_CONFIG_DIR": str(claude_home),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_CACHE_HOME": str(home / "cache"),
        "LOCALAPPDATA": str(home / "data"),
        "PATH": path,
        "USE_S3": "false",
        "AGNO_TELEMETRY": "false",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "localhost,127.0.0.1,::1",
    }
    env.update({k: os.environ[k] for k in ("SystemRoot", "PATHEXT") if k in os.environ})
    return cli, claude, codex, project, env


def _register_other_marketplace(root, name, claude, codex, project, env):
    def write(relative, data):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data))

    plugin = {
        "name": "lab-note",
        "version": "1.0.0",
        "description": "An unrelated local notebook plugin.",
    }
    source = "./plugins/lab-note"
    write(
        ".agents/plugins/marketplace.json",
        {
            "name": name,
            "plugins": [{"name": "lab-note", "source": {"source": "local", "path": source}}],
        },
    )
    write(
        ".claude-plugin/marketplace.json",
        {
            "name": name,
            "owner": {"name": "Lab"},
            "plugins": [{"name": "lab-note", "source": source}],
        },
    )
    for manifest in (".claude-plugin", ".codex-plugin"):
        write(f"plugins/lab-note/{manifest}/plugin.json", plugin)
    for client, verb in ((claude, "install"), (codex, "add")):
        _run([client, "plugin", "marketplace", "add", str(root)], project, env)
        _run([client, "plugin", verb, "lab-note@" + name], project, env)


def _native_inventory(claude, codex, project, env):
    """Use each installed client's public inventory; ignore unrelated builtin entries."""

    def listing(client, *args):
        return json.loads(_run([client, "plugin", *args, "--json"], project, env).stdout)

    cm = listing(claude, "marketplace", "list")
    xm = listing(codex, "marketplace", "list")["marketplaces"]
    cp = listing(claude, "list")
    xp = listing(codex, "list")["installed"]
    return (
        (
            {m["name"]: Path(m["path"]).resolve() for m in cm if "path" in m},
            {p["id"]: p["version"] for p in cp if p.get("enabled")},
        ),
        (
            {m["name"]: Path(m["root"]).resolve() for m in xm},
            {p["pluginId"]: p["version"] for p in xp if p.get("enabled")},
        ),
    )


def _check_installed_commands(root, cli):
    server_name = (
        "chemspace-explorer-mcp" if Path(cli).stem == "chemspace-explorer" else "cscopilot-mcp"
    )
    server = shutil.which(server_name, path=str(Path(cli).parent))
    assert server, f"The installed wheel must provide its own {server_name}"
    codex_market = json.loads((root / ".agents/plugins/marketplace.json").read_text())
    [codex_plugin] = codex_market["plugins"]
    claude_market = json.loads((root / ".claude-plugin/marketplace.json").read_text())
    [claude_plugin] = claude_market["plugins"]
    for path in (
        root / codex_plugin["source"]["path"] / ".codex-plugin/plugin.json",
        root / claude_plugin["source"] / ".mcp.json",
    ):
        spec = json.loads(path.read_text())["mcpServers"]["chemspace-copilot"]
        assert Path(spec["command"]) == Path(server).absolute()


def _save_with_configured_claude(claude, project, env, map_ref):
    turn = _SelectionTurn(map_ref)
    with ThreadingHTTPServer(("127.0.0.1", 0), _messages(turn)) as host:
        thread = threading.Thread(target=host.serve_forever, daemon=True)
        thread.start()
        try:
            _prompt(
                claude,
                project,
                {
                    **env,
                    "ANTHROPIC_API_KEY": "local-test-only",
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{host.server_port}",
                    "ENABLE_TOOL_SEARCH": "false",
                },
                turn,
                expected_tools=EXPLORER_TOOLS,
            )
        finally:
            host.shutdown()
            thread.join(timeout=5)
    assert not turn.error, turn.error
    return turn.results["save_selection"]


def test_setup_twice_then_use_both_installed_plugins_outside_the_checkout(tmp_path):
    cli, claude, codex, project, env = _test_environment(tmp_path)
    workspace = tmp_path / "private scientific workspace"
    other = tmp_path / "other marketplace"
    _register_other_marketplace(other, "existing-lab", claude, codex, project, env)
    setup = [cli, "setup", "codex", "claude", "--workspace", str(workspace)]
    _run(setup, project, env)
    first = _native_inventory(claude, codex, project, env)
    _run(setup, project, env)
    second = _native_inventory(claude, codex, project, env)
    assert second == first
    for markets, plugins in second:
        assert markets["existing-lab"] == other
        assert plugins["lab-note@existing-lab"] == "1.0.0"
        assert markets["chemspace-local"].is_relative_to(Path(env["XDG_DATA_HOME"]))
        assert PLUGIN in plugins
    _check_installed_commands(first[0][0]["chemspace-local"], cli)
    assert (
        json.loads((Path(env["CLAUDE_CONFIG_DIR"]) / "settings.json").read_text())["language"]
        == "English"
    )
    assert (
        tomllib.loads((Path(env["CODEX_HOME"]) / "config.toml").read_text())["model_provider"]
        == "local-test"
    )

    # Seed only the input and map with the wheel; both host connections below
    # must locate that same dataset with CHEMSPACE_WORKSPACE entirely unset.
    session = "installed-client-setup"
    commands = [cli, "explorer", "--workspace", str(workspace), "--session-id", session]
    imported = json.loads(_run([*commands, "import", "--reference"], project, env).stdout)
    mapped = json.loads(
        _run([*commands, "map", "--dataset", imported["dataset_ref"]], project, env).stdout
    )
    scoped = {**env, "SESSION_ID": session, "CS_COPILOT_RUN_ID": imported["run_id"]}
    saved = _save_with_configured_claude(claude, project, scoped, mapped["map_ref"])
    assert saved["map_ref"] == mapped["map_ref"]
    assert saved["session_id"] == session and saved["run_id"] == imported["run_id"]

    async def open_in_codex(profile_env, expected_tools):
        async with codex_tools(
            [codex], project, profile_env, plugin_id=PLUGIN, expected_tools=expected_tools
        ) as (
            invoke,
            read_resource,
        ):
            row = await invoke("explorer_get_selection", selection_ref=saved["selection_ref"])
            assert row["membership_sha256"] == saved["membership_sha256"]
            assert [r["observation_id"] for r in row["observations"]] == ["r01", "r02", "r03"]
            artifact = json.loads(await read_resource(saved["selection_ref"]))
            assert artifact["membership_sha256"] == row["membership_sha256"]

    asyncio.run(open_in_codex(scoped, EXPLORER_TOOLS))
    readonly = {**scoped, "CS_COPILOT_MCP_PROFILE": "explorer-readonly"}
    _prompt(
        claude,
        project,
        {**readonly, "ANTHROPIC_BASE_URL": "http://127.0.0.1:9"},
        None,
        expected_tools=READONLY_TOOLS,
    )
    asyncio.run(open_in_codex(readonly, READONLY_TOOLS))
    assert not (project / "data").exists()


def test_setup_preserves_a_foreign_marketplace_with_the_same_name(tmp_path):
    cli, claude, codex, project, env = _test_environment(tmp_path)
    other = tmp_path / "preexisting"
    _register_other_marketplace(other, "chemspace-local", claude, codex, project, env)
    before = _native_inventory(claude, codex, project, env)
    result = _run(
        [cli, "setup", "codex", "claude", "--workspace", str(tmp_path / "science")],
        project,
        env,
        check=False,
    )
    assert result.returncode != 0 and "chemspace-local" in (result.stdout + result.stderr)
    assert _native_inventory(claude, codex, project, env) == before
    for markets, plugins in before:
        assert markets["chemspace-local"] == other and PLUGIN not in plugins
