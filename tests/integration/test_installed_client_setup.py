"""Exercise first-time and repeat setup from an installed ChemSpace wheel."""

import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import tomllib
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from .claude_plugin_probe import ComparisonTurn, _messages, _prompt, _SelectionTurn
from .mapped_lab_probe import ASSAY_HEADER, ASSAY_ROWS, MEASUREMENTS, MappedLabTurn, measurements
from .test_claude_codex_handoff import verify_n7_export, verify_pair_sdf
from .test_codex_medchaimist import EXPLORER_TOOLS, codex_tools
from .test_medchaimist_handoff import EXAMPLE, config, run_host_command

PLUGIN = "chemspace-copilot@chemspace-local"
LOCAL_TOOLS = EXPLORER_TOOLS | {
    "explorer_compare_handoffs",
    "explorer_share_selection",
    "explorer_open_handoff",
    "explorer_export_handoff",
}
READONLY_TOOLS = {
    "explorer_compare_handoffs",
    "explorer_inspect_view",
    "explorer_get_selection",
    "explorer_compare_selections",
    "explorer_open_handoff",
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
    return server


def _ask_configured_claude(claude, project, env, turn, expected_tools):
    with ThreadingHTTPServer(("127.0.0.1", 0), _messages(turn)) as host:
        thread = threading.Thread(target=host.serve_forever, daemon=True)
        thread.start()
        try:
            reply = _prompt(
                claude,
                project,
                {
                    **env,
                    "ANTHROPIC_API_KEY": "local-test-only",
                    "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{host.server_port}",
                    "ENABLE_TOOL_SEARCH": "false",
                },
                turn,
                expected_tools=expected_tools,
            )
        finally:
            host.shutdown()
            thread.join(timeout=5)
    assert not turn.error, turn.error
    assert list(turn.results) == turn.operations
    return reply.strip()


def _share_with_configured_claude(claude, project, env, turn):
    reply = _ask_configured_claude(claude, project, env, turn, LOCAL_TOOLS)
    assert turn.results["share_selection"]["include_exports"] is turn.include_exports
    # Pass on the reference visible in the native Claude reply.
    assert reply == turn.results["share_selection"]["handoff_ref"]
    return turn.results["save_selection"], reply


@contextmanager
def _only_comparison_audit_changes(workspace, selection):
    run = workspace / "sessions" / selection["session_id"] / "workflows" / selection["run_id"]
    manifest = run / "manifest.json"

    def snapshot():
        fingerprints = {}
        for path in workspace.rglob("*"):
            if path == manifest:
                state = json.loads(path.read_bytes())
                for counter in ("event_count", "last_event_id", "updated_at"):
                    state.pop(counter)
                fingerprints[path] = state
            elif path.is_file():
                fingerprints[path] = hashlib.sha256(path.read_bytes()).digest()
            else:
                fingerprints[path] = None
        return fingerprints

    before = snapshot()
    yield
    after = snapshot()
    for path, fingerprint in before.items():
        assert after[path] == fingerprint, path
    appended = after.keys() - before.keys()
    assert appended
    for path in appended:
        assert path.parent == run / "events" and path.suffix == ".jsonl"
        event = json.loads(path.read_bytes())
        assert event["event_type"] in {"tool_progress", "tool_call_recorded"}
        assert event["payload"]["tool_name"] == "explorer_compare_selections"
        assert "working_set_update" not in event["payload"]


def _check_memberships(result, left, right):
    for key in ("run_id", "session_id", "map_ref", "dataset_ref"):
        assert result[key] == left[key] == right[key]
    for side, selection in (("left", left), ("right", right)):
        assert result[f"{side}_ref"] == selection["selection_ref"]
        assert result[f"{side}_membership_sha256"] == selection["membership_sha256"]
    members = {
        "source_compounds": {"both": ["B"], "left_only": ["A"], "right_only": ["C"]},
        "structure_records": {
            "both": [["B", "B1"]],
            "left_only": [["A", "A1"]],
            "right_only": [["C", "C1"]],
        },
        "observations": {"both": ["r03"], "left_only": ["r01", "r02"], "right_only": ["r04"]},
    }
    for kind, partitions in members.items():
        assert result[kind] == {
            label: {"count": len(ids), "preview": ids} for label, ids in partitions.items()
        }


def _check_comparison(result, left, right):
    _check_memberships(result, left, right)
    chart = result["comparison_map"]
    assert chart["method"] == "illustrative-reference/v1"
    assert chart["count_unit"] == "distinct_source_compounds"
    assert chart["origin"] == "lower-left" and chart["grid_shape"] == [3, 3]
    assert chart["scale_max"] == 2
    assert chart["cell_preview"]["complete"] is True
    assert chart["cell_preview"]["returned_cells"] == chart["cell_preview"]["total_cells"] == 9
    cells = {
        c["node"]: (c["left_compounds"], c["right_compounds"], c["both_compounds"])
        for c in chart["cells"]
    }
    expected = {f"N{index}": (0, 0, 0) for index in range(9)}
    expected.update(N7=(2, 1, 1), N3=(0, 1, 0))
    assert cells == expected


async def _continue_n7_in_codex(invoke, read_resource, handoff, exported, sdf, assays):
    arguments = {"handoff_ref": handoff, "continue_analysis": True}
    child = await invoke("explorer_export_handoff", expect_structured=True, **arguments)
    assert all(child[key] == value for key, value in exported.items())
    prefix = f"cscopilot://runs/{child['run_id']}/"
    assert child["dataset_ref"].startswith(prefix) and child["continuation_ref"].startswith(prefix)
    lineage = json.loads(await read_resource(child["continuation_ref"]))
    assert lineage["source"] == exported["source"] and lineage["counts"] == exported["counts"]
    dataset = json.loads(await read_resource(child["dataset_ref"]))
    assert dataset["snapshot_sha256"] == child["snapshot_sha256"]
    assert dataset["continuation_ref"] == child["continuation_ref"]
    manifest_uri = prefix + "manifest.json"
    manifest = json.loads(await read_resource(manifest_uri))
    assert manifest["working_set"]["current"] == {"dataset": child["dataset_ref"]}
    mapped = await invoke("explorer_open_map", dataset_ref=child["dataset_ref"])
    page = await invoke("explorer_inspect_view", map_ref=mapped["map_ref"])
    assert [(row["compound_id"], row["batch_id"]) for row in page["compounds"]] == [
        ("A", "A1"),
        ("B", "B1"),
    ]
    subset = await invoke(
        "explorer_save_selection", map_ref=mapped["map_ref"], compounds=["A"], name="Follow-up"
    )
    assert [row["observation_id"] for row in subset["observations"]] == ["r01", "r02"]
    narrow = await invoke("explorer_export_selection", selection_ref=subset["selection_ref"])
    assert await read_resource(narrow["csv_ref"]) == b"".join(assays.splitlines(keepends=True)[:3])
    assert await read_resource(narrow["sdf_ref"]) == sdf.split(b"$$$$\n", 1)[0] + b"$$$$\n"
    assert (await invoke("explorer_export_handoff", **arguments)) == child
    reopened = json.loads(await read_resource(manifest_uri))
    assert reopened["working_set"]["current"]["selection"] == subset["selection_ref"]


async def _open_and_export_in_codex(
    codex, project, env, handoff, source_run_id, *, continue_n7=False
):
    async with codex_tools(
        [codex],
        project,
        env,
        plugin_id=PLUGIN,
        expected_tools=LOCAL_TOOLS,
        other_than_run=source_run_id,
    ) as (invoke, read_resource):
        page = await invoke("explorer_open_handoff", handoff_ref=handoff)
        assert page["include_exports"] is True
        exported = await invoke("explorer_export_handoff", handoff_ref=handoff)
        assert exported["run_id"] != source_run_id
        assert exported["counts"] == page["counts"]
        assert exported["membership_sha256"] == page["membership_sha256"]
        for key in ("selection_sha256", "selection_ref", "run_id", "session_id"):
            assert exported["source"][key] == page[key]
        for key in ("manifest_ref", "csv_ref", "sdf_ref"):
            assert exported[key].startswith(f"cscopilot://runs/{exported['run_id']}/artifacts/")
        # Read through the native client's actual tool session. Codex may use a
        # separate MCP process when it initially discovers available resources.
        run = json.loads(
            await read_resource(f"cscopilot://runs/{exported['run_id']}/manifest.json")
        )
        assert run["run_id"] == exported["run_id"] and run["session_id"] == exported["session_id"]
        manifest = json.loads(await read_resource(exported["manifest_ref"]))
        for key in ("csv_ref", "sdf_ref", "counts", "membership_sha256", "output_sha256"):
            assert manifest[key] == exported[key]
        sdf = await read_resource(exported["sdf_ref"])
        assays = await read_resource(exported["csv_ref"])
        if continue_n7:
            await _continue_n7_in_codex(invoke, read_resource, handoff, exported, sdf, assays)
        return page, sdf, assays, manifest["output_sha256"]


async def _compare_shared_in_codex(codex, project, env, left_turn, right_turn):
    project.mkdir()
    left = left_turn.results["save_selection"]
    right = right_turn.results["save_selection"]
    grants = {
        "left": left_turn.results["share_selection"],
        "right": right_turn.results["share_selection"],
    }
    readonly = {**env, "CS_COPILOT_MCP_PROFILE": "explorer-readonly"}
    assert {"SESSION_ID", "CS_COPILOT_RUN_ID", "CHEMSPACE_WORKSPACE"}.isdisjoint(readonly)
    async with codex_tools(
        [codex],
        project,
        readonly,
        plugin_id=PLUGIN,
        expected_tools=READONLY_TOOLS,
        other_than_run=left["run_id"],
    ) as (invoke, _):
        result, content = await invoke(
            "explorer_compare_handoffs",
            expect_structured=True,
            return_content=True,
            left_handoff_ref=grants["left"]["handoff_ref"],
            right_handoff_ref=grants["right"]["handoff_ref"],
        )
    _check_memberships(result, left, right)
    assert len(content) == 1 and json.loads(content[0]["text"])["data"] == result
    for side, grant in grants.items():
        assert grant["handoff_ref"].rsplit("/", 1)[-1] not in content[0]["text"]
        assert result[f"{side}_selection_sha256"] == grant["selection_sha256"]
    assert "comparison_map" not in result
    occupied = result["selection_nodes"]
    assert occupied["count_unit"] == "distinct_source_compounds" and occupied["complete"]
    assert occupied["returned_nodes"] == occupied["total_nodes"] == occupied["scale_max"] == 2
    assert {row["node"]: row for row in occupied["nodes"]} == {
        "N3": {
            "node": "N3",
            "left_compounds": 0,
            "right_compounds": 1,
            "both_compounds": 0,
            "union_compounds": 1,
        },
        "N7": {
            "node": "N7",
            "left_compounds": 2,
            "right_compounds": 1,
            "both_compounds": 1,
            "union_compounds": 2,
        },
    }


def test_setup_twice_then_use_both_installed_plugins_outside_the_checkout(tmp_path, monkeypatch):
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
    server = _check_installed_commands(first[0][0]["chemspace-local"], cli)
    assert (
        json.loads((Path(env["CLAUDE_CONFIG_DIR"]) / "settings.json").read_text())["language"]
        == "English"
    )
    assert (
        tomllib.loads((Path(env["CODEX_HOME"]) / "config.toml").read_text())["model_provider"]
        == "local-test"
    )

    assert {"CHEMSPACE_WORKSPACE", "SESSION_ID", "CS_COPILOT_RUN_ID"}.isdisjoint(env)
    example = _SelectionTurn(None, share=True, include_exports=True, example="explorer-v1")
    saved, handoff = _share_with_configured_claude(claude, project, env, example)
    assert re.fullmatch(r"cscopilot://handoffs/[0-9a-f]{64}", handoff)
    assert (workspace / "sessions" / saved["session_id"]).is_dir()
    scoped = {**env, "SESSION_ID": saved["session_id"], "CS_COPILOT_RUN_ID": saved["run_id"]}

    async def open_in_codex(profile_env, expected_tools, right=None):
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
            if right is None:
                # This rectangle covers the stereo pair at N7, and excludes the control at N3.
                rectangle, content = await invoke(
                    "explorer_inspect_view",
                    expect_structured=True,
                    return_content=True,
                    map_ref=saved["map_ref"],
                    region=["N7", "N5"],
                    include_depictions=True,
                )
                assert rectangle["region"] == ["N4", "N8"]
                assert rectangle["compounds"] == row["compounds"]
                assert rectangle["observations"] == row["observations"]
                assert [block["type"] for block in content] == ["text", "image", "image"]
                assert json.loads(content[0]["text"])["data"] == rectangle
                depicted = rectangle["depictions"]["records"]
                assert [(r["compound_id"], r["batch_id"]) for r in depicted] == [
                    ("A", "A1"),
                    ("B", "B1"),
                ]
                for record, image in zip(depicted, content[1:], strict=True):
                    assert "data" not in record and image["mimeType"] == "image/png"
                    png = base64.b64decode(image["data"], validate=True)
                    assert (
                        png.startswith(b"\x89PNG\r\n\x1a\n")
                        and hashlib.sha256(png).hexdigest() == record["sha256"]
                    )
                assert depicted[0]["sha256"] != depicted[1]["sha256"]
                return await invoke(
                    "explorer_save_selection",
                    map_ref=saved["map_ref"],
                    compounds=["B", "C"],
                    name="Counter-screen",
                )
            with _only_comparison_audit_changes(workspace, saved):
                return await invoke(
                    "explorer_compare_selections",
                    expect_structured=True,
                    left_ref=saved["selection_ref"],
                    right_ref=right["selection_ref"],
                )

    right = asyncio.run(open_in_codex(scoped, LOCAL_TOOLS))
    readonly = {**scoped, "CS_COPILOT_MCP_PROFILE": "explorer-readonly"}
    difference = asyncio.run(open_in_codex(readonly, READONLY_TOOLS, right))
    _check_comparison(difference, saved, right)
    compare = ComparisonTurn(saved["selection_ref"], right["selection_ref"])
    with _only_comparison_audit_changes(workspace, saved):
        assert (
            _ask_configured_claude(claude, project, readonly, compare, READONLY_TOOLS)
            == "Both selections contain B."
        )
    assert compare.results["compare_selections"] == difference
    second = _SelectionTurn(saved["map_ref"], compounds=["B", "C"], share=True)
    second_saved, _ = _share_with_configured_claude(claude, project, scoped, second)
    assert second_saved["selection_ref"] == right["selection_ref"]
    asyncio.run(
        _compare_shared_in_codex(
            codex,
            tmp_path / "new read-only comparison project",
            env,
            example,
            second,
        )
    )
    # This project has never been opened in either client. The plugin receives
    # just the handoff that Claude shared; discovery independently identifies its run.
    receiver = tmp_path / "fresh Codex project"
    receiver.mkdir()

    # The source owner closes the run before the independent recipient writes anything.
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    with monkeypatch.context() as source_env:
        source_env.setenv("CHEMSPACE_WORKSPACE", str(workspace))
        source_env.setenv("USE_S3", "false")
        with S3.scoped_session_prefix("sessions/" + saved["session_id"]):
            source = RunContext.resume(saved["run_id"], session_id=saved["session_id"])
            assert source.complete().status.value == "completed"
    source_dir = workspace / "sessions" / saved["session_id"] / "workflows" / saved["run_id"]

    def source_files():
        return {
            path.relative_to(source_dir): hashlib.sha256(path.read_bytes()).digest()
            for path in source_dir.rglob("*")
            if path.is_file()
        }

    before = source_files()
    assert before and Path("manifest.json") in before
    reopened, sdf, assays, hashes = asyncio.run(
        _open_and_export_in_codex(codex, receiver, env, handoff, saved["run_id"], continue_n7=True)
    )
    assert source_files() == before
    verify_n7_export(sdf, assays, hashes, reopened["observations"])
    assert reopened["handoff_ref"] == handoff
    assert reopened["selection_ref"] == saved["selection_ref"]
    assert reopened["membership_sha256"] == saved["membership_sha256"]
    assert reopened["selection_nodes"] == {
        "nodes": [{"node": "N7", "compound_count": 2}],
        "complete": True,
    }
    assert reopened["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    assert [(r["compound_id"], r["batch_id"]) for r in reopened["compounds"]] == [
        ("A", "A1"),
        ("B", "B1"),
    ]
    assert reopened["observations"] == saved["observations"]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"])
        for r in reopened["observations"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
    assert not (receiver / "data").exists()
    assert not (project / "data").exists()

    _check_medchaimist_if_installed(tmp_path, workspace, server, env, handoff, reopened)


def _check_medchaimist_if_installed(tmp_path, workspace, server, env, handoff, expected):
    if med_python := os.getenv("MEDCHAIMIST_PYTHON"):
        med_project = tmp_path / "fresh MedChAImist project"
        med_project.mkdir()
        connection = config(workspace, None, None, server, "--local-handoffs")
        opened = run_host_command(
            med_project,
            med_python,
            {**env, "MCP_SERVERS_JSON": json.dumps(connection)},
            [str(EXAMPLE), "read", handoff, "--limit", "100"],
        )
        for key in (
            "selection_sha256",
            "membership_sha256",
            "compounds",
            "observations",
            "selection_nodes",
        ):
            assert opened[key] == expected[key]


def test_installed_clients_confirm_lab_headers_and_export_original_records(tmp_path):
    cli, claude, codex, project, env = _test_environment(tmp_path)
    workspace = tmp_path / "lab workspace"
    _run([cli, "setup", "codex", "claude", "--workspace", str(workspace)], project, env)
    assert {"CHEMSPACE_WORKSPACE", "SESSION_ID", "CS_COPILOT_RUN_ID"}.isdisjoint(env)
    lab = MappedLabTurn()
    saved, handoff = _share_with_configured_claude(claude, project, env, lab)
    assert (
        lab.results["import_dataset"]["run_id"]
        == lab.results["open_map"]["run_id"]
        == saved["run_id"]
    )
    receiver = tmp_path / "recipient project"
    receiver.mkdir()
    page, sdf, csv_bytes, hashes = asyncio.run(
        _open_and_export_in_codex(codex, receiver, env, handoff, saved["run_id"])
    )
    assert page["selection_ref"] == saved["selection_ref"]
    assert page["membership_sha256"] == saved["membership_sha256"]
    assert page["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    assert [(r["compound_id"], r["batch_id"], r["Registry note"]) for r in page["compounds"]] == [
        ("A", "A1", "first stereoisomer"),
        ("B", "B1", "second stereoisomer"),
    ]
    assert measurements(page["observations"]) == [MEASUREMENTS[i] for i in (0, 2, 3)]
    assert [r["Operator note"] for r in page["observations"]] == [
        "plate 1, repeat",
        "below threshold",
        "upper range",
    ]
    original_csv = ASSAY_HEADER + "".join(ASSAY_ROWS[i] for i in (0, 2, 3))
    assert csv_bytes == original_csv.encode("utf-8")
    original_sdf = lab.inputs["structures_sdf"]["text"]
    selected_blocks = original_sdf.split("$$$$\n")[:2]
    assert sdf == "".join(block + "$$$$\n" for block in selected_blocks).encode("utf-8")
    assert hashes == {
        "csv": hashlib.sha256(csv_bytes).hexdigest(),
        "sdf": hashlib.sha256(sdf).hexdigest(),
    }
    verify_pair_sdf(sdf)
    if os.getenv("MEDCHAIMIST_PYTHON"):
        inventory = _native_inventory(claude, codex, project, env)
        server = _check_installed_commands(inventory[0][0]["chemspace-local"], cli)
        _check_medchaimist_if_installed(tmp_path, workspace, server, env, handoff, page)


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
