"""Exercise the example connection shape and optionally the native MedChAImist loader."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/medchaimist/selection.py"


def config(workspace, session, run_id, server, *options):
    scope = ["--session-id", session, "--run-id", run_id] if session and run_id else []
    output = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "config",
            "--workspace",
            str(workspace),
            *scope,
            "--command",
            str(server),
            *options,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return json.loads(output.stdout)


def test_connection_pins_the_local_readonly_profile(tmp_path):
    definition = config(tmp_path, "lab", "example-run", sys.executable)
    assert list(definition) == ["chemspace-explorer"]
    spec = definition["chemspace-explorer"]
    assert spec["transport"] == "stdio"
    assert Path(spec["command"]).is_absolute()
    assert spec["args"] == [
        "--profile",
        "explorer-readonly",
        "--session-id",
        "lab",
        "--run-id",
        "example-run",
    ]
    assert spec["env"] == {"CHEMSPACE_WORKSPACE": str(tmp_path.resolve()), "USE_S3": "false"}
    assert spec["agents"] == ["chemist"]


def test_local_handoff_config_only_needs_a_workspace(tmp_path):
    spec = config(tmp_path, None, None, sys.executable, "--local-handoffs")["chemspace-explorer"]
    assert spec["args"] == ["--profile", "explorer-readonly", "--local-handoffs"]


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the MedChAImist[mcp] interpreter",
)
def test_medchaimist_previews_then_imports_reviewed_lab_columns(tmp_path, monkeypatch):
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.explorer.service import export_selection, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "reviewed workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    interpreter, host_env = native_host(
        tmp_path,
        workspace,
        {"session_id": "lab", "run_id": run.layout.run_id},
        os.environ,
        profile="explorer",
    )
    sample = EXAMPLE.parents[1] / "lab-import"
    registry = tmp_path / "registry.csv"
    registry.write_bytes(
        b"\xef\xbb\xbf" + (sample / "registry.csv").read_bytes().replace(b"\n", b"\r\n")
    )
    assays = tmp_path / "assays.csv"
    original = (sample / "assays.csv").read_bytes()
    assays.write_bytes(original)
    args = ["--registry", str(registry), "--assays", str(assays)]
    ambiguous = tmp_path / "ambiguous.json"
    ambiguous.write_text('{"assays":{"value":"First","value":"Second"}}', encoding="utf-8")
    invalid = subprocess.run(
        [interpreter, str(EXAMPLE), "preview", *args, "--column-mapping", str(ambiguous)],
        cwd=tmp_path,
        env=host_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert invalid.returncode != 0 and "Duplicate field 'value'" in invalid.stderr

    def invoke(action, *options):
        return run_host_command(
            tmp_path, interpreter, host_env, [str(EXAMPLE), action, *args, *options]
        )

    unresolved = invoke("preview")
    assert unresolved["ready"] is False and unresolved["issues"]
    assert "Sample ID" in unresolved["headers"]["registry"]
    args.extend(["--column-mapping", str(sample / "columns.json")])
    reviewed = invoke("preview")
    assert reviewed["ready"] is True and reviewed["issues"] == []
    assert [(r["value"], r["relation"], r["unit"]) for r in reviewed["sample"]["observations"]] == [
        ("10", "=", "nM"),
        ("10", "<", "nM"),
        ("0.020", "=", "µM"),
    ]
    digest = ["--expected-preview-sha256", reviewed["preview_sha256"]]
    assays.write_bytes(original.replace(b",<,10,", b",=,10,"))
    changed = subprocess.run(
        [interpreter, str(EXAMPLE), "import", *args, *digest],
        cwd=tmp_path,
        env=host_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert changed.returncode != 0 and "preview" in changed.stderr.lower()
    assert not run.refresh().artifacts
    assays.write_bytes(original)
    accepted = invoke("import", *digest)
    assert accepted["preview_sha256"] == reviewed["preview_sha256"]
    store = ExplorerStore(run)
    dataset = json.loads(store.read(accepted["dataset_ref"]))
    assert (
        dataset["source_sha256"]["registry.csv"]
        == hashlib.sha256(registry.read_bytes()).hexdigest()
    )
    assert store.read(dataset["source_refs"]["assays.csv"]) == original
    mapped = open_map(run, accepted["dataset_ref"])
    selection = save_selection(run, mapped["map_ref"], compounds=["LAB-001", "LAB-002"])
    exported = export_selection(run, selection["selection_ref"])
    assert store.read(exported["csv_ref"]) == original


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the MedChAImist[mcp] interpreter",
)
def test_native_medchaimist_saves_and_reopens_selection(tmp_path, monkeypatch):
    from cs_copilot.explorer.service import import_dataset, open_map
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "chemspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    dataset = import_dataset(
        run,
        *(
            fixture.joinpath(name).read_bytes()
            for name in ("registry.csv", "assays.csv", "structures.sdf")
        ),
    )
    mapped = open_map(run, dataset["dataset_ref"])
    interpreter, host_env = native_host(tmp_path, workspace, mapped, os.environ, profile="explorer")
    authored = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        [str(EXAMPLE), "save", mapped["map_ref"], "--node", "N7", "--name", "Saved in MedChAImist"],
    )
    assert run.refresh().working_set["aliases"]["Saved in MedChAImist"] == [
        authored["selection_ref"]
    ]
    verify_native_readback(tmp_path, workspace, authored, environment=os.environ)

    # The unmodified host opens a link without being attached to its source run.
    # Use the same MCP tool loader as the MedChAImist chat to create the link.
    server = json.loads(host_env["MCP_SERVERS_JSON"])["chemspace-explorer"]["command"]
    source = config(
        workspace,
        authored["session_id"],
        authored["run_id"],
        server,
        "--profile",
        "explorer",
        "--local-handoffs",
    )
    shared = run_host_command(
        tmp_path,
        interpreter,
        {**host_env, "MCP_SERVERS_JSON": json.dumps(source)},
        [str(EXAMPLE), "share", authored["selection_ref"]],
    )
    reader = config(workspace, None, None, server, "--local-handoffs")
    unbound = {**host_env, "MCP_SERVERS_JSON": json.dumps(reader)}
    for name in ("CS_COPILOT_RUN_ID", "SESSION_ID", "CHEMSPACE_WORKSPACE"):
        unbound.pop(name, None)
    handoff = shared["handoff_ref"]
    opened = run_host_command(
        tmp_path, interpreter, unbound, [str(EXAMPLE), "read", handoff, "--cursor", "1"]
    )
    assert opened["selection_ref"] == authored["selection_ref"]
    assert opened["membership_sha256"] == authored["membership_sha256"]
    assert [(r["observation_id"], r["relation"]) for r in opened["observations"]] == [("r02", "<")]
    assert "map_summary" not in opened
    shown = run_host_command(tmp_path, interpreter, unbound, [str(EXAMPLE), "show", handoff])
    assert shown["selection_ref"] == authored["selection_ref"]
    assert shown["source_run_id"] == authored["run_id"]
    events = run_host_command(
        tmp_path,
        interpreter,
        unbound,
        [
            "-c",
            "from medchaimist.session import store; import json,sys; "
            "print(json.dumps(store.load(sys.argv[1]).turns[0].events))",
            shown["thread_id"],
        ],
    )
    assert handoff not in json.dumps(events)
    nodes = [
        event["data"]["data"]["rows"]
        for event in events
        if event["type"] == "artifact"
        and event["data"]["kind"] == "table"
        and event["data"]["data"]["caption"] == "Selected compounds per map node"
    ]
    assert nodes == [[{"node": "N7", "compound_count": 2}]]


def native_host(tmp_path, workspace, saved, environment, *, profile="explorer-readonly"):
    interpreter = shutil.which(os.environ["MEDCHAIMIST_PYTHON"])
    assert interpreter, "MEDCHAIMIST_PYTHON must point to the MedChAImist interpreter"
    requested = os.environ.get("CHEMSPACE_TEST_MCP_SERVER")
    if requested:
        server = shutil.which(requested)
    else:
        server = shutil.which("cscopilot-mcp", path=str(Path(sys.executable).parent))
    assert server, "Install the ChemSpace MCP server or set CHEMSPACE_TEST_MCP_SERVER to its path"
    host_config = config(
        workspace, saved["session_id"], saved["run_id"], server, "--profile", profile
    )
    host_env = {
        **environment,
        "MCP_SERVERS_JSON": json.dumps(host_config),
        "XDG_DATA_HOME": str(tmp_path / "host-data"),
    }
    return os.path.abspath(interpreter), host_env


def run_host_command(tmp_path, interpreter, host_env, arguments, command_prefix=()):
    output = subprocess.run(
        [*command_prefix, interpreter, *arguments],
        env=host_env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert output.returncode == 0, output.stderr
    return json.loads(output.stdout)


def verify_native_readback(tmp_path, workspace, saved, *, environment, command_prefix=()):
    """Read through the real host loader and verify the original N7 source records."""
    interpreter, host_env = native_host(tmp_path, workspace, saved, environment)
    readback = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        [str(EXAMPLE), "read", saved["selection_ref"], "--limit", "3"],
        command_prefix,
    )
    assert readback["session_id"] == saved["session_id"]
    assert readback["run_id"] == saved["run_id"]
    assert readback["selection_ref"] == saved["selection_ref"]
    assert readback["membership_sha256"] == saved["membership_sha256"]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in readback["compounds"]] == [
        ("A", "A1", "C[C@H](O)C(=O)O"),
        ("B", "B1", "C[C@@H](O)C(=O)O"),
    ]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"])
        for r in readback["observations"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]

    shown = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        [str(EXAMPLE), "show", saved["selection_ref"]],
        command_prefix,
    )
    assert shown["selection_ref"] == saved["selection_ref"]
    assert shown["membership_sha256"] == saved["membership_sha256"]
    # Reload using the workbench's reader in a new process. Only persisted artifact
    # events appear in its Artifacts panel.
    load_session = """
import json, sys
from medchaimist.session import store
session = store.load(sys.argv[1])
assert len(session.turns) == 1
print(json.dumps([event["data"] for event in session.turns[0].events if event["type"] == "artifact"]))
"""
    artifacts = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        ["-c", load_session, shown["thread_id"]],
        command_prefix,
    )
    (plot,) = [a["data"] for a in artifacts if a["kind"] == "plot"]
    assert plot["chart"] == "scatter"
    nodes = {point["node"]: point for point in plot["points"]}
    assert set(nodes) == {f"N{i}" for i in range(9)}
    assert (nodes["N7"]["x"], nodes["N7"]["y"]) == (1, 2)
    counts = {n: (p["selected_compounds"], p["total_compounds"]) for n, p in nodes.items()}
    assert counts["N7"] == (2, 2) and counts["N3"] == (0, 1)
    assert all(counts[n] == (0, 0) for n in counts.keys() - {"N7", "N3"})
    tables = [a["data"]["rows"] for a in artifacts if a["kind"] == "table"]
    (assays,) = [rows for rows in tables if rows and "observation_id" in rows[0]]
    assert [(r["observation_id"], r["relation"], r["value"], r["unit"]) for r in assays] == [
        ("r01", "=", "10", "nM"),
        ("r02", "<", "10", "nM"),
        ("r03", "=", "20", "nM"),
    ]
    (compounds,) = [rows for rows in tables if rows and "smiles" in rows[0]]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in compounds] == [
        ("A", "A1", "C[C@H](O)C(=O)O"),
        ("B", "B1", "C[C@@H](O)C(=O)O"),
    ]
    assert any(saved["membership_sha256"] in row.values() for table in tables for row in table)


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to a MedChAImist interpreter with RDKit",
)
def test_medchaimist_exports_a_local_handoff_and_opens_its_files(tmp_path, monkeypatch):
    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.service import (
        export_selection,
        import_dataset,
        open_map,
        save_selection,
    )
    from cs_copilot.workflows import RunContext

    monkeypatch.setenv("USE_S3", "false")
    workspace = tmp_path / "private workspace"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    dataset = import_dataset(run, *reference_inputs())
    mapped = open_map(run, dataset["dataset_ref"])
    saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
    exported = export_selection(run, saved["selection_ref"])
    interpreter, host_env = native_host(tmp_path, workspace, saved, os.environ)
    server = json.loads(host_env["MCP_SERVERS_JSON"])["chemspace-explorer"]["command"]
    source = config(
        workspace,
        saved["session_id"],
        saved["run_id"],
        server,
        "--profile",
        "explorer",
        "--local-handoffs",
    )
    grant = run_host_command(
        tmp_path,
        interpreter,
        {**host_env, "MCP_SERVERS_JSON": json.dumps(source)},
        [str(EXAMPLE), "share", saved["selection_ref"], "--include-exports"],
    )
    assert grant["include_exports"] is True
    receiver = config(workspace, None, None, server, "--profile", "explorer", "--local-handoffs")
    receiver_env = {**host_env, "MCP_SERVERS_JSON": json.dumps(receiver)}
    for key in ("SESSION_ID", "CS_COPILOT_RUN_ID", "CHEMSPACE_WORKSPACE"):
        receiver_env.pop(key, None)
    folder = tmp_path / "selected files"
    result = run_host_command(
        tmp_path,
        interpreter,
        receiver_env,
        [str(EXAMPLE), "export-handoff", grant["handoff_ref"], "--output-dir", str(folder)],
    )
    assert result["run_id"] != saved["run_id"]
    assert result["source"]["selection_ref"] == saved["selection_ref"]
    assert result["output_sha256"] == exported["output_sha256"]
    assert set(result["downloaded"].values()) == {
        str(folder / name) for name in ("structures.sdf", "observations.csv", "manifest.json")
    }
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["membership_sha256"] == saved["membership_sha256"]
    assert manifest["csv_ref"] == result["csv_ref"] and manifest["sdf_ref"] == result["sdf_ref"]
    assert grant["handoff_ref"] not in json.dumps(manifest)
    program = """
import json
from pathlib import Path
from medchaimist.session.context import session_scope
from medchaimist.session.workspace import save_upload
from medchaimist.tools.datasets import read_dataset_snapshot
result = {}
with session_scope('chemspace-exchange'):
    for name in ('structures.sdf', 'observations.csv'):
        entry = save_upload('chemspace-exchange', name, Path(name).read_bytes())
        _, rows, digest = read_dataset_snapshot(entry.path)
        result[name] = {'rows': rows, 'sha256': digest}
print(json.dumps(result))
"""
    output = subprocess.run(
        [interpreter, "-c", program],
        env=receiver_env,
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(output.stdout)
    structures = data["structures.sdf"]
    observations = data["observations.csv"]
    assert structures["sha256"] == exported["output_sha256"]["sdf"]
    assert observations["sha256"] == exported["output_sha256"]["csv"]
    assert [(r["compound_id"], r["series_tag"], r["smiles"]) for r in structures["rows"]] == [
        ("A", "pair-A", "C[C@H](O)C(=O)O"),
        ("B", "pair-B", "C[C@@H](O)C(=O)O"),
    ]
    assert [
        (r["observation_id"], r["relation"], r["value"], r["unit"]) for r in observations["rows"]
    ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
