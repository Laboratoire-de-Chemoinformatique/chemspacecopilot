"""Exercise the example connection shape and optionally the native MedChAImist loader."""

import base64
import csv
import hashlib
import io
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
    reason="Set MEDCHAIMIST_PYTHON to the installed host interpreter",
)
def test_medchaimist_saves_reopens_and_exports_a_rectangle(tmp_path, monkeypatch):
    from rdkit import Chem

    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.explorer.service import import_dataset, open_map
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "region workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    dataset = import_dataset(run, *reference_inputs())
    mapped = open_map(run, dataset["dataset_ref"])
    map_ref = mapped["map_ref"]
    interpreter, writer = native_host(tmp_path, workspace, mapped, os.environ, profile="explorer")

    # Both corners are empty. Their inclusive rectangle covers N7 but leaves C/C1 at N3 outside.
    save = [str(EXAMPLE), "save", map_ref, "--name", "Selected map area"]
    saved = run_host_command(tmp_path, interpreter, writer, [*save, "--region", "N8", "N4"])
    explicit_nodes = ["N4", "N5", "N7", "N8"]
    explicit = run_host_tool(
        tmp_path,
        interpreter,
        writer,
        "explorer_save_selection",
        {"map_ref": map_ref, "nodes": explicit_nodes},
    )
    _, reader = native_host(tmp_path, workspace, mapped, os.environ)
    reopened = run_host_command(
        tmp_path,
        interpreter,
        reader,
        [str(EXAMPLE), "read", saved["selection_ref"], "--limit", "4"],
    )
    expected_pairs = [("A", "A1"), ("B", "B1")]
    expected_assays = [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
    membership = {
        "source_snapshot": dataset["snapshot_sha256"],
        "structure_records": expected_pairs,
        "observations": [item[0] for item in expected_assays],
    }
    digest = hashlib.sha256(
        json.dumps(membership, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    assert reopened["selection_ref"] == saved["selection_ref"]
    assert saved["region"] == reopened["region"] == ["N4", "N8"]
    assert (
        explicit["membership_sha256"]
        == saved["membership_sha256"]
        == reopened["membership_sha256"]
        == digest
    )
    assert [(r["compound_id"], r["batch_id"]) for r in reopened["compounds"]] == expected_pairs
    assay_fields = ("observation_id", "relation", "value", "unit")
    assert [tuple(r[k] for k in assay_fields) for r in reopened["observations"]] == expected_assays

    # Crossing diagonals between two other empty corners covers both occupied cells.
    wider = run_host_tool(
        tmp_path,
        interpreter,
        reader,
        "explorer_inspect_view",
        {"map_ref": map_ref, "region": ["N6", "N4"]},
    )
    assert wider["region"] == ["N3", "N7"]
    assert [(r["compound_id"], r["batch_id"]) for r in wider["compounds"]] == [
        *expected_pairs,
        ("C", "C1"),
    ]
    assert [tuple(r[k] for k in assay_fields) for r in wider["observations"]] == [
        *expected_assays,
        ("r04", "=", "0.05", "µM"),
    ]

    export = run_host_tool(
        tmp_path,
        interpreter,
        writer,
        "explorer_export_selection",
        {"selection_ref": saved["selection_ref"]},
    )
    assert export["membership_sha256"] == digest and export["map_ref"] == map_ref
    store = ExplorerStore(run)
    csv_bytes, sdf_bytes = (store.read(export[k]) for k in ("csv_ref", "sdf_ref"))
    assert export["output_sha256"] == {
        "csv": hashlib.sha256(csv_bytes).hexdigest(),
        "sdf": hashlib.sha256(sdf_bytes).hexdigest(),
    }
    assert [
        tuple(r[k] for k in assay_fields) for r in csv.DictReader(io.StringIO(csv_bytes.decode()))
    ] == expected_assays
    assert [
        (mol.GetProp("compound_id"), mol.GetProp("batch_id"))
        for mol in Chem.ForwardSDMolSupplier(io.BytesIO(sdf_bytes))
    ] == expected_pairs


def test_comparison_rejects_local_handoff_without_opening_it(tmp_path):
    link = "cscopilot://handoffs/" + "a" * 64
    refused = subprocess.run(
        [sys.executable, str(EXAMPLE), "compare", link, "selection"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert refused.returncode and "two saved selection references" in refused.stderr
    assert link not in refused.stderr


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the installed host interpreter",
)
def test_medchaimist_compares_only_the_two_granted_populations(tmp_path, monkeypatch):
    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.handoff import share_selection
    from cs_copilot.explorer.service import import_dataset, inspect_view, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "private chemspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="grant-source")
    registry, assays, _ = reference_inputs()
    registry += b"UNSHARED,same-cell,CCO\nDISTANT,other-cell,CCCCCCCCCCCC\n"
    assays += b"extra-r1,UNSHARED,same-cell,other,IC50,=,42,nM\n"
    dataset = import_dataset(run, registry, assays)
    mapped = open_map(run, dataset["dataset_ref"])
    map_ref = mapped["map_ref"]
    source = inspect_view(run, map_ref)
    assert {
        n["node"]: n["total_compounds"]
        for n in source["map_summary"]["cells"]
        if n["total_compounds"]
    } == {"N0": 4, "N6": 1}
    left = save_selection(run, map_ref, compounds=["A", "B"])
    right = save_selection(run, map_ref, compounds=["B", "C"])
    grants = [
        share_selection(run, saved["selection_ref"])["handoff_ref"] for saved in (left, right)
    ]
    marks = list(run.refresh().artifacts)
    interpreter, host_env = native_host(tmp_path, workspace, left, os.environ)
    server = json.loads(host_env["MCP_SERVERS_JSON"])["chemspace-explorer"]["command"]
    reader = config(workspace, None, None, server, "--local-handoffs")
    assert reader["chemspace-explorer"]["args"] == [
        "--profile",
        "explorer-readonly",
        "--local-handoffs",
    ]
    host_env["MCP_SERVERS_JSON"] = json.dumps(reader)
    for key in ("SESSION_ID", "CS_COPILOT_RUN_ID", "CHEMSPACE_WORKSPACE"):
        host_env.pop(key, None)
    command = [str(EXAMPLE), "compare-handoffs"]
    private_input = "\n".join(grants) + "\n"
    result = run_host_command(tmp_path, interpreter, host_env, command, input_text=private_input)
    assert (result["left_ref"], result["right_ref"]) == (
        left["selection_ref"],
        right["selection_ref"],
    )
    assert (result["left_membership_sha256"], result["right_membership_sha256"]) == (
        left["membership_sha256"],
        right["membership_sha256"],
    )
    assert [
        result[key]["both"]["preview"]
        for key in ("source_compounds", "structure_records", "observations")
    ] == [["B"], [["B", "B1"]], ["r03"]]
    assert result["selection_nodes"]["nodes"] == [
        {
            "node": "N0",
            "left_compounds": 2,
            "right_compounds": 2,
            "both_compounds": 1,
            "union_compounds": 3,
        }
    ]
    assert result["selection_nodes"]["total_nodes"] == 1
    shown = run_host_command(
        tmp_path, interpreter, host_env, [*command, "--show"], input_text=private_input
    )
    assert [(r["Left"], r["Right"], r["Shared"]) for r in shown["totals"]] == [
        (2, 2, 1),
        (2, 2, 1),
        (3, 2, 1),
    ]
    loaded = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        [
            "-c",
            "import json,sys,dataclasses; from medchaimist.session import store; "
            "print(json.dumps(dataclasses.asdict(store.load(sys.argv[1]))))",
            shown["thread_id"],
        ],
    )
    events = loaded["turns"][0]["events"]
    tables = {
        e["data"]["data"]["caption"].split(" · ")[0]: e["data"]["data"]["rows"]
        for e in events
        if e["type"] == "artifact" and e["data"]["kind"] == "table"
    }
    assert tables["Shared compounds"] == [{"Compound": "B"}]
    assert tables["Shared compound/batch records"] == [{"Compound": "B", "Batch": "B1"}]
    assert tables["Shared assay observations"] == [{"Observation": "r03"}]
    assert tables["Distinct compounds in nodes occupied by either shared selection"] == [
        {"Node": "N0", "Left": 2, "Right": 2, "Shared": 1, "Union": 3}
    ]
    rendered = json.dumps([result, shown, loaded])
    assert not any(
        value in rendered
        for value in (
            *grants,
            "cscopilot://handoffs/",
            "UNSHARED",
            "DISTANT",
            "extra-r1",
            '"N6"',
            "comparison_map",
            "total_compounds",
        )
    )
    assert list(run.refresh().artifacts) == marks

    missing = "cscopilot://handoffs/" + "0" * 64
    denied = subprocess.run(
        [interpreter, *command, "--show"],
        input=f"{grants[0]}\n{missing}\n",
        cwd=tmp_path,
        env=host_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert denied.returncode and not denied.stdout
    assert not any(ref in denied.stderr for ref in (*grants, missing))


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the installed host interpreter",
)
def test_medchaimist_verifies_pngs_and_stores_them_in_its_workbench(tmp_path, monkeypatch):
    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "source workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    dataset = import_dataset(run, *reference_inputs())
    mapped = open_map(run, dataset["dataset_ref"])
    saved = save_selection(run, mapped["map_ref"], nodes=["N7"])
    ref = saved["selection_ref"]
    marks = list(run.refresh().artifacts)
    interpreter, host_env = native_host(tmp_path, workspace, saved, os.environ)

    def host(*args):
        return run_host_command(tmp_path, interpreter, host_env, list(args))

    # The host's normal agent adapter retains the JSON descriptors, dropping the image blocks.
    stock = host(
        "-c",
        "import json,runpy,sys; call=runpy.run_path(sys.argv[1])['_call_explorer']; "
        "result=call('explorer_get_selection',{'selection_ref':sys.argv[2],'include_depictions':True}); "
        "print(json.dumps(result['depictions']))",
        str(EXAMPLE),
        ref,
    )
    assert [(r["compound_id"], r["batch_id"]) for r in stock["records"]] == [
        ("A", "A1"),
        ("B", "B1"),
    ]
    assert all("data" not in record for record in stock["records"])

    page = host(str(EXAMPLE), "read", ref, "--include-depictions", "--cursor", "1", "--limit", "1")
    assert page["membership_sha256"] == saved["membership_sha256"]
    [record] = page["depictions"]["records"]
    assert (record["compound_id"], record["batch_id"]) == ("B", "B1")
    assert record["source_smiles_sha256"] == hashlib.sha256(b"C[C@@H](O)C(=O)O").hexdigest()
    assert (
        hashlib.sha256(base64.b64decode(record["data"], validate=True)).hexdigest()
        == stock["records"][1]["sha256"]
    )
    assert [(r["observation_id"], r["relation"]) for r in page["observations"]] == [("r02", "<")]

    shown = host(str(EXAMPLE), "show", ref, "--include-depictions")
    records = shown["depictions"]["records"]
    assert [{k: v for k, v in r.items() if k != "workspace_file"} for r in records] == stock[
        "records"
    ]
    assert records[0]["sha256"] != records[1]["sha256"]
    reopened = host(
        "-c",
        """
import hashlib, json, sys
from medchaimist.session import store, workspace
thread = sys.argv[1]
answer = store.load(thread).turns[0].answer
files = {e.name: hashlib.sha256(workspace.resolve(thread, e.path).read_bytes()).hexdigest()
         for e in workspace.tree(thread) if not e.is_dir}
print(json.dumps({'answer': answer, 'files': files}))
""",
        shown["thread_id"],
    )
    assert reopened["files"] == {r["workspace_file"]: r["sha256"] for r in records}
    for r in records:
        assert (
            f"/api/workspace/{shown['thread_id']}/download?path={r['workspace_file']}"
            in reopened["answer"]
        )
    assert "base64" not in reopened["answer"]
    assert list(run.refresh().artifacts) == marks


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the installed host interpreter",
)
def test_medchaimist_compares_saved_selections_in_the_source_run(tmp_path, monkeypatch):
    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "comparison"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    run = RunContext.create("mcp-session", session_id="lab")
    registry, assays, sdf = reference_inputs()
    dataset = import_dataset(run, registry, assays, sdf)
    mapped = open_map(run, dataset["dataset_ref"])
    left = save_selection(run, mapped["map_ref"], nodes=["N7"])
    right = save_selection(run, mapped["map_ref"], compounds=["B", "C"])
    interpreter, host_env = native_host(tmp_path, workspace, left, os.environ)
    compare = [str(EXAMPLE), "compare", left["selection_ref"], right["selection_ref"]]
    result = run_host_command(tmp_path, interpreter, host_env, compare)
    assert "thread_id" not in result
    assert result["left_membership_sha256"] == left["membership_sha256"]
    assert result["right_membership_sha256"] == right["membership_sha256"]
    assert result["source_compounds"]["both"]["preview"] == ["B"]

    shown = run_host_command(tmp_path, interpreter, host_env, [*compare, "--show"])
    assert shown["dataset_ref"] == dataset["dataset_ref"] and shown["map_ref"] == mapped["map_ref"]
    assert [(row["Left"], row["Right"], row["Shared"]) for row in shown["totals"]] == [
        (2, 2, 1),
        (2, 2, 1),
        (3, 2, 1),
    ]
    read = """
import json, sys
from medchaimist.session import store
session = store.load(sys.argv[1])
print(json.dumps([e['data'] for e in session.turns[0].events if e['type'] == 'artifact']))
"""
    artifacts = run_host_command(tmp_path, interpreter, host_env, ["-c", read, shown["thread_id"]])
    [plot] = [a["data"] for a in artifacts if a["kind"] == "plot"]
    nodes = {p["node"]: p for p in plot["points"]}
    assert len(nodes) == 9 and nodes["N7"]["group"] == "Shared compounds"
    assert tuple(
        nodes["N7"][key]
        for key in (
            "x",
            "y",
            "left_compounds",
            "right_compounds",
            "both_compounds",
            "total_compounds",
        )
    ) == (1, 2, 2, 1, 1, 2)
    assert nodes["N3"]["group"] == "Right selection only"
    tables = {a["data"]["caption"]: a["data"]["rows"] for a in artifacts if a["kind"] == "table"}
    [totals_caption] = [
        caption for caption in tables if caption.startswith("Totals across both saved selections")
    ]
    assert tables[totals_caption] == shown["totals"]
    for key in ("left_label", "right_label"):
        if key in result:
            assert shown[key] == result[key] and result[key] in totals_caption
    [node_table] = [
        rows for caption, rows in tables.items() if "common bar scale from 0 to 2" in caption
    ]
    [node] = [row for row in node_table if row["Node"] == "N7"]
    assert (node["Left"], node["Right"], node["Shared"]) == ("2 ████████", "1 ████", "1 ████")
    provenance = {row["field"]: row["value"] for row in tables["Comparison provenance"]}
    for key in (
        "session_id",
        "run_id",
        "map_ref",
        "dataset_ref",
        "left_ref",
        "right_ref",
        "left_membership_sha256",
        "right_membership_sha256",
    ):
        assert provenance[key] == result[key]

    # A sparse fitted-grid preview can omit the global maximum. The native
    # table must retain the server scale and show a late selected node first.
    sparse = dict(result["comparison_map"], grid_shape=[1, 300], scale_max=8)
    sparse.update(
        x={"label": "Grid column", "ticks": [str(i + 1) for i in range(300)]},
        y={"label": "Grid row", "ticks": ["1"]},
        cell_preview={"total_cells": 300, "returned_cells": 60, "complete": False},
        cells=[
            {
                "node": f"N{i}",
                "x": i,
                "y": 0,
                "both_compounds": 0,
                "left_compounds": int(i == 59),
                "right_compounds": int(i == 59),
                "total_compounds": 2 * int(i == 59),
            }
            for i in range(60)
        ],
    )
    inputs = tmp_path / "sparse.json"
    inputs.write_text(json.dumps(sparse), encoding="utf-8")
    render = """
import json, runpy, sys
from pathlib import Path
grid = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
print(json.dumps(runpy.run_path(sys.argv[1])['_comparison_grid'](grid)))
"""
    preview_plot, preview_table = run_host_command(
        tmp_path, interpreter, host_env, ["-c", render, str(EXAMPLE), str(inputs)]
    )
    assert (
        len(preview_plot["data"]["points"]) == 60 and "60 of 300" in preview_plot["data"]["caption"]
    )
    assert preview_table["data"]["truncated"] and preview_table["data"]["total"] == 300
    rows = preview_table["data"]["rows"]
    assert len(rows) == 50 and rows[0]["Node"] == "N59"
    assert (rows[0]["Source X"], rows[0]["Left"], rows[0]["Right"], rows[0]["Shared"]) == (
        "60",
        "1 █",
        "1 █",
        "0",
    )

    alternate = import_dataset(run, registry, assays)
    alternate_map = open_map(run, alternate["dataset_ref"])
    other = save_selection(run, alternate_map["map_ref"], compounds=["B"])
    refused = subprocess.run(
        [interpreter, str(EXAMPLE), "compare", left["selection_ref"], other["selection_ref"]],
        cwd=tmp_path,
        env=host_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert refused.returncode and "common reference map" in refused.stderr.lower()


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
        tmp_path,
        interpreter,
        unbound,
        [str(EXAMPLE), "read", handoff, "--cursor", "1", "--include-depictions"],
    )
    assert opened["selection_ref"] == authored["selection_ref"]
    assert opened["membership_sha256"] == authored["membership_sha256"]
    assert [(r["observation_id"], r["relation"]) for r in opened["observations"]] == [("r02", "<")]
    assert "map_summary" not in opened
    [drawing] = opened["depictions"]["records"]
    assert (drawing["compound_id"], drawing["batch_id"]) == ("B", "B1")
    assert hashlib.sha256(base64.b64decode(drawing["data"])).hexdigest() == drawing["sha256"]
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


def run_host_command(
    tmp_path, interpreter, host_env, arguments, command_prefix=(), *, input_text=None
):
    output = subprocess.run(
        [*command_prefix, interpreter, *arguments],
        env=host_env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        input=input_text,
        timeout=120,
    )
    assert output.returncode == 0, output.stderr
    return json.loads(output.stdout)


def run_host_tool(tmp_path, interpreter, environment, tool_name, arguments):
    program = (
        "import json, runpy, sys; "
        "call = runpy.run_path(sys.argv[1])['_call_explorer']; "
        "print(json.dumps(call(sys.argv[2], json.loads(sys.argv[3]))))"
    )
    return run_host_command(
        tmp_path,
        interpreter,
        environment,
        ["-c", program, str(EXAMPLE), tool_name, json.dumps(arguments)],
    )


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
    assert not {"dataset_ref", "continuation_ref", "narrowed_export"}.intersection(result)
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


@pytest.mark.skipif(
    not os.getenv("MEDCHAIMIST_PYTHON"),
    reason="Set MEDCHAIMIST_PYTHON to the installed MedChAImist interpreter",
)
def test_medchaimist_continues_a_granted_selection_in_its_own_run(tmp_path, monkeypatch):
    from rdkit import Chem

    from cs_copilot.examples.explorer import reference_inputs
    from cs_copilot.explorer.handoff import share_selection
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "local workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    source = RunContext.create("mcp-session", session_id="publisher")
    original = import_dataset(source, *reference_inputs())
    source_map = open_map(source, original["dataset_ref"])
    parent = save_selection(source, source_map["map_ref"], nodes=["N7"])
    grant = share_selection(source, parent["selection_ref"], include_exports=True)
    source_dir = workspace / "sessions" / source.layout.session_id

    def source_bytes():
        return {
            p.relative_to(source_dir): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_dir.rglob("*")
            if p.is_file()
        }

    before = source_bytes()
    assert before
    interpreter, host_env = native_host(tmp_path, workspace, parent, os.environ)
    server = json.loads(host_env["MCP_SERVERS_JSON"])["chemspace-explorer"]["command"]
    independent = config(workspace, None, None, server, "--profile", "explorer", "--local-handoffs")
    host_env["MCP_SERVERS_JSON"] = json.dumps(independent)
    for key in ("SESSION_ID", "CS_COPILOT_RUN_ID", "CHEMSPACE_WORKSPACE"):
        host_env.pop(key, None)
    directory = tmp_path / "compound A"
    result = run_host_command(
        tmp_path,
        interpreter,
        host_env,
        [
            str(EXAMPLE),
            "export-handoff",
            "--continue-analysis",
            "--compound",
            "A",
            "--output-dir",
            str(directory),
        ],
        input_text=grant["handoff_ref"] + "\n",
    )
    assert result["run_id"] != parent["run_id"]
    assert result["source"]["selection_ref"] == parent["selection_ref"]
    assert result["source"]["selection_sha256"] == grant["selection_sha256"]
    assert (
        result["source"]["membership_sha256"]
        == parent["membership_sha256"]
        == result["membership_sha256"]
    )
    assert result["counts"] == {
        "source_compounds": 2,
        "structure_records": 2,
        "assay_observations": 3,
    }
    assert result["snapshot_sha256"] != original["snapshot_sha256"]
    narrowed = result["narrowed_export"]
    assert (narrowed["session_id"], narrowed["run_id"], narrowed["dataset_ref"]) == (
        result["session_id"],
        result["run_id"],
        result["dataset_ref"],
    )
    assert narrowed["counts"] == {
        "source_compounds": 1,
        "structure_records": 1,
        "assay_observations": 2,
    }
    assert narrowed["membership_sha256"] != result["membership_sha256"]

    # Reconnect using only the recipient's IDs and the ordinary read-only profile.
    reader = config(workspace, result["session_id"], result["run_id"], server)
    reader_env = {**host_env, "MCP_SERVERS_JSON": json.dumps(reader)}
    child = run_host_tool(
        tmp_path, interpreter, reader_env, "explorer_inspect_view", {"map_ref": narrowed["map_ref"]}
    )
    assert child["counts"] == result["counts"]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in child["compounds"]] == [
        ("A", "A1", "C[C@H](O)C(=O)O"),
        ("B", "B1", "C[C@@H](O)C(=O)O"),
    ]
    assert [r["observation_id"] for r in child["observations"]] == ["r01", "r02", "r03"]
    page = run_host_command(
        tmp_path,
        interpreter,
        reader_env,
        [str(EXAMPLE), "read", narrowed["selection_ref"], "--limit", "5"],
    )
    assert page["continuation_ref"] == result["continuation_ref"]
    assert page["derived_from"]["selection_ref"] == parent["selection_ref"]
    assert page["derived_from"]["membership_sha256"] == parent["membership_sha256"]
    assert [(r["compound_id"], r["batch_id"], r["smiles"]) for r in page["compounds"]] == [
        ("A", "A1", "C[C@H](O)C(=O)O")
    ]
    fields = ("observation_id", "compound_id", "relation", "value", "unit")
    expected = [("r01", "A", "=", "10", "nM"), ("r02", "A", "<", "10", "nM")]
    assert [tuple(r[k] for k in fields) for r in page["observations"]] == expected
    csv_bytes = (directory / "observations.csv").read_bytes()
    sdf_bytes = (directory / "structures.sdf").read_bytes()
    assert [
        tuple(r[k] for k in fields) for r in csv.DictReader(io.StringIO(csv_bytes.decode()))
    ] == expected
    [mol] = Chem.ForwardSDMolSupplier(io.BytesIO(sdf_bytes))
    assert (
        mol.GetProp("compound_id"),
        mol.GetProp("batch_id"),
        mol.GetProp("series_tag"),
        Chem.MolToSmiles(mol),
    ) == ("A", "A1", "pair-A", "C[C@H](O)C(=O)O")
    assert narrowed["output_sha256"] == {
        "csv": hashlib.sha256(csv_bytes).hexdigest(),
        "sdf": hashlib.sha256(sdf_bytes).hexdigest(),
    }
    manifest = json.loads((directory / "manifest.json").read_bytes())
    assert (
        manifest["selection_ref"] == narrowed["selection_ref"]
        and manifest["membership_sha256"] == page["membership_sha256"]
    )
    shown = run_host_command(
        tmp_path,
        interpreter,
        reader_env,
        [str(EXAMPLE), "show", narrowed["selection_ref"], "--include-depictions"],
    )
    assert shown["parent_selection_ref"] == parent["selection_ref"]
    assert shown["parent_membership_sha256"] == parent["membership_sha256"]
    assert shown["continuation_ref"] == result["continuation_ref"]
    assert grant["handoff_ref"] not in json.dumps([result, page, manifest, shown])
    assert source_bytes() == before
