"""Materialize published export bytes without loading or changing an originating run."""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from rdkit import Chem

from cs_copilot.commands import main
from cs_copilot.examples.explorer import reference_inputs
from cs_copilot.explorer import service
from cs_copilot.explorer.artifacts import ExplorerStore
from cs_copilot.explorer.handoff import export_handoff, share_selection
from cs_copilot.storage import S3
from cs_copilot.workflows import RunContext


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "lab"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(root))
    monkeypatch.setenv("USE_S3", "false")
    with S3.scoped_session_prefix("sessions/source"):
        run = RunContext.create("mcp-session", session_id="source")
        dataset = service.import_dataset(run, *reference_inputs())
        mapped = service.open_map(run, dataset["dataset_ref"])
        saved = service.save_selection(run, mapped["map_ref"], nodes=["N7"])
        exported = service.export_selection(run, saved["selection_ref"])
    return root, run, exported


def download(root, session, manifest_ref, directory, *extra):
    return main(
        [
            "explorer",
            "download",
            "--workspace",
            str(root),
            "--session-id",
            session,
            "--manifest",
            manifest_ref,
            "--output-dir",
            str(directory),
            *extra,
        ]
    )


@pytest.mark.parametrize("handoff", [False, True], ids=["source", "recipient"])
def test_download_completed_export_with_original_stereo_and_assays(
    source, tmp_path, capsys, handoff
):
    root, run, exported = source
    if handoff:
        with S3.scoped_session_prefix("sessions/source"):
            grant = share_selection(run, exported["selection_ref"], include_exports=True)
        with S3.scoped_session_prefix("sessions/recipient"):
            run = RunContext.create("mcp-session", session_id="recipient")
            exported = export_handoff(run, grant["handoff_ref"])
        # Source data and permission storage are offline after the recipient accepted its export.
        shutil.rmtree(root / "sessions" / "source")
        shutil.rmtree(root / ".chemspace-handoffs")
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        run.complete()
    output = tmp_path / "collected data"
    download(root, run.layout.session_id, exported["manifest_ref"], output)
    result = json.loads(capsys.readouterr().out)
    assert result["manifest_ref"] == exported["manifest_ref"]
    assert result["session_id"] == run.layout.session_id and result["run_id"] == run.layout.run_id
    assert result["output_sha256"] == exported["output_sha256"]
    assert {Path(p).name for p in result["downloaded"].values()} == {
        "manifest.json",
        "structures.sdf",
        "observations.csv",
    }
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["membership_sha256"] == exported["membership_sha256"]
    for kind, name in (("sdf", "structures.sdf"), ("csv", "observations.csv")):
        assert (
            hashlib.sha256((output / name).read_bytes()).hexdigest()
            == manifest["output_sha256"][kind]
        )
    mols = list(Chem.SDMolSupplier(str(output / "structures.sdf")))
    assert [
        (m.GetProp("compound_id"), m.GetProp("series_tag"), Chem.MolToSmiles(m)) for m in mols
    ] == [("A", "pair-A", "C[C@H](O)C(=O)O"), ("B", "pair-B", "C[C@@H](O)C(=O)O")]
    with (output / "observations.csv").open(newline="") as stream:
        assert [
            (r["observation_id"], r["relation"], r["unit"]) for r in csv.DictReader(stream)
        ] == [("r01", "=", "nM"), ("r02", "<", "nM"), ("r03", "=", "nM")]


def test_download_refuses_collisions_and_foreign_or_malformed_references(source, tmp_path, capsys):
    root, run, exported = source
    output = tmp_path / "files"
    output.mkdir()
    collision = output / "observations.csv"
    collision.write_bytes(b"original")
    for ref, session, options in (
        (exported["manifest_ref"], "source", []),
        (exported["selection_ref"], "source", []),
        (exported["manifest_ref"], "other", []),
        (exported["manifest_ref"], "source", ["--run-id", "other-run"]),
        (exported["manifest_ref"] + "/../elsewhere", "source", []),
    ):
        with pytest.raises(SystemExit) as caught:
            download(root, session, ref, output, *options)
        assert caught.value.code == 1
        assert capsys.readouterr().err
        assert list(output.iterdir()) == [collision]
        assert collision.read_bytes() == b"original"


@pytest.mark.parametrize("changed", ["schema", "digest", "parents", "children", "foreign", "bytes"])
def test_download_checks_registered_manifest_and_children_before_publishing(
    source, tmp_path, capsys, changed
):
    root, run, exported = source
    store = ExplorerStore(run)
    ref = exported["manifest_ref"]
    parents = store.describe(ref)["parents"]
    manifest = json.loads(store.read(ref))
    if changed == "bytes":
        Path(
            root,
            "sessions",
            run.layout.session_id,
            run.layout.artifact_rel_path(
                run.run.artifacts[exported["csv_ref"].split("/")[-1]].relative_path
            ),
        ).write_bytes(b"damaged")
    else:
        if changed == "schema":
            manifest["schema_version"] = True
        if changed == "digest":
            manifest["output_sha256"]["csv"] = "0" * 64
        if changed == "parents":
            parents = parents[:1]
        if changed == "children":
            manifest["csv_ref"] = manifest["sdf_ref"]
            parents[1] = parents[2]
        if changed == "foreign":
            with S3.scoped_session_prefix("sessions/source"):
                other = RunContext.create("mcp-session", session_id="source")
            foreign_ref = ExplorerStore(other).put(
                "explorer_assay_export", store.read(manifest["csv_ref"]), mime_type="text/csv"
            )
            manifest["csv_ref"] = foreign_ref
        ref = store.put(
            "explorer_export",
            json.dumps(manifest).encode(),
            mime_type="application/json",
            parents=tuple(parents),
        )
    output = tmp_path / "downloaded"
    with pytest.raises(SystemExit):
        download(root, "source", ref, output)
    assert capsys.readouterr().err
    assert not output.exists() or not list(output.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="POSIX local handoff storage permissions")
def test_recipient_download_rejects_untrusted_workspace_or_link_alias(source, tmp_path, capsys):
    root, source_run, original = source
    grant = share_selection(source_run, original["selection_ref"], include_exports=True)
    with S3.scoped_session_prefix("sessions/recipient"):
        recipient = RunContext.create("mcp-session", session_id="recipient")
        exported = export_handoff(recipient, grant["handoff_ref"])
    output = tmp_path / "files"
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(SystemExit):
        download(alias, "recipient", exported["manifest_ref"], output)
    assert "symlink" in capsys.readouterr().err.lower()
    root.chmod(0o770)
    with pytest.raises(SystemExit):
        download(root, "recipient", exported["manifest_ref"], output)
    assert "untrusted parent" in capsys.readouterr().err
    assert not output.exists()
    # A local ordinary source export has no private-handoff permission requirement.
    download(root, "source", original["manifest_ref"], output)
    assert (output / "structures.sdf").is_file()
