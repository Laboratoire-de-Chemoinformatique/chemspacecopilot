import base64
import hashlib
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from cs_copilot.commands import main
from cs_copilot.explorer.depiction import depict_page
from cs_copilot.explorer.structure_downloads import save_structure_page


def test_cli_downloads_only_the_requested_page_and_preserves_conflicts(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("SESSION_ID", "structure-sheet")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))

    def run(*args):
        main(["explorer", *args])
        return json.loads(capsys.readouterr().out)

    dataset = run("import", "--reference")
    map_ref = run("map", "--dataset", dataset["dataset_ref"])["map_ref"]
    saved = run("save", "--map", map_ref, "--node", "N7")
    inspect = ("inspect", "--map", map_ref, "--node", "N7")
    get = ("get", "--selection", saved["selection_ref"])
    artifact_index = next((tmp_path / "workspace").rglob("artifacts/index.json"))
    before_read = artifact_index.read_bytes()
    original = run(*get)
    assert "depictions" not in original and "depictions" not in run(*inspect)
    first_dir, atlas = tmp_path / "drawings", tmp_path / "atlas.html"
    first = run(*get, "--structures-dir", str(first_dir), "--html", str(atlas))
    index = json.loads((first_dir / "index.json").read_bytes())
    assert index["selection_ref"] == saved["selection_ref"]
    assert index["membership_sha256"] == saved["membership_sha256"]
    assert index["page_structure_count"] == 2 and index["omitted_structure_count"] == 0
    from rdkit import rdBase

    assert (
        index["renderer"]
        == first["depictions"]["renderer"]
        == {"name": "RDKit", "version": rdBase.rdkitVersion}
    )
    assert index["records"] == first["depictions"]["records"]
    assert first["downloaded"]["structures_html"] == str(first_dir / "index.html")
    assert first["downloaded"]["structures_index"] == str(first_dir / "index.json")
    assert first["downloaded"]["view_ref"] == str(atlas) and atlas.is_file()
    assert (
        first["counts"] == original["counts"] and first["observations"] == original["observations"]
    )
    assert first["observations"][1]["relation"] == "<"
    images = []
    for position, (original_row, metadata) in enumerate(
        zip(first["compounds"], index["records"], strict=True), 1
    ):
        assert "data" not in metadata
        assert (metadata["compound_id"], metadata["batch_id"]) == (
            original_row["compound_id"],
            original_row["batch_id"],
        )
        assert (
            hashlib.sha256(original_row["smiles"].encode()).hexdigest()
            == metadata["source_smiles_sha256"]
        )
        assert metadata["filename"] == f"structure-{position:02d}.png"
        path = first_dir / metadata["filename"]
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == metadata["sha256"]
        assert base64.b64encode(data).decode() not in json.dumps(first)
        with Image.open(path) as png:
            assert png.format == "PNG" and png.size == (320, 220)
        images.append(data)
    assert images[0] != images[1]
    assert all(base64.b64encode(png) in (first_dir / "index.html").read_bytes() for png in images)

    second_dir = tmp_path / "second"
    second = run(*inspect, "--cursor", "1", "--limit", "1", "--structures-dir", str(second_dir))
    [batch_b] = second["depictions"]["records"]
    assert (
        batch_b["batch_id"] == "B1" and (second_dir / batch_b["filename"]).read_bytes() == images[1]
    )
    assert json.loads((second_dir / "index.json").read_bytes())["cursor"] == 1
    empty = tmp_path / "empty"
    last = run(*get, "--cursor", "2", "--structures-dir", str(empty))
    assert not last["depictions"]["records"]
    assert (
        last["depictions"]["omitted_structure_count"]
        == last["depictions"]["page_structure_count"]
        == 0
    )
    assert last["observations"][0]["observation_id"] == "r03"
    assert sorted(p.name for p in empty.iterdir()) == ["index.html", "index.json"]

    collision = tmp_path / "existing"
    collision.mkdir()
    (collision / "unrelated").write_bytes(b"keep")
    (collision / "index.html").write_bytes(b"earlier contact sheet")
    other = tmp_path / "rollback.html"
    with pytest.raises(SystemExit):
        run(*get, "--structures-dir", str(collision), "--html", str(other))
    assert "exists" in capsys.readouterr().err.lower()
    assert not other.exists()
    assert sorted(p.name for p in collision.iterdir()) == ["index.html", "unrelated"]
    assert (collision / "index.html").read_bytes() == b"earlier contact sheet"
    assert artifact_index.read_bytes() == before_read


def _sample_page():
    rows = [
        {"compound_id": "../lab", "batch_id": str(i), "smiles": smiles}
        for i, smiles in enumerate(["C" * 129, "N[C@@H](C)O", "CC", "O", "CCCl", "C=O"])
    ]
    return {
        "compounds": rows,
        "observations": [],
        "run_id": "run1",
        "session_id": "session1",
        "map_ref": "map",
        "dataset_ref": "dataset",
        "counts": {"source_compounds": 1, "structure_records": 6, "assay_observations": 0},
        "depictions": depict_page(rows),
    }


def test_native_drawings_preserve_order_report_skips_and_never_use_source_ids_as_paths(tmp_path):
    page = _sample_page()
    native = [base64.b64decode(r.pop("data")) for r in page["depictions"]["records"] if "data" in r]
    assert len(native) == 3
    destination = tmp_path / "native"

    def publish():
        try:
            return save_structure_page(page, destination, images=native)
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish) for _ in range(2)]
        results = [future.result() for future in futures]
        successes = [result for result in results if result is not None]
    assert len(successes) == 1
    report = successes[0]["depictions"]
    skipped, second, third, fourth = report["records"]
    assert skipped["unavailable"] and "filename" not in skipped
    assert report["page_structure_count"] == 6 and report["omitted_structure_count"] == 2
    assert [r["filename"] for r in [second, third, fourth]] == [
        f"structure-{i:02d}.png" for i in (2, 3, 4)
    ]
    assert all(r["compound_id"] == "../lab" for r in report["records"])
    assert sorted(p.name for p in destination.iterdir()) == [
        "index.html",
        "index.json",
        "structure-02.png",
        "structure-03.png",
        "structure-04.png",
    ]
    assert not (tmp_path / "lab").exists()


@pytest.mark.parametrize(
    "failure", ["missing", "short", "extra", "identity", "digest", "mime", "size", "invalid-png"]
)
def test_invalid_native_or_missing_depictions_publish_nothing(tmp_path, failure):
    page = _sample_page()
    records = page["depictions"]["records"]
    images = [base64.b64decode(r.pop("data")) for r in records if "data" in r]
    if failure == "missing":
        del page["depictions"]
    elif failure == "short":
        images.pop()
    elif failure == "extra":
        images.append(images[-1])
    elif failure == "identity":
        records[1]["batch_id"] = "different"
    elif failure == "digest":
        records[1]["sha256"] = "0" * 64
    elif failure == "mime":
        records[1]["mime_type"] = "image/gif"
    elif failure == "size":
        records[1]["width"] += 1
    else:
        images[0] = b"invalid"
        records[1]["sha256"] = hashlib.sha256(images[0]).hexdigest()
    destination = tmp_path / "nothing"
    with pytest.raises((ValueError, OSError)):
        save_structure_page(page, destination, images=images)
    assert not destination.exists()
