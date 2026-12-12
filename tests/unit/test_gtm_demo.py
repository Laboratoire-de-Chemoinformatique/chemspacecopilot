"""The interactive example projects ChEMBL onto a fixed NCI model."""

import csv
import io
import json
import math
from collections import Counter

import pytest

from cs_copilot.commands import main
from cs_copilot.examples import gtm
from cs_copilot.explorer import gtm_view
from cs_copilot.explorer.registry import prepare_import
from cs_copilot.mcp.facades.explorer import _import_inputs


def test_reference_and_projected_libraries_share_the_same_model_and_nodes():
    snapshots = {v: k for k, v in gtm.example_snapshots().items()}
    docs = {}
    for name, library in gtm.EXAMPLES.items():
        registry, assays, sdf = _import_inputs(None, None, None, name, None)
        dataset, _ = prepare_import(registry, assays, sdf)
        dataset["snapshot_sha256"] = snapshots[library]
        docs[library] = gtm.example_projection(dataset, "test")
        if library == "chembl":
            rows = list(csv.DictReader(io.StringIO(assays.decode())))
            assert Counter(r["relation"] for r in rows) == {"=": 698, ">": 280}
            assert len({r["assay_id"] for r in rows}) == 79
            assert all(r["unit"] == "nM" for r in rows)
    assert gtm.fit_info()["training"] == "NCI"
    assert len({d["model_sha256"] for d in docs.values()}) == 1
    assert docs["both"]["assignments"] == docs["chembl"]["assignments"] + docs["nci"]["assignments"]
    occupied = {}
    for library, count in (("nci", 1024), ("chembl", 897), ("both", 1921)):
        doc = docs[library]
        assert len(doc["assignments"]) == count and not doc["exclusions"]
        occupied[library] = {r["node_id"] for r in doc["assignments"]}
        assert math.fsum(n["density"] for n in doc["nodes"]) == pytest.approx(count)
    assert len(occupied["nci"] & occupied["chembl"]) == 66
    for total, nci, chembl in zip(
        *(d["nodes"] for d in (docs["both"], docs["nci"], docs["chembl"])), strict=True
    ):
        assert total["density"] == pytest.approx(nci["density"] + chembl["density"])


def test_packaged_projection_is_bound_to_the_approved_snapshot(monkeypatch):
    with pytest.raises(ValueError, match="snapshot"):
        gtm.example_projection({"snapshot_sha256": "0" * 64}, "arbitrary")
    read = gtm._read
    monkeypatch.setattr(
        gtm, "_read", lambda name: read(name) + (b" " if name == "projection.json" else b"")
    )
    with pytest.raises(ValueError, match="checksum"):
        gtm.example_projection({"snapshot_sha256": gtm.fit_info()["snapshot_sha256"]}, "test")


def test_html_defaults_to_a_durable_fitted_gtm(tmp_path, monkeypatch, capsys):
    # Native drawing is covered by the installed demo smoke test.
    monkeypatch.setattr(gtm_view, "_structure", lambda row, node: dict(row, node=node))
    output = tmp_path / "map.html"
    workspace = tmp_path / "lab"
    main(["demo", "--html", str(output), "--workspace", str(workspace), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["method"]["name"] == "fitted-gtm/v1"
    assert result["grid_shape"] == [25, 25]
    assert result["counts"]["source_compounds"] == 1921
    assert result["counts"]["assay_observations"] == 978
    html = output.read_text()
    assert "CHEMBL68920" in html and "NCI-1" in html and "{{GTM_DATA}}" not in html
    main(
        [
            "explorer",
            "inspect",
            "--workspace",
            str(workspace),
            "--map",
            result["map_ref"],
            "--compound",
            "CHEMBL68920",
        ]
    )
    page = json.loads(capsys.readouterr().out)
    assert page["projection_ref"] == result["projection_ref"]
    assert any(a["observation_id"] == "32260" for a in page["observations"])
