import base64
import hashlib
import io

import pytest
from lxml import html
from PIL import Image

from cs_copilot.explorer.structure_report import render_structure_report


def test_offline_sheet_binds_images_to_originals_and_keeps_observation_scope():
    container = io.BytesIO()
    Image.new("RGB", (320, 220), color="white").save(container, format="PNG")
    png = container.getvalue()
    compound, smiles = "<sample>", "C[C@H](O)C(=O)O"
    row = {"compound_id": compound, "batch_id": "A1", "smiles": smiles}
    page = {
        "compounds": [row],
        "observations": [
            {
                "observation_id": "r02",
                "compound_id": compound,
                "batch_id": "A1",
                "assay_id": "demo",
                "endpoint": "IC50",
                "relation": "<",
                "value": "10",
                "unit": "nM",
            },
            {
                "observation_id": "r03",
                "compound_id": "B",
                "batch_id": "B1",
                "assay_id": "other",
                "endpoint": "score",
                "relation": "=",
                "value": 0,
                "unit": "",
            },
        ],
        "region": ["N4", "N8"],
        "membership_sha256": "1" * 64,
        "handoff_ref": "private-capability",
    }
    record = {
        **row,
        "filename": "structure-01.png",
        "sha256": hashlib.sha256(png).hexdigest(),
        "source_smiles_sha256": hashlib.sha256(smiles.encode()).hexdigest(),
    }
    images = {record["filename"]: png}
    document = html.fromstring(render_structure_report(page, [record], images).decode())
    assert document.xpath("string(//article/h2)") == compound and not document.xpath("//sample")
    assert document.xpath("string(//article/code|//article//code)") == smiles
    [data_url] = document.xpath("//img/@src")
    assert base64.b64decode(data_url.split(",", 1)[1], validate=True) == png
    assert document.xpath("//table/tbody/tr/td[last()]/text()") == ["< 10 nM", "= 0"]
    assert document.xpath("//table/tbody/tr/td[2]/text()") == [compound, "B"]
    assert (
        not document.xpath("//script|//link[@href]")
        and "private-capability" not in document.text_content()
    )
    with pytest.raises(ValueError, match="checksum"):
        render_structure_report(page, [record], {record["filename"]: b"other"})
    with pytest.raises(ValueError, match="SMILES"):
        render_structure_report({**page, "compounds": [{**row, "smiles": "CC"}]}, [record], images)


def test_offline_sheet_distinguishes_unavailable_and_empty_pages():
    row = {"compound_id": "A", "batch_id": "A1", "smiles": "CCO"}
    record = {
        **row,
        "source_smiles_sha256": hashlib.sha256(b"CCO").hexdigest(),
        "unavailable": "Drawing unavailable",
    }
    doc = html.fromstring(
        render_structure_report({"compounds": [row], "observations": []}, [record], {})
    )
    assert not doc.xpath("//img") and "Drawing unavailable" in doc.text_content()
    assert "0 of 1" in doc.text_content()
    empty = html.fromstring(render_structure_report({"compounds": [], "observations": []}, [], {}))
    assert "No structure records on this page" in empty.text_content()
