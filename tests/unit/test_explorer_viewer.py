"""The portable viewer uses the same map population for tables and evidence."""

import csv
import json
import shutil
from importlib.resources import files

import pytest
from lxml import html

from cs_copilot.explorer.viewer import render_view


@pytest.fixture
def reference():
    folder = files("cs_copilot.examples").joinpath("explorer_v1")
    reference = json.loads(folder.joinpath("projection.json").read_text())
    rows = list(csv.DictReader(folder.joinpath("registry.csv").read_text().splitlines()))
    assays = list(csv.DictReader(folder.joinpath("assays.csv").read_text().splitlines()))
    points = [
        {**r, "node": reference["assignments"][r["compound_id"]]}
        for r in rows
        if r["compound_id"] in reference["assignments"]
    ]
    return (
        {
            "grid": reference["grid"],
            "points": points,
            "node_counts": {"N7": 2, "N3": 1},
            "dataset_ref": "a verified source reference",
            "excluded_records": 1,
            "method": {
                "name": "illustrative-reference/v1",
                "description": reference["description"],
            },
            "derived_observations": {
                "r02": {"score_name": "pIC50", "normalized_relation": ">", "normalized_value": 8}
            },
        },
        rows,
        assays,
    )


def test_scriptless_tables_preserve_source_assays_and_stereo(reference):
    doc = html.fromstring(render_view(*reference).decode())
    href = doc.xpath("//a[starts-with(@aria-label, 'N7,')]/@href")[0]
    panel = doc.get_element_by_id(href[1:])
    assert (
        "2 distinct compounds · 2 structure records · 3 assay observations" in panel.text_content()
    )
    assert panel.xpath("(.//table)[1]/tbody/tr/td[3]/text()") == [
        "C[C@H](O)C(=O)O",
        "C[C@@H](O)C(=O)O",
    ]
    record = panel.xpath(".//tbody/tr[td[1]='r02']")[0]
    assert record.xpath("./td/text()")[-2:] == ["< 10 nM", "pIC50 > 8"]
    assert "invalid_structure_text" not in doc.text_content()
    assert not doc.xpath("//script[@src]|//link[@href]|//img[@src]")


def test_saved_views_filter_embedded_content_and_retain_empty_cells(reference):
    doc = html.fromstring(render_view(*reference, selected_keys={("B", "B1")}).decode())
    assert "Saved selection" in doc.text_content()
    assert "r03" in doc.text_content()
    assert all(s not in doc.text_content() for s in ("r01", "r02", "r04", "r05"))
    assert doc.xpath("//a[@aria-label='N7, 1 distinct compound']")
    empty = html.fromstring(render_view(*reference, selected_keys=set()).decode())
    assert (
        "0 distinct compounds · 0 structure records · 0 assay observations" in empty.text_content()
    )
    assert not empty.xpath("//tbody/tr")


def test_mol_properties_join_uses_source_compound_and_batch_in_each_panel(reference):
    original, rows, assays = reference
    # A second batch has a different source structure and the provider returned it first.
    rows = [*rows, {"compound_id": "A", "batch_id": "repeat", "smiles": "CCO"}]
    map_doc = dict(original, points=[*original["points"], {**rows[-1], "node": "N3"}])
    values = {
        "provider": "MedChAImist",
        "version": "0.5.3",
        "operation": "mol_properties",
        "property_data_ref": "verified-data",
        "input_sha256": "b" * 64,
        "selection_ref": "selected-batches",
        "records": [
            {**rows[-1], "mw": 46.1, "logp": 0.0, "tpsa": 20.2, "rings": 0},
            {**rows[1], "mw": "<excluded>"},
            {**rows[0], "mw": 90.1, "logp": -0.55, "tpsa": 57.5, "rings": 0},
        ],
    }
    doc = html.fromstring(
        render_view(
            map_doc, rows, assays, selected_keys={("A", "A1"), ("A", "repeat")}, properties=values
        ).decode()
    )
    overview = doc.get_element_by_id("overview")
    amounts = ".//table[caption='Calculated molecular properties']/tbody/tr"
    assert [r.xpath("td/text()") for r in overview.xpath(amounts)] == [
        ["A", "A1", "90.1", "-0.55", "57.5"],
        ["A", "repeat", "46.1", "0.0", "20.2"],
    ]
    assert doc.get_element_by_id("node-7").xpath(amounts)[0].xpath("td/text()")[:2] == ["A", "A1"]
    assert doc.get_element_by_id("node-3").xpath(amounts)[0].xpath("td/text()")[:2] == [
        "A",
        "repeat",
    ]
    assert not doc.get_element_by_id("node-0").xpath(amounts)
    assert "<excluded>" not in doc.text_content()
    assert overview.xpath(".//details//tbody/tr[1]/td[6]/text()") == ["0"]
    assert overview.xpath(".//details//tbody/tr[1]/td[8]/text()") == ["Unavailable"]
    assert overview.xpath(".//tbody/tr[td[1]='r02']/td[6]/text()") == ["< 10 nM"]
    evidence = doc.xpath("//aside")[0].text_content()
    assert all(
        term in evidence
        for term in (
            "MedChAImist 0.5.3",
            "mol_properties",
            "verified-data",
            "b" * 64,
            "selected-batches",
        )
    )
    assert not html.fromstring(render_view(*reference)).xpath(
        "//table[caption='Calculated molecular properties']"
    )


def test_property_view_rejects_ambiguous_batch_results(reference):
    row = {"compound_id": "A", "batch_id": "A1", "mw": 90.1}
    properties = {
        "provider": "MedChAImist",
        "version": "0.5.3",
        "operation": "mol_properties",
        "records": [row, row],
    }
    with pytest.raises(ValueError, match="Duplicate molecular properties"):
        render_view(*reference, properties=properties)


def test_bounded_previews_and_untrusted_labels(reference):
    map_doc, rows, assays = reference
    malicious = '<img src=x onerror="abc()">C<&'
    rows = [dict(rows[0], smiles=malicious)]
    observations = [
        dict(assays[0], observation_id=f"read-{i}", assay_id="<script>x</script>")
        for i in range(70)
    ]
    map_doc = dict(map_doc, points=map_doc["points"][:1])
    doc = html.fromstring(render_view(map_doc, rows, observations).decode())
    node = doc.get_element_by_id("node-7")
    assert "Assays · showing 25 of 70" in node.text_content()
    assert len(node.xpath(".//table[caption[starts-with(.,'Assays')]]/tbody/tr")) == 25
    assert len(doc.xpath("//script")) == 1 and not doc.xpath("//img")
    assert malicious in node.text_content() and "<script>x</script>" in node.text_content()
    assert "read-69" not in doc.text_content()


def test_descriptor_axis_units_and_origin(reference):
    map_doc, rows, assays = reference
    map_doc = dict(
        map_doc,
        method={
            "name": "rdkit-descriptor-grid/v1",
            "x": "molecular weight (Da)",
            "x_edges": [200, 400],
            "y": "Crippen logP",
            "y_edges": [1, 3],
        },
    )
    doc = html.fromstring(render_view(map_doc, rows, assays).decode())
    assert (
        "X · molecular weight (Da)" in doc.text_content()
        and "Y · Crippen logP" in doc.text_content()
    )
    assert doc.xpath("//a[contains(@class,'cell')]/b/text()") == [
        "N6",
        "N7",
        "N8",
        "N3",
        "N4",
        "N5",
        "N0",
        "N1",
        "N2",
    ]
    assert "[200, 400)" in doc.text_content()


def test_offline_keyboard_drilldown(reference):
    from pathlib import Path

    browser_api = pytest.importorskip("playwright.sync_api")
    with browser_api.sync_playwright() as playwright:
        executable = shutil.which("chromium") or playwright.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Chromium is unavailable")
        browser = playwright.chromium.launch(executable_path=executable)
        context = browser.new_context(offline=True, viewport={"width": 1180, "height": 840})
        page = context.new_page()
        requests = []
        errors = []
        page.on("request", lambda req: requests.append(req.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_content(render_view(*reference).decode())
        assert page.locator(".records:visible h2").inner_text() == "Mapped records"
        page.get_by_role("link", name="N6, 0 distinct compounds").focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("Enter")
        active = page.locator(".records:visible")
        assert active.locator("h2").inner_text() == "Node N7"
        assert active.locator("tbody tr").count() == 5
        assert "< 10 nM" in active.inner_text()
        assert "pIC50 > 8" in active.inner_text()
        page.get_by_role("link", name="N8, 0 distinct compounds").click()
        assert "No assay observations" in active.inner_text()
        page.get_by_role("link", name="Mapped records", exact=True).click()
        assert active.locator("tbody tr").count() == 7
        page.set_viewport_size({"width": 360, "height": 700})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not requests and not errors
        browser.close()


@pytest.mark.parametrize("side", [2, 32])
def test_fitted_view_keeps_native_node_coordinates_and_source_counts(reference, side):
    import base64

    from cs_copilot.explorer.figure import map_png

    original, rows, assays = reference
    # Native node IDs increase along y first, whereas grid rows render bottom to top.
    grid = [[f"N{x * side + y + 1}" for x in range(side)] for y in range(side)]
    method = {
        "name": "fitted-gtm/v1",
        "x": "GTM grid x",
        "y": "GTM grid y",
        "descriptor_type": "morgan",
        "chemographykit_version": "0.2.0",
    }
    points = [dict(p, node=grid[i][0]) for i, p in enumerate(original["points"][:2])]
    source = dict(
        original,
        grid=grid,
        method=method,
        points=points,
        projection_ref="projection-123",
        model_sha256="a" * 64,
        model_ref="model-123",
    )
    doc = html.fromstring(render_view(source, rows, assays, selected_keys={("B", "B1")}).decode())
    assert doc.xpath("string(//h1)") == "Fitted GTM map"
    assert all(s in doc.text_content() for s in ("projection-123", "model-123", "a" * 64, "r03"))
    assert "r01" not in doc.text_content()
    counts = {node: int(node == "N2") for line in grid for node in line}
    png = map_png(grid, counts, method)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    if side == 2:
        # Top row is N2, N4 at y=2; N1/N3 form the lower row.
        assert doc.xpath("//a[contains(@class,'cell')]/b/text()") == ["N2", "N4", "N1", "N3"]
        assert doc.xpath("//a[@aria-label='N2, 1 distinct compound']")
    else:
        encoded = doc.xpath("//img[@class='fitted-heatmap']/@src")[0]
        assert base64.b64decode(encoded.split(",", 1)[1]) == png
        lookup = json.loads(doc.get_element_by_id("node-lookup").get("data-counts"))
        assert len(lookup) == side * side and ["N2", 1, 1, 2] in lookup
        assert lookup[-1] == [f"N{side * side}", 0, side, side]
        assert len(doc.xpath("//section[@class='records']")) == 2
