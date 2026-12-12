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


def test_offline_child_evidence_distinguishes_the_copied_population(reference):
    map_doc, rows, assays = reference
    assert b"Parent selection" not in render_view(map_doc, rows, assays)
    parent = {
        "session_id": "source-session",
        "run_id": "source-run",
        "selection_ref": "cscopilot://runs/source-run/artifacts/explorer-" + "1" * 64,
        "selection_sha256": "2" * 64,
        "membership_sha256": "3" * 64,
        "counts": {"source_compounds": 2, "structure_records": 2, "assay_observations": 3},
    }
    child = dict(
        map_doc,
        run_id="child-run",
        continuation_ref="cscopilot://runs/child-run/artifacts/explorer-" + "4" * 64,
        derived_from=parent,
    )
    doc = html.fromstring(render_view(child, rows, assays, selected_keys={("B", "B1")}).decode())
    labels = doc.xpath("//aside/dl/dt/text()")
    evidence = dict(zip(labels, doc.xpath("//aside/dl/dd/text()"), strict=True))
    assert (
        evidence["Copied from parent selection"]
        == "2 distinct compounds · 2 structure records · 3 assay observations"
    )
    assert evidence["Parent selection"] == parent["selection_ref"]
    assert evidence["Parent membership SHA-256"] == parent["membership_sha256"]
    assert evidence["Child dataset provenance"] == child["continuation_ref"]
    assert (
        "1 distinct compound · 1 structure record · 1 assay observation"
        in doc.get_element_by_id("overview").text_content()
    )
    assert "coordinates belong to this child map" in doc.text_content()
    assert not doc.xpath("//aside//a")
    # An invalid reference is never embedded, even inside markup or script content.
    bearer = "cscopilot://handoffs/" + "5" * 64
    child["derived_from"] = {**parent, "selection_ref": bearer}
    invalid = render_view(child, rows, assays)
    assert b"Parent selection evidence" in invalid and bearer.encode() not in invalid


def test_offline_region_marks_empty_cells_and_keeps_source_rows_scoped(reference):
    doc = html.fromstring(
        render_view(
            *reference,
            selected_keys={("A", "A1"), ("B", "B1")},
            region=["N4", "N8"],
            region_bounds=[1, 1, 2, 2],
        ).decode()
    )
    assert set(doc.xpath("//a[@data-in-region]/b/text()")) == {"N4", "N5", "N7", "N8"}
    assert doc.xpath("//a[@aria-label='N4, 0 distinct compounds, inside saved region']")
    assert doc.xpath("//dt[text()='Region corners']/following-sibling::dd[1]/text()") == [
        "N4 to N8"
    ]
    assert doc.xpath("//dt[text()='Cells in region']/following-sibling::dd[1]/text()") == ["4"]
    records = doc.get_element_by_id("overview").text_content()
    assert "< 10 nM" in records and "r04" not in records
    with pytest.raises(ValueError, match="grid bounds"):
        render_view(
            *reference, selected_keys=set(), region=["N4", "N8"], region_bounds=[0, 0, 1, 1]
        )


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
        region_doc = html.fromstring(
            render_view(
                source,
                rows,
                assays,
                selected_keys={("B", "B1")},
                region=[grid[1][0], grid[3][4]],
                region_bounds=[0, 1, 4, 3],
            ).decode()
        )
        encoded = region_doc.xpath("//img[@class='fitted-heatmap']/@src")[0]
        highlighted = base64.b64decode(encoded.split(",", 1)[1])
        assert highlighted == map_png(grid, counts, method, region_bounds=(0, 1, 4, 3))
        assert highlighted != png
        assert region_doc.xpath(
            "//dt[text()='Cells in region']/following-sibling::dd[1]/text()"
        ) == ["15"]
