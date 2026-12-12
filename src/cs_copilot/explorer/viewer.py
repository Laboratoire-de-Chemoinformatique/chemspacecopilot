"""Portable, offline previews of the same compound/batch records used by Explorer exports."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from html import escape

_PREVIEW_LIMIT = 25


def _text(value: object) -> str:
    return escape(str(value), quote=True) if value is not None else ""


@dataclass
class _Preview:
    ids: set[str] = field(default_factory=set)
    structures: int = 0
    observations: int = 0
    rows: list[dict] = field(default_factory=list)
    assays: list[dict] = field(default_factory=list)

    def add_structure(self, row: dict) -> None:
        self.ids.add(row["compound_id"])
        self.structures += 1
        if len(self.rows) < _PREVIEW_LIMIT:
            self.rows.append(row)

    def add_observation(self, row: dict) -> None:
        self.observations += 1
        if len(self.assays) < _PREVIEW_LIMIT:
            self.assays.append(row)


def _table(caption: str, headings: tuple[str, ...], records: list[tuple]) -> str:
    header = "".join(f'<th scope="col">{_text(h)}</th>' for h in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in row) + "</tr>" for row in records
    )
    return (
        f'<div class="scroll"><table><caption>{_text(caption)}</caption>'
        f"<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _quantity(value: int, noun: str) -> str:
    return f"{value} {noun}" if value == 1 else f"{value} {noun}s"


def _parent_evidence(map_doc: dict) -> list[tuple[str, str]]:
    if "derived_from" not in map_doc and "continuation_ref" not in map_doc:
        return []
    parent = map_doc.get("derived_from")
    unavailable = [("Parent selection evidence", "Unavailable")]
    if not isinstance(parent, dict):
        return unavailable

    identifiers = (parent.get("session_id"), parent.get("run_id"), map_doc.get("run_id"))
    if not all(
        isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", v)
        for v in identifiers
    ):
        return unavailable
    refs = (
        (parent.get("selection_ref"), parent["run_id"]),
        (map_doc.get("continuation_ref"), map_doc["run_id"]),
    )
    for ref, run_id in refs:
        prefix = f"cscopilot://runs/{run_id}/artifacts/"
        if (
            not isinstance(ref, str)
            or not ref.startswith(prefix)
            or not re.fullmatch(r"explorer-[a-f0-9]{64}", ref[len(prefix) :])
        ):
            return unavailable
    if not all(
        isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v)
        for v in (parent.get("selection_sha256"), parent.get("membership_sha256"))
    ):
        return unavailable
    counts = parent.get("counts")
    units = (
        ("source_compounds", "distinct compound"),
        ("structure_records", "structure record"),
        ("assay_observations", "assay observation"),
    )
    if (
        not isinstance(counts, dict)
        or not all(type(counts.get(k)) is int and counts[k] >= 0 for k, _ in units)
        or counts["source_compounds"] > counts["structure_records"]
    ):
        return unavailable
    return [
        (
            "Copied from parent selection",
            " · ".join(_quantity(counts[k], label) for k, label in units),
        ),
        ("Parent session", parent["session_id"]),
        ("Parent run", parent["run_id"]),
        ("Parent selection", parent["selection_ref"]),
        ("Parent selection SHA-256", parent["selection_sha256"]),
        ("Parent membership SHA-256", parent["membership_sha256"]),
        ("Child dataset provenance", map_doc["continuation_ref"]),
    ]


def _panel(target: str, title: str, preview: _Preview, derived: dict) -> str:
    counts = " · ".join(
        _quantity(n, noun)
        for n, noun in (
            (len(preview.ids), "distinct compound"),
            (preview.structures, "structure record"),
            (preview.observations, "assay observation"),
        )
    )
    parts = [
        f'<section class="records" id="{target}" aria-labelledby="{target}-title">',
        f'<h2 id="{target}-title">{_text(title)}</h2><p class="counts">{counts}</p>',
    ]
    if preview.rows:
        parts.append(
            _table(
                f"Structures · showing {len(preview.rows)} of {preview.structures}",
                ("Compound", "Batch", "Source SMILES"),
                [(r["compound_id"], r["batch_id"], r["smiles"]) for r in preview.rows],
            )
        )
    if preview.assays:
        headings = ("Observation", "Compound", "Batch", "Assay", "Endpoint", "Original result")
        include_derived = any(r["observation_id"] in derived for r in preview.assays)
        if include_derived:
            headings += ("Derived result",)
        records = []
        for r in preview.assays:
            measurement = " ".join(
                str(r[k]) if r.get(k) is not None else "" for k in ("relation", "value", "unit")
            ).strip()
            cells = (
                r["observation_id"],
                r["compound_id"],
                r["batch_id"],
                r["assay_id"],
                r["endpoint"],
                measurement,
            )
            if include_derived:
                info = derived.get(r["observation_id"], {})
                value = info.get("normalized_value")
                display = (
                    f"{info.get('score_name', '')} {info.get('normalized_relation', '')} {value}".strip()
                    if value is not None
                    else "Unavailable"
                )
                cells += (display,)
            records.append(cells)
        parts.append(
            _table(f"Assays · showing {len(records)} of {preview.observations}", headings, records)
        )
    else:
        parts.append("<p class='empty'>No assay observations in this selection.</p>")
    return "".join(parts) + "</section>"


def _intervals(edges: list) -> list[str]:
    if not edges:
        return ["All values"]
    return [
        f"< {edges[0]}",
        *(f"[{a}, {b})" for a, b in zip(edges, edges[1:], strict=False)),
        f"≥ {edges[-1]}",
    ]


def _dense_map(grid, counts, method, detail_nodes, targets, region_bounds):
    from .figure import map_png

    raster = base64.b64encode(map_png(grid, counts, method, region_bounds=region_bounds)).decode(
        "ascii"
    )
    # The image covers every cell. A compact lookup keeps every exact count accessible
    # without generating thousands of focusable controls and tables in a printed view.
    lookup = [
        [node, counts[node], x + 1, y + 1]
        for y, row in enumerate(grid)
        for x, node in enumerate(row)
    ]
    encoded = _text(json.dumps(lookup, separators=(",", ":")))
    links = " ".join(
        f'<a class="overview" href="#{targets[node]}" data-view="{targets[node]}">{_text(node)}</a>'
        for node in detail_nodes
    )
    short_list = (
        f'<p>Source previews for the most populated cells</p><div class="node-links">{links}</div>'
        if links
        else ""
    )
    return (
        f'<img class="fitted-heatmap" alt="Fitted GTM grid of distinct source compound counts" '
        f'src="data:image/png;base64,{raster}">'
        f'<div id="node-lookup" data-counts="{encoded}">'
        '<label for="lookup-id">Find a node by ID</label> '
        '<input id="lookup-id" type="text" size="12" autocomplete="off"> '
        '<button id="lookup-button" type="button">Inspect cell</button>'
        '<p id="lookup-result" role="status"></p></div>' + short_list
    )


def render_view(
    map_doc: dict,
    rows: list[dict],
    assays: list[dict],
    *,
    selected_keys: set[tuple[str, str]] | None = None,
    region: list[str] | None = None,
    region_bounds: list[int] | None = None,
) -> bytes:
    """Render a map or saved membership. The HTML embeds bounded source previews per node.

    Interactive controls and ordinary fragment links point to the same rendered tables.
    Unmapped and out-of-selection records never enter the document.
    """
    grid = map_doc["grid"]
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Expected a non-empty rectangular map grid")
    nodes = [node for row in grid for node in row]
    if len(set(nodes)) != len(nodes):
        raise ValueError("Map node identifiers must be unique")
    # The selection service resolves these against the complete registered grid.
    if (region is None) != (region_bounds is None):
        raise ValueError("Rendering a saved region requires its corner names and grid bounds")
    if region_bounds is not None:
        left, bottom, right, top = region_bounds
        if (
            not 0 <= left <= right < len(grid[0])
            or not 0 <= bottom <= top < len(grid)
            or region != [grid[bottom][left], grid[top][right]]
        ):
            raise ValueError(
                "The saved region corners and grid bounds must identify the same cells"
            )
    previews = {node: _Preview() for node in nodes}
    overview = _Preview()
    projected = {
        (p["compound_id"], p["batch_id"]): p["node"]
        for p in map_doc["points"]
        if selected_keys is None or (p["compound_id"], p["batch_id"]) in selected_keys
    }
    for row in rows:
        node = projected.get((row["compound_id"], row["batch_id"]))
        if node is not None:
            previews[node].add_structure(row)
            overview.add_structure(row)
    for row in assays:
        node = projected.get((row["compound_id"], row["batch_id"]))
        if node is not None:
            previews[node].add_observation(row)
            overview.add_observation(row)
    method = map_doc["method"]
    reference = method["name"] == "illustrative-reference/v1"
    fitted = method["name"] == "fitted-gtm/v1"
    map_title = (
        "Fitted GTM map"
        if fitted
        else ("Illustrative reference map" if reference else "Chemical-space map")
    )
    overview_title = "Saved selection" if selected_keys is not None else "Mapped records"
    maximum = max((len(p.ids) for p in previews.values()), default=0)
    targets = {node: f"node-{i}" for i, node in enumerate(nodes)}
    xlabels = _intervals(method["x_edges"]) if "x_edges" in method else list(range(len(grid[0])))
    ylabels = _intervals(method["y_edges"]) if "y_edges" in method else list(range(len(grid)))
    if len(xlabels) != len(grid[0]) or len(ylabels) != len(grid):
        raise ValueError("Axis intervals must match map dimensions")
    dense = fitted and max(len(grid), len(grid[0])) > 8
    counts = {node: len(previews[node].ids) for node in nodes}
    detail_nodes = nodes
    if dense:
        occupied = (node for node in nodes if counts[node])
        detail_nodes = sorted(occupied, key=lambda node: -counts[node])[:_PREVIEW_LIMIT]
        map_controls = _dense_map(grid, counts, method, detail_nodes, targets, region_bounds)
    else:
        cells = []
        if fitted:
            xlabels = range(1, len(grid[0]) + 1)
            ylabels = range(1, len(grid) + 1)
        for y in reversed(range(len(grid))):  # Match the lower-left origin of the PNG.
            cells.append(f'<span class="tick">{_text(ylabels[y])}</span>')
            for x, node in enumerate(grid[y]):
                count = len(previews[node].ids)
                shade = (4 * count + maximum - 1) // maximum if maximum else 0
                in_region = region_bounds is not None and left <= x <= right and bottom <= y <= top
                region_attr = ' data-in-region="true"' if in_region else ""
                region_label = ", inside saved region" if in_region else ""
                cells.append(
                    f'<a class="cell shade-{shade}" href="#{targets[node]}" data-view="{targets[node]}" '
                    f'aria-label="{_text(node)}, {_quantity(count, "distinct compound")}{region_label}"{region_attr}>'
                    f"<b>{_text(node)}</b><span>{count}</span></a>"
                )
        cells.append("<span></span>")
        cells.extend(f'<span class="tick">{_text(v)}</span>' for v in xlabels)
        map_controls = (
            f'<div class="axes"><span>Y · {_text(method.get("y", "Grid row"))}</span>'
            f'<div class="grid" style="--cols:{len(grid[0])}">{"".join(cells)}</div>'
            f'<span>X · {_text(method.get("x", "Grid column"))}</span></div>'
        )
    evidence = [("Method", method["name"]), ("Map status", "Rendered from stored assignments")]
    if region is not None:
        evidence.extend(
            [
                ("Region corners", f"{region[0]} to {region[1]}"),
                ("Cells in region", (right - left + 1) * (top - bottom + 1)),
            ]
        )
    for key, label in (
        ("run_id", "Run"),
        ("dataset_ref", "Dataset"),
        ("map_ref", "Map"),
        ("selection_ref", "Selection"),
        ("snapshot_sha256", "Source SHA-256"),
        ("excluded_records", "Source records excluded"),
        ("projection_ref", "Fitted projection"),
        ("model_ref", "Fitted model"),
        ("model_sha256", "Model SHA-256"),
    ):
        if key in map_doc:
            evidence.append((label, map_doc[key]))
    if fitted:
        evidence.extend(
            [
                ("Descriptor", method["descriptor_type"]),
                ("ChemographyKit", method["chemographykit_version"]),
            ]
        )
    if method.get("rdkit_version"):
        evidence.append(("RDKit", method["rdkit_version"]))
    parent_evidence = _parent_evidence(map_doc)
    evidence.extend(parent_evidence)
    evidence_rows = "".join(f"<dt>{_text(k)}</dt><dd>{_text(v)}</dd>" for k, v in evidence)
    description = method.get("description") or method.get("boundary") or ""
    if fitted:
        description = "Compounds are assigned to their highest-responsibility node. Exact ties use the lowest numeric node ID."
    caption = (
        "Cell counts reflect distinct compound IDs in the saved selection."
        if selected_keys is not None
        else "Cell counts reflect distinct mapped compound IDs."
    )
    caption += (
        " The heatmap covers every node. Use its ID to look up any count. "
        "Use Explorer inspect for source rows outside the offline previews."
        if dense
        else " Select a cell to inspect its records."
    )
    if fitted:
        caption += " Counts use hard assignments. Weighted GTM density is a separate measure."
    if parent_evidence:
        caption += " Node labels and coordinates belong to this child map."
    style = _STYLE
    if region is not None:
        caption += " The purple outline marks the saved region, including its empty cells."
        style += "\n.cell[data-in-region]{border:3px solid #6137a0}"
    derived = map_doc.get("derived_observations", {})
    panels = [_panel("overview", overview_title, overview, derived)]
    panels.extend(
        _panel(targets[node], f"Node {node}", previews[node], derived) for node in detail_nodes
    )
    script_hash = base64.b64encode(hashlib.sha256(_SCRIPT.encode("utf-8")).digest()).decode("ascii")
    image_policy = "img-src data:; " if dense else ""
    markup = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; {image_policy}script-src 'sha256-{script_hash}'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{map_title} · ChemSpace Explorer</title><style>{style}</style></head><body>
<header><div class="wrap">ChemSpace Copilot <span>/ Explorer</span></div></header>
<main class="wrap"><h1>{map_title}</h1><p class="description">{_text(description)}</p>
<div class="workspace"><section class="map card" aria-label="Compound map"><div class="toolbar"><h2>Compound map</h2>
<a class="overview" href="#overview" data-view="overview">{overview_title}</a></div>
{map_controls}
<p class="legend">{caption}</p></section>
<aside class="card evidence"><h2>Evidence</h2><dl>{evidence_rows}</dl></aside>
<div class="card populations" aria-label="Map selection records">
<div id="announcement" role="status"></div>{"".join(panels)}</div></div></main>
<script>{_SCRIPT}</script></body></html>"""
    return markup.encode("utf-8")


_SCRIPT = """(() => {
  const links = Array.from(document.querySelectorAll('[data-view]'));
  const cells = Array.from(document.querySelectorAll('.cell'));
  const sections = Array.from(document.querySelectorAll('.records'));
  const columns = Number(document.querySelector('.grid')?.style.getPropertyValue('--cols'));
  const lookup = document.getElementById('node-lookup');
  if (lookup) {
    const counts = new Map(JSON.parse(lookup.dataset.counts).map(([node, n, x, y]) => [node, {n, x, y}]));
    const input = document.getElementById('lookup-id');
    const report = document.getElementById('lookup-result');
    function inspect() {
      const node = input.value.trim();
      const cell = counts.get(node);
      report.textContent = cell ? node + ' (' + cell.x + ', ' + cell.y + '): ' + cell.n +
        ' distinct compound' + (cell.n === 1 ? '' : 's') + '.' : 'No such node on this map.';
    }
    document.getElementById('lookup-button').addEventListener('click', inspect);
    input.addEventListener('keydown', event => { if (event.key === 'Enter') inspect(); });
  }
  function activate(id) {
    const view = sections.find(section => section.id === id) || sections[0];
    for (const section of sections) section.hidden = section !== view;
    for (const link of links) {
      if (link.dataset.view === view.id) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    document.getElementById('announcement').textContent =
      view.querySelector('h2').textContent + '. ' + view.querySelector('.counts').textContent;
  }
  for (const link of links) link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    activate(link.dataset.view);
  });
  cells.forEach((cell, i) => cell.addEventListener('keydown', event => {
    const col = i % columns;
    const offset = {ArrowUp:-columns, ArrowDown:columns, ArrowLeft:col ? -1 : 0,
                    ArrowRight:col + 1 < columns ? 1 : 0}[event.key];
    if (offset === undefined) return;
    event.preventDefault();
    if (cells[i + offset]) cells[i + offset].focus();
  }));
  window.addEventListener('hashchange', () => activate(location.hash.slice(1)));
  activate(location.hash.slice(1));
})();"""

_STYLE = """
:root{font-family:"DM Sans","Inter","Segoe UI",Arial,sans-serif;color:#172d28;background:#f2f5ef}
*{box-sizing:border-box}body{margin:0}.wrap{max-width:1260px;margin:auto;padding:0 clamp(14px,3vw,48px)}
header{background:#163e34;color:white;font-weight:650;padding:15px 0}header span{color:#cbe4d6;font-weight:400}
main.wrap{padding-top:clamp(20px,4vh,42px);padding-bottom:32px}h1,h2,p,dl,dd{margin:0}h1{font-size:clamp(29px,4vw,48px);line-height:1.07;letter-spacing:-.05em}
h2{font-size:clamp(20px,2vw,26px);letter-spacing:-.035em}.description,.counts,.legend,.axes>span,.empty{color:#506358;font-size:14px;line-height:1.45}
.description{margin:8px 0 20px}.workspace{display:grid;grid-template-columns:minmax(0,2.4fr) minmax(225px,1fr);grid-template-areas:"map facts" "rows facts";align-items:start;gap:14px}
.card{background:#fff;border:1px solid #d1ddd2;border-radius:12px;padding:clamp(15px,2.2vw,26px);min-width:0}
.fitted-heatmap{display:block;max-width:100%;height:auto;margin:auto}.node-links{display:flex;flex-wrap:wrap;gap:.4em;margin:.6em 0}
#node-lookup{margin:.75em 0}#node-lookup button,#node-lookup input{font:inherit;padding:.25em .5em}#lookup-result{font-variant-numeric:tabular-nums}
.map{grid-area:map}.evidence{grid-area:facts}.populations{grid-area:rows}
.toolbar,.cell{display:flex;align-items:center;justify-content:space-between;gap:8px}
.overview{border:1px solid #a6bbab;padding:5px 9px;border-radius:5px;color:#1e5946;font-size:13px}
.axes{margin:18px 0 12px;text-align:center}.axes>span{display:block;font-size:13px}
.grid{display:grid;grid-template-columns:minmax(40px,.45fr) repeat(var(--cols),minmax(0,1fr));gap:5px;margin:9px 0}
.tick{display:grid;place-content:center;font:12px ui-monospace,monospace;color:#506358}
.cell{text-decoration:none;color:#17382b;padding:clamp(8px,2vw,22px);min-height:clamp(46px,8vh,75px);border:1px solid #cbdbce;border-radius:5px;font-size:15px}
.cell span{font-variant-numeric:tabular-nums}.shade-0{background:#f1f5ef}.shade-1{background:#d9efdb}.shade-2{background:#b2d9bb}.shade-3{background:#80b499}.shade-4{background:#39765b;color:#fff}
a:focus-visible{outline:3px dashed #532bc0;outline-offset:1px;z-index:1}.cell[aria-current=true]{box-shadow:inset 0 0 0 2px white;outline:2px solid #1b4633}
.legend,.counts{margin-top:5px}.evidence dl{margin-top:10px}.evidence dt{margin-top:13px;color:#526b5c;font-size:12px}.evidence dd{font-size:13px;line-height:1.45;overflow-wrap:anywhere}
.records+.records{margin-top:20px}.records[hidden]+.records{margin-top:0}.records[hidden]{display:none}.scroll{overflow:auto;max-height:350px;margin-top:12px}
table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.4}caption{text-align:left;color:#3b5f4b;font-weight:650;margin-bottom:5px}
th,td{text-align:left;padding:7px 6px;border-bottom:1px solid #dbe4da;overflow-wrap:anywhere}th{background:#eef3ec;position:sticky;top:0}.empty{padding-top:12px}
#announcement{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
@media(max-width:760px){.workspace{grid-template-columns:1fr;grid-template-areas:"map" "rows" "facts"}.grid{grid-template-columns:42px repeat(var(--cols),minmax(0,1fr))}.cell{padding:9px}}
@media print{.workspace{display:block}.card{margin:8px 0;border:0}.scroll{max-height:none;overflow:visible}.records{break-before:auto}.overview{display:none}}
"""
