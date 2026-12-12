"""Render an offline contact sheet from the same verified records and PNGs as the download."""

import base64
import hashlib
from html import escape


def _text(value):
    return escape(str(value), quote=True) if value is not None else ""


def _structure_card(row, record, images):
    compound, batch, smiles = row["compound_id"], row["batch_id"], row["smiles"]
    if hashlib.sha256(smiles.encode("utf-8")).hexdigest() != record["source_smiles_sha256"]:
        raise ValueError("The drawing metadata differs from the original SMILES")
    title = f'<h2>{_text(compound)}</h2><p class="batch">Batch {_text(batch)}</p>'
    if "unavailable" in record:
        drawing = f'<p class="missing">{_text(record["unavailable"])}</p>'
    else:
        png = images[record["filename"]]
        if hashlib.sha256(png).hexdigest() != record["sha256"]:
            raise ValueError("The drawing differs from its reported PNG checksum")
        payload = base64.b64encode(png).decode("ascii")
        drawing = (
            f'<img width="320" height="220" src="data:image/png;base64,{payload}" '
            f'alt="2D structure of {_text(compound)}, batch {_text(batch)}">'
        )
    return (
        f'<article>{title}{drawing}<p class="smiles"><span>Source SMILES</span>'
        f"<code>{_text(smiles)}</code></p></article>"
    )


def _assay_table(observations):
    if not observations:
        return "<p>No assay observations on this page.</p>"
    headings = ("Observation", "Compound", "Batch", "Assay", "Endpoint", "Original result")
    header = "".join(f'<th scope="col">{heading}</th>' for heading in headings)
    body = []
    for row in observations:
        measurement = " ".join(
            str(row[k]) for k in ("relation", "value", "unit") if row.get(k) not in ("", None)
        )
        cells = [
            row[k] for k in ("observation_id", "compound_id", "batch_id", "assay_id", "endpoint")
        ]
        cells.append(measurement)
        body.append("<tr>" + "".join(f"<td>{_text(v)}</td>" for v in cells) + "</tr>")
    return (
        '<div class="scroll"><table><caption>Original assay observations on this page</caption>'
        f'<thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def render_structure_report(page, records, images) -> bytes:
    """Embed the verified PNGs, source SMILES and original observations on this page."""
    rows = {(r["compound_id"], r["batch_id"]): r for r in page["compounds"]}
    cards = "".join(
        _structure_card(rows[(rec["compound_id"], rec["batch_id"])], rec, images) for rec in records
    )
    if not records:
        cards = "<p>No structure records on this page.</p>"
    area = page.get("region")
    context = f'<p class="scope">Region {_text(area[0])} to {_text(area[1])}</p>' if area else ""
    drawn = sum("filename" in rec for rec in records)
    # Only these source references belong in the portable document. A share link may be private.
    source = "".join(
        f"<dt>{label}</dt><dd>{_text(page[key])}</dd>"
        for key, label in (
            ("run_id", "Run"),
            ("dataset_ref", "Dataset"),
            ("map_ref", "Map"),
            ("selection_ref", "Saved selection"),
            ("membership_sha256", "Membership SHA-256"),
        )
        if page.get(key)
    )
    if renderer := page.get("depictions", {}).get("renderer"):
        source += f"<dt>Drawing software</dt><dd>{_text(renderer['name'])} {_text(renderer['version'])}</dd>"
    count_label = "structure record" if len(rows) == 1 else "structure records"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Structure drawings · ChemSpace Explorer</title><style>{_STYLE}</style></head>
<body><main><header><p class="brand">ChemSpace Explorer</p><h1>Structure drawings</h1>{context}
<p>Drawings available for {drawn} of {len(rows)} {count_label} on this page.</p></header>
<section class="cards" aria-label="Molecular structure drawings">{cards}</section>
<section class="assays">{_assay_table(page["observations"])}</section>
<details><summary>Source references</summary><dl>{source}</dl></details>
</main></body></html>""".encode("utf-8")


_STYLE = """
:root{font:16px/1.5 "Inter","Segoe UI",sans-serif;color:#183b39;background:#f5f7f5}
*{box-sizing:border-box}body{margin:0}main{max-width:1080px;margin:auto;padding:24px clamp(16px,4vw,48px) 48px}
header{border-bottom:1px solid #aac0b9;padding-bottom:18px}.brand{font-weight:700;color:#326659}
h1,h2,p{margin:0}h1{font-size:clamp(30px,4.5vw,46px);letter-spacing:-.045em;line-height:1.15;margin:.4em 0 .2em}
.scope{font-weight:650}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:16px;margin:20px 0}
article,.assays{background:white;border:1px solid #c9d8d1;border-radius:8px;padding:18px;min-width:0}article h2{font-size:24px;overflow-wrap:anywhere}
.batch,.smiles span{color:#53675d}.batch{font-size:14px}.smiles span{display:block;font-weight:600;font-size:12px}
img{display:block;max-width:100%;height:auto;margin:0 auto 12px}.smiles{border-top:1px solid #dde5df;padding-top:10px}
code,dd,td{overflow-wrap:anywhere}.missing{padding:24px 0;color:#694b28}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
caption{text-align:left;font-size:18px;font-weight:650;margin-bottom:12px}td,th{text-align:left;padding:8px;border-bottom:1px solid #dbe4df}
th{white-space:nowrap;background:#edf3ef}td:last-child{white-space:nowrap;font-variant-numeric:tabular-nums}
details{margin-top:20px}summary{cursor:pointer;font-weight:600}dt{font-size:13px;color:#53675d}dd{margin:0 0 8px;font-size:14px}
@media print{body{background:#fff}main{max-width:none;padding:0}article{break-inside:avoid}.scroll{overflow:visible}}
"""
