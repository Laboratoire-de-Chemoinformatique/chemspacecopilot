"""Offline, self-contained view of the verified public GTM example."""

import base64
import io
import json
from importlib.resources import files

from PIL import Image, features
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D


def _structure(row, node):
    mol = Chem.MolFromSmiles(row["smiles"])
    drawer = rdMolDraw2D.MolDraw2DCairo(360, 202)
    drawer.drawOptions().includeMetadata = False
    drawer.drawOptions().padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    data = drawer.GetDrawingText()
    mime = "image/png"
    if features.check("webp"):
        stream = io.BytesIO()
        with Image.open(io.BytesIO(data)) as image:
            image.save(stream, "WEBP", quality=88, method=2)
        data = stream.getvalue()
        mime = "image/webp"
    return {
        "id": row["compound_id"],
        "batch": row["batch_id"],
        "smiles": row["smiles"],
        "node": node,
        "mw": round(Descriptors.MolWt(mol), 2),
        "logp": round(Crippen.MolLogP(mol), 3),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 2),
        "image": f"data:{mime};base64," + base64.b64encode(data).decode("ascii"),
    }


def render_gtm_example(map_doc, compounds, observations, fit):
    """Only the public snapshot is eligible to embed all structures in its map."""
    from cs_copilot.examples.gtm import library_densities

    if map_doc["model_sha256"] != fit["model_sha256"]:
        raise ValueError("Unexpected source or fit for the GTM example")
    nodes = {(p["compound_id"], p["batch_id"]): p["node"] for p in map_doc["points"]}
    data = {
        "grid": map_doc["grid"],
        "layers": library_densities(map_doc["snapshot_sha256"]),
        "observations": observations,
        "fit": fit,
        "method": map_doc["method"],
        "rows": [_structure(r, nodes[(r["compound_id"], r["batch_id"])]) for r in compounds],
    }
    template = files("cs_copilot.explorer").joinpath("gtm.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("{{GTM_DATA}}", payload).encode("utf-8")
