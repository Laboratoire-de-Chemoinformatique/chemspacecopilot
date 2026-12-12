"""Render small, in-memory structure images from one verified page of original records."""

import base64
import hashlib

from rdkit import rdBase

from .registry import _read_smiles

MAX_RECORDS = 4
WIDTH, HEIGHT = 320, 220
MAX_PNG_BYTES = 48 * 1024
_MAX_SMILES_BYTES = 4096
_MAX_ATOMS, _MAX_BONDS = 128, 192


def _draw_png(molecule):
    from rdkit.Chem import rdCIPLabeler, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    # Generate a fresh 2-D layout from the parsed structure. Honor assigned
    # stereochemistry without inferring new stereocenters from coordinates.
    rdDepictor.Compute2DCoords(molecule, forceRDKit=True, clearConfs=True)
    rdCIPLabeler.AssignCIPLabels(molecule, maxRecursiveIterations=100_000)
    drawer = rdMolDraw2D.MolDraw2DCairo(WIDTH, HEIGHT)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().includeMetadata = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _depict(row):
    smiles = row["smiles"]
    source = smiles.encode("utf-8")
    identity = {
        "compound_id": row["compound_id"],
        "batch_id": row["batch_id"],
        "source_smiles_sha256": hashlib.sha256(source).hexdigest(),
    }
    if len(source) > _MAX_SMILES_BYTES:
        return {**identity, "unavailable": "Registry SMILES exceeds the 4096-byte drawing limit."}
    try:
        molecule = _read_smiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return {**identity, "unavailable": "Invalid or empty registry SMILES."}
        if molecule.GetNumAtoms() > _MAX_ATOMS or molecule.GetNumBonds() > _MAX_BONDS:
            return {
                **identity,
                "unavailable": "Structure exceeds the 128-atom or 192-bond drawing limit.",
            }
        png = _draw_png(molecule)
    except (ImportError, AttributeError, RuntimeError, ValueError, OverflowError):
        return {**identity, "unavailable": "RDKit could not draw this structure."}
    if len(png) > MAX_PNG_BYTES:
        return {**identity, "unavailable": "Image exceeds the 48 KiB drawing limit."}
    return {
        **identity,
        "mime_type": "image/png",
        "width": WIDTH,
        "height": HEIGHT,
        "sha256": hashlib.sha256(png).hexdigest(),
        "data": base64.b64encode(png).decode("ascii"),
    }


def depict_page(rows: list[dict]) -> dict:
    """Attempt at most four original rows, in the page's existing order."""
    return {
        "renderer": {"name": "RDKit", "version": rdBase.rdkitVersion},
        "page_structure_count": len(rows),
        "records": [_depict(row) for row in rows[:MAX_RECORDS]],
    }
