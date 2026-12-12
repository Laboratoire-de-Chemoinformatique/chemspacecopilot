"""Fit on NCI and project the ChEMBL EGFR example with the full ChemSpace environment (CPU)."""

import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chemographykit.gtm import GTM
from rdkit import Chem, RDConfig

from cs_copilot.explorer.projection import validate_projection
from cs_copilot.explorer.registry import prepare_import
from cs_copilot.explorer.service import _dataset_snapshot
from cs_copilot.tools.chemography.explorer_projection import _calculate_projection, morgan_profile
from cs_copilot.tools.chemography.gtm_operations import _prepare_gtm_training_data

PARAMETERS = {
    "num_nodes": 25**2,
    "num_basis_functions": 8**2,
    "basis_width": 1.1,
    "reg_coeff": 1.0,
    "max_iter": 80,
    "seed": 42,
    "device": "cpu",
    "standardize": False,
    "pca_scale": True,
    "pca_engine": "torch",
}
SOURCE = "https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50&limit=1000"
SNAPSHOT = Path(__file__).resolve().parents[1] / "src/cs_copilot/examples/gtm_v1"


def nci_records():
    source = Path(RDConfig.RDDataDir) / "NCI/first_5K.smi"
    count = 0
    for line in source.read_text().splitlines():
        smiles, identifier = line.split()
        molecule = Chem.MolFromSmiles(smiles)
        if "." in smiles or molecule is None or not 8 <= molecule.GetNumHeavyAtoms() <= 36:
            continue
        if any(
            a.GetSymbol() not in {"C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
            for a in molecule.GetAtoms()
        ):
            continue
        yield ["NCI-" + identifier, "NCI", smiles]
        count += 1
        if count == 1024:
            return
    raise ValueError("Insufficient NCI records")


def source_tables(pages):
    """Filter two archived ChEMBL 37 activity pages, preserving qualified IC50 values."""
    structures = {}
    observations = io.StringIO()
    rows = csv.writer(observations, lineterminator="\n")
    rows.writerow(
        [
            "observation_id",
            "compound_id",
            "batch_id",
            "assay_id",
            "endpoint",
            "relation",
            "value",
            "unit",
            "document_chembl_id",
            "reported_value",
            "reported_units",
        ]
    )
    for page in pages:
        for record in json.loads(page.read_bytes())["activities"]:
            if not (
                record["target_chembl_id"] == "CHEMBL203"
                and record["target_organism"] == "Homo sapiens"
                and record["assay_type"] == "B"
                and record["bao_label"] == "single protein format"
                and record["assay_variant_mutation"] is None
                and record["standard_flag"] == 1
                and record["standard_relation"] in {"=", ">", "<", ">=", "<="}
                and record["standard_type"] == record["type"] == "IC50"
                and record["standard_units"] == "nM"
                and record["standard_value"] is not None
                and float(record["standard_value"]) > 0
                and not record["data_validity_comment"]
                and not record["potential_duplicate"]
                and record["canonical_smiles"]
            ):
                continue
            identifier = record["molecule_chembl_id"]
            smiles = record["canonical_smiles"]
            if structures.setdefault(identifier, smiles) != smiles:
                raise ValueError(f"Inconsistent structures for {identifier}")
            rows.writerow(
                [
                    record["activity_id"],
                    identifier,
                    "ChEMBL37",
                    record["assay_chembl_id"],
                    record["standard_type"],
                    record["standard_relation"],
                    record["standard_value"],
                    record["standard_units"],
                    record["document_chembl_id"],
                    record["value"],
                    record["units"],
                ]
            )
    stream = io.StringIO()
    rows = csv.writer(stream, lineterminator="\n")
    rows.writerow(["compound_id", "batch_id", "smiles"])
    for identifier, smiles in structures.items():
        rows.writerow([identifier, "ChEMBL37", smiles])
    rows.writerows(nci_records())
    return {
        "registry.csv": stream.getvalue().encode(),
        "assays.csv": observations.getvalue().encode(),
    }


def state_digest(model):
    """Fingerprint the latent nodes, fitted means at those nodes and precision."""
    digest = hashlib.sha256()
    for tensor in (model.nodes, model.phi @ model.weights, model.beta):
        array = torch.as_tensor(tensor).detach().cpu().numpy().astype("<f8")
        digest.update(array.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the four example files.")
    parser.add_argument(
        "--activity-pages",
        type=Path,
        nargs=2,
        help="Original ChEMBL 37 JSON responses at offsets 0 and 1000. Defaults to the bundled CSV snapshot.",
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    inputs = (
        source_tables(args.activity_pages)
        if args.activity_pages
        else {name: (SNAPSHOT / name).read_bytes() for name in ("registry.csv", "assays.csv")}
    )
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    dataset, _ = prepare_import(*inputs.values())
    dataset["snapshot_sha256"] = _dataset_snapshot(hashes, None)
    torch.set_num_threads(1)
    torch.manual_seed(PARAMETERS["seed"])
    np.random.seed(PARAMETERS["seed"])
    prepared = _prepare_gtm_training_data(
        pd.DataFrame(dataset["compounds"]),
        "smiles",
        dataset_identifier="gtm-v1",
        descriptor_type="morgan",
    )
    if len(prepared.df) != len(dataset["compounds"]):
        raise ValueError("Unexpected training exclusions")
    model = GTM(**PARAMETERS)
    training = prepared.X[(prepared.df["batch_id"] == "NCI").to_numpy()]
    if len(training) != 1024:
        raise ValueError("Expected the complete NCI reference library")
    model.fit(torch.from_numpy(training).double())
    model.chemspace_descriptor_profile = morgan_profile()
    digest = state_digest(model)
    ref = "cscopilot://examples/gtm-v1"
    doc = _calculate_projection(dataset, model, ref, "sha256:" + digest, digest)
    validate_projection(doc, dataset, dataset_ref=ref, model_sha256=digest)
    if doc["exclusions"]:
        raise ValueError("Unexpected projection exclusions")
    # Verify every batched source assignment and node mass against one independent full projection.
    responses, _ = model.project(torch.from_numpy(prepared.X).double())
    matrix = responses.detach().cpu().numpy()
    by_id = {(a["compound_id"], a["batch_id"]): a["node_id"] for a in doc["assignments"]}
    expected = [by_id[(row.compound_id, row.batch_id)] for row in prepared.df.itertuples()]
    np.testing.assert_array_equal(matrix.argmax(axis=1) + 1, expected)
    np.testing.assert_allclose(matrix.sum(axis=0), [n["density"] for n in doc["nodes"]], atol=1e-10)
    # Split posterior mass by library without reorienting the fitted lattice.
    layers = {}
    for batch in ("ChEMBL37", "NCI"):
        mask = (prepared.df["batch_id"] == batch).to_numpy()
        layers[batch] = matrix[mask].sum(axis=0).tolist()
    np.testing.assert_allclose(
        np.sum(list(layers.values()), axis=0), matrix.sum(axis=0), atol=1e-10
    )
    projection = (
        json.dumps({"projection": doc, "layers": layers}, sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    ).encode()
    fit = {
        "source": SOURCE,
        "nci_source": "RDKit NCI/first_5K.smi",
        "training": "NCI",
        "projected": "ChEMBL37",
        "training_records": len(training),
        "release": "ChEMBL 37",
        "offsets": [0, 1000],
        "source_sha256": hashes,
        "license": "https://creativecommons.org/licenses/by-sa/3.0/",
        "parameters": PARAMETERS,
        "torch": version("torch"),
        "snapshot_sha256": dataset["snapshot_sha256"],
        "projection_sha256": hashlib.sha256(projection).hexdigest(),
        "model_sha256": digest,
    }
    for name, data in inputs.items():
        (output / name).write_bytes(data)
    (output / "projection.json").write_bytes(projection)
    (output / "fit.json").write_text(
        json.dumps(fit, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(fit)


if __name__ == "__main__":
    main()
