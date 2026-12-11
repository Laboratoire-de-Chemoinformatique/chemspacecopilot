"""Publish fitted GTM assignments for original records without loading models in the Explorer."""

from __future__ import annotations

import io
import math
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

from cs_copilot.explorer.artifacts import ExplorerStore

from . import gtm_operations as gtm


def morgan_profile() -> dict:
    """Encoder and preparation identity applied by the normal GTM fit to raw SMILES."""
    return {
        "schema_version": 1,
        "descriptor_type": "morgan",
        "descriptor_column": "morgan_fingerprint",
        "fingerprint": "Morgan count",
        "radius": 2,
        "n_features": 1024,
        "standardization": "chemspace-standardize/v1",
        "remove_stereochemistry": True,
        "rdkit_version": rdBase.rdkitVersion,
    }


def _validate_fitted_model(model):
    profile = morgan_profile()
    if getattr(model, "chemspace_descriptor_profile", None) != profile:
        raise ValueError(
            "Unknown or incompatible fitted descriptor profile. Use a server-fitted "
            "GTM trained from SMILES with Morgan count fingerprints and matching RDKit."
        )
    if model.weights is None or model.weights.shape[-1] != profile["n_features"]:
        raise ValueError("Fitted GTM feature dimensions differ from the verified Morgan profile")
    side = math.isqrt(model.num_nodes)
    if model.n_components != 2 or side**2 != model.num_nodes or not 1 <= side <= 128:
        raise ValueError(
            "Expected a square two-dimensional fitted GTM grid with at most 128 nodes per axis"
        )
    # PCA initialization rescales the latent extents. The published axes are native
    # one-based grid indices; require a complete ascending Cartesian lattice in that order.
    actual = model.nodes.detach().cpu().numpy()
    if (
        model.topology != "square"
        or actual.shape != (model.num_nodes, 2)
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Expected a finite two-dimensional square GTM lattice")
    x_axis, y_axis = (np.unique(actual[:, dimension]) for dimension in (0, 1))
    if len(x_axis) != side or len(y_axis) != side:
        raise ValueError("Fitted GTM node coordinates do not span the declared square grid")
    expected = np.array([(x, y) for x in x_axis for y in y_axis])
    if not np.array_equal(actual, expected):
        raise ValueError("Fitted GTM node coordinates differ from the declared axis ordering")
    return side


def _assignment_statistics(responses, rows, num_nodes):
    matrix = np.asarray(responses)
    if matrix.shape != (len(rows), num_nodes):
        raise ValueError("Fitted GTM response dimensions differ from the source rows or grid")
    if (
        not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or not np.allclose(matrix.sum(axis=1), 1, rtol=1e-6, atol=1e-8)
    ):
        raise ValueError(
            "Fitted GTM responsibilities must be finite nonnegative probabilities summing to one"
        )
    # The validated grid indexes columns in ascending native node ID. np.argmax
    # returns the first exact maximum without rounding weights or applying a tolerance.
    node_ids = matrix.argmax(axis=1) + 1
    assignments = [
        {"compound_id": compound_id, "batch_id": batch_id, "node_id": int(node)}
        for (compound_id, batch_id), node in zip(rows, node_ids, strict=True)
    ]
    return assignments, matrix.sum(axis=0, dtype=np.float64)


def _calculate_projection(dataset, model, dataset_ref, model_ref, model_sha256):
    side = _validate_fitted_model(model)
    exclusions = list(dataset["exclusions"])
    excluded = {(row["compound_id"], row["batch_id"]) for row in exclusions}
    rows = [r for r in dataset["compounds"] if (r["compound_id"], r["batch_id"]) not in excluded]
    density = np.zeros(model.num_nodes, dtype=np.float64)
    assignments = []
    for offset in range(0, len(rows), 256):
        # Select original identifiers and SMILES explicitly; a user-supplied descriptor
        # column in the registry cannot substitute for the model's declared encoder.
        frame = pd.DataFrame(
            rows[offset : offset + 256], columns=["compound_id", "batch_id", "smiles"]
        )
        prepared = gtm._prepare_gtm_training_data(
            frame,
            "smiles",
            dataset_identifier=dataset_ref,
            descriptor_type="morgan",
            allow_empty=True,
        )
        identities = list(
            prepared.df[["compound_id", "batch_id"]].itertuples(index=False, name=None)
        )
        retained = set(identities)
        for row in frame.itertuples(index=False):
            if (row.compound_id, row.batch_id) not in retained:
                exclusions.append(
                    {
                        "compound_id": row.compound_id,
                        "batch_id": row.batch_id,
                        "reason": "gtm_standardization_failed",
                    }
                )
        if identities:
            if prepared.X.shape != (len(identities), morgan_profile()["n_features"]):
                raise ValueError("Computed descriptors do not match the fitted Morgan dimensions")
            with torch.no_grad():
                responses, _ = model.project(torch.from_numpy(prepared.X).to(torch.double))
            batch, mass = _assignment_statistics(
                responses.detach().cpu().numpy(), identities, model.num_nodes
            )
            assignments.extend(batch)
            density += mass
    return {
        "schema_version": 1,
        "dataset_ref": dataset_ref,
        "source_snapshot_sha256": dataset["snapshot_sha256"],
        "model_ref": model_ref,
        "model_sha256": model_sha256,
        "method": {
            "name": "fitted-gtm/v1",
            "descriptor_type": "morgan",
            "descriptor_column": "morgan_fingerprint",
            "descriptor_profile": morgan_profile(),
            "chemographykit_version": version("chemographykit"),
            "assignment_rule": "max_responsibility_lowest_node_id",
            "origin": "lower-left",
            "x": "GTM grid x",
            "y": "GTM grid y",
        },
        "nodes": [
            {
                "node_id": index + 1,
                "x": index // side + 1,
                "y": index % side + 1,
                "density": float(mass),
            }
            for index, mass in enumerate(density)
        ],
        "assignments": assignments,
        "exclusions": exclusions,
    }


def project_registered_dataset(run, dataset_ref: str, model_ref: str, *, agent) -> dict:
    """Read only verified run-local inputs and publish the data-only, source-linked projection."""
    from cs_copilot.explorer.projection import (
        publish_projection,
        trusted_model_record,
        verified_dataset,
    )

    if run.run.workflow_contract.get("tasks"):
        task = run.run.tasks.get(agent.session_state.get("active_task_id"))
        if task is None or task.status.value != "running":
            raise ValueError("Fitted GTM projection requires an active catalog task")
        allowed_ids = set(task.input_artifact_ids) | {
            r.artifact_id for r in run.run.artifacts.values() if r.producer_task_id == task.task_id
        }
        if any(ref.rsplit("/", 1)[-1] not in allowed_ids for ref in (dataset_ref, model_ref)):
            raise ValueError(
                "Dataset and model must be registered inputs or outputs of the active task"
            )
    record = trusted_model_record(run, model_ref)
    dataset = verified_dataset(run, dataset_ref)
    # Read and verify the *exact* immutable bytes decoded by the existing trusted
    # GTM loader, including on backends where a path might have been replaced.
    model = gtm._load_trusted_gtm_stream(io.BytesIO(ExplorerStore(run).read(model_ref)))
    doc = _calculate_projection(dataset, model, dataset_ref, model_ref, record.sha256)
    ref = publish_projection(run, dataset_ref, model_ref, doc)
    return {
        "projection_ref": ref,
        "dataset_ref": dataset_ref,
        "model_ref": model_ref,
        "structure_records_projected": len(doc["assignments"]),
        "structure_records_excluded": len(doc["exclusions"]),
        "node_count": len(doc["nodes"]),
    }
