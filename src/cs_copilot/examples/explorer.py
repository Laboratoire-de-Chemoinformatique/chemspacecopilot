"""Read the packaged Explorer reference without model or scientific dependencies."""

import csv
import hashlib
import io
import json
from importlib.resources import files
from importlib.resources.abc import Traversable

_INPUTS = ("registry.csv", "assays.csv", "structures.sdf")


def reference_inputs() -> tuple[bytes, ...]:
    """Original registry CSV, assay CSV and SDF for the bundled Explorer example."""
    directory = files("cs_copilot.examples").joinpath("explorer_v1")
    return tuple(directory.joinpath(name).read_bytes() for name in _INPUTS)


def _unique_rows(data: bytes, key: str) -> dict[str, dict[str, str]]:
    records = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
        identity = row[key]
        if not identity or identity in records:
            raise ValueError(f"Duplicate {key} or missing value: {identity!r}")
        records[identity] = row
    return records


def inspect_reference(node: str | None = None, *, directory: Traversable | None = None) -> dict:
    """Inspect the bundled projection. Optional source files must match its digests."""
    packaged = files("cs_copilot.examples").joinpath("explorer_v1")
    projection = json.loads(packaged.joinpath("projection.json").read_bytes())
    if directory is None:
        directory = packaged
    inputs = {}
    for name in _INPUTS:
        data = directory.joinpath(name).read_bytes()
        if hashlib.sha256(data).hexdigest() != projection["input_sha256"].get(name):
            raise ValueError(f"Reference projection does not match {name}")
        inputs[name] = data

    compounds = _unique_rows(inputs["registry.csv"], "compound_id")
    observations = _unique_rows(inputs["assays.csv"], "observation_id")
    for row in observations.values():
        source = compounds.get(row["compound_id"])
        if source is None or source["batch_id"] != row["batch_id"]:
            raise ValueError(f"Unknown compound or batch for {row['observation_id']}")

    grid = projection["grid"]
    node_counts = {cell: 0 for grid_row in grid for cell in grid_row}
    if node is not None and node not in node_counts:
        raise ValueError(f"Unknown node {node!r}. Choose one of {', '.join(node_counts)}.")
    assignments = projection["assignments"]
    exclusions = projection["exclusions"]
    if set(assignments) & set(exclusions) or (set(assignments) | set(exclusions)) != set(compounds):
        raise ValueError("Every registry compound needs one assignment or exclusion")
    selected = {}
    for identity, assigned in assignments.items():
        if assigned not in node_counts:
            raise ValueError(f"Unknown projection node {assigned!r} for {identity}")
        node_counts[assigned] += 1
        if node is None or node == assigned:
            selected[identity] = {**compounds[identity], "node": assigned}
    rows = [row for row in observations.values() if row["compound_id"] in selected]
    return {
        "source": projection["source"],
        "input_sha256": projection["input_sha256"],
        "description": projection["description"],
        "node": node,
        "grid": grid,
        "node_compound_counts": node_counts,
        "source_counts": {"compounds": len(compounds), "observations": len(observations)},
        "selection_counts": {"compounds": len(selected), "observations": len(rows)},
        "compounds": list(selected.values()),
        "observations": rows,
        "exclusions": exclusions,
    }
