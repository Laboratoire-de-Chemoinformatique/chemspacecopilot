"""Set differences and node occupancy for verified selections on a shared grid."""

from collections import defaultdict
from heapq import nsmallest
from itertools import chain, islice


def selection_label(selector, region=None):
    """Describe an immutable filter, retaining only complete, printable identifiers."""
    if not selector:
        return "All mapped records"
    if region is not None:
        start, end = region
        if any(len(node) > 24 or not node.isprintable() for node in region):
            return f"Rectangular region ({len(selector['nodes'])} nodes)"
        return f"Region {start}" if start == end else f"Region {start} to {end}"
    field = next(iter(selector))
    ids = selector[field]
    noun = "node" if field == "nodes" else "compound"
    if not ids:
        return f"No {noun}s selected"
    count = len(ids)
    plural = noun if count == 1 else f"{noun}s"
    if any(len(item) > 24 or not item.isprintable() or "," in item for item in ids):
        return f"{count} {plural} selected (IDs omitted)"
    label = f"{plural.capitalize()} {', '.join(ids[:3])}"
    return f"{label} (+{count - 3} more)" if count > 3 else label


def _difference(left, right):
    return {
        name: {"count": len(ids), "preview": nsmallest(100, ids)}
        for name, ids in (
            ("both", left & right),
            ("left_only", left - right),
            ("right_only", right - left),
        )
    }


def _node_populations(map_doc, left_records, right_records):
    grid = map_doc["grid"]
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Expected a rectangular comparison grid")
    rows, columns = len(grid), len(grid[0])
    total_cells = rows * columns
    nodes = {node for row in grid for node in row}
    if len(nodes) != total_cells or nodes != set(map_doc["node_counts"]):
        raise ValueError("Comparison grid does not match the registered map nodes")

    population, left, right = defaultdict(set), defaultdict(set), defaultdict(set)
    for point in map_doc["points"]:
        compound, node = point["compound_id"], point["node"]
        if node not in nodes:
            raise ValueError("Structure assigned outside the comparison grid")
        record = (compound, point["batch_id"])
        population[node].add(compound)
        if record in left_records:
            left[node].add(compound)
        if record in right_records:
            right[node].add(compound)

    if any(
        len(population.get(node, ())) != count for node, count in map_doc["node_counts"].items()
    ):
        raise ValueError("Map occupancy differs from the assigned source compounds")
    return population, left, right


def _comparison_map(map_doc, left_records, right_records, limit):
    population, left, right = _node_populations(map_doc, left_records, right_records)
    grid = map_doc["grid"]
    rows, columns = len(grid), len(grid[0])
    total_cells = rows * columns
    # Keep the scale and group sizes exact over the whole grid. Only the
    # displayed cells are bounded. Preserve grid order within each priority.
    selected, other_occupied, empty = [], [], []
    scale_max = 0
    for y, row in enumerate(grid):
        for x, node in enumerate(row):
            left_ids, right_ids = left.get(node, frozenset()), right.get(node, frozenset())
            total = len(population.get(node, ()))
            scale_max = max(scale_max, len(left_ids), len(right_ids))
            group = selected
            if total_cells > limit and not (left_ids or right_ids):
                group = other_occupied if total else empty
            if len(group) < limit:
                group.append(
                    {
                        "node": node,
                        "x": x,
                        "y": y,
                        "left_compounds": len(left_ids),
                        "right_compounds": len(right_ids),
                        "both_compounds": len(left_ids & right_ids),
                        "total_compounds": total,
                    }
                )
    cells = list(islice(chain(selected, other_occupied, empty), limit))
    summary = {
        "method": map_doc["method"]["name"],
        "origin": "lower-left",
        "grid_shape": [rows, columns],
        "count_unit": "distinct_source_compounds",
        "scale_max": scale_max,
        "cells": cells,
        "cell_preview": {
            "total_cells": total_cells,
            "returned_cells": len(cells),
            "complete": len(cells) == total_cells,
        },
    }
    if "projection_ref" in map_doc:
        for field in ("projection_ref", "model_ref", "model_sha256"):
            summary[field] = map_doc[field]
    return summary


def _membership_partitions(left, right):
    left_records = set(map(tuple, left["structure_records"]))
    right_records = set(map(tuple, right["structure_records"]))
    groups = {
        "source_compounds": _difference(
            {c for c, _ in left_records}, {c for c, _ in right_records}
        ),
        "structure_records": _difference(left_records, right_records),
        "observations": _difference(set(left["observations"]), set(right["observations"])),
    }
    return groups, left_records, right_records


def compare_memberships(map_doc, left, right, cell_limit):
    groups, left_records, right_records = _membership_partitions(left, right)
    groups["comparison_map"] = _comparison_map(map_doc, left_records, right_records, cell_limit)
    return groups


def compare_shared_memberships(map_doc, left, right, node_limit):
    """Return only union-occupied nodes and IDs belonging to the two verified memberships."""
    groups, left_records, right_records = _membership_partitions(left, right)
    _, left_nodes, right_nodes = _node_populations(map_doc, left_records, right_records)
    authorized = left_nodes.keys() | right_nodes.keys()
    nodes = []
    scale_max = 0
    for node in chain.from_iterable(map_doc["grid"]):
        if node not in authorized:
            continue
        a, b = left_nodes.get(node, frozenset()), right_nodes.get(node, frozenset())
        scale_max = max(scale_max, len(a), len(b))
        if len(nodes) < node_limit:
            both = len(a & b)
            nodes.append(
                {
                    "node": node,
                    "left_compounds": len(a),
                    "right_compounds": len(b),
                    "both_compounds": both,
                    "union_compounds": len(a) + len(b) - both,
                }
            )
    groups["selection_nodes"] = {
        "count_unit": "distinct_source_compounds",
        "total_nodes": len(authorized),
        "returned_nodes": len(nodes),
        "complete": len(nodes) == len(authorized),
        "scale_max": scale_max,
        "nodes": nodes,
    }
    return groups
