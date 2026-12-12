"""Explorer operations shared by native Python, command line and MCP clients."""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
from bisect import bisect_right
from importlib.resources import files

from cs_copilot.workflows import RunContext

from .artifacts import ExplorerStore
from .measurements import derived_measurements
from .registry import REQUIRED_FIELDS, export_structures, prepare_import
from .viewer import _intervals, render_view

_MAX_INLINE_MAP_CELLS = 256


def _json(data: dict) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _publish(store, kind, doc, *parents):
    return store.put(
        kind,
        _json({"schema_version": 1, **doc}),
        mime_type="application/json",
        parents=tuple(parents),
    )


def _document(store, ref, kind, *, parent_fields=()):
    info = store.describe(ref)
    if info["kind"] != kind:
        raise ValueError(f"Expected a {kind} artifact")
    doc = json.loads(store.read(ref))
    if doc.get("schema_version") != 1:
        raise ValueError(f"Unsupported {kind} schema")
    if parent_fields and [doc[k] for k in parent_fields if k in doc] != info["parents"]:
        raise ValueError(f"{kind} parents differ from its immutable inputs")
    return doc


def _scope(run):
    return {"run_id": run.layout.run_id, "session_id": run.layout.session_id}


def working_set_patch(operation: str, result: dict, name: str | None = None) -> dict:
    """Return the run-memory update shared by local and MCP result acceptance."""
    current = {"dataset": result["dataset_ref"], "map": None, "selection": None}
    if operation in {"open_map", "save_selection"}:
        current["map"] = result["map_ref"]
    if operation == "save_selection":
        current["selection"] = result["selection_ref"]
    if operation not in {"import_dataset", "open_map", "save_selection"}:
        raise ValueError(f"Unsupported Explorer working-set update: {operation}")
    patch = {"version": 1, "scope": "run", "current": current}
    if name is not None:
        patch["aliases"] = {name: [result["selection_ref"]]}
    return patch


def _remember(run, operation, result):
    # MCP publishes these pointers only with the accepted tool result.
    from cs_copilot.execution.tracing import current_tool_span_id

    if current_tool_span_id() is None:
        patch = working_set_patch(operation, result, result.get("name"))
        run.update_working_set(current=patch["current"], aliases=patch.get("aliases"))
    return result


def _mapping_provenance(preview):
    mapping = preview["effective_mapping"]
    if any(field != header for table in mapping.values() for field, header in table.items()):
        return {"column_mapping": mapping, "preview_sha256": preview["preview_sha256"]}
    return {}


def _dataset_snapshot(hashes, column_mapping, continuation_ref=None):
    # Existing snapshots commit to the original file hashes alone. When their
    # interpretation changes, commit to the versioned mapping as well.
    identity = (
        {"schema_version": 1, "source_sha256": hashes, "column_mapping": column_mapping}
        if column_mapping
        else hashes
    )
    if continuation_ref is not None:
        identity = {"subset": identity, "continuation_ref": continuation_ref}
    return hashlib.sha256(_json(identity)).hexdigest()


def check_preview_digest(actual_sha256: str, expected_sha256: str | None) -> None:
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            "The preview SHA-256 differs from these input files or column mapping. Preview the import again."
        )


def import_dataset(
    run: RunContext,
    registry_csv: bytes,
    assays_csv: bytes,
    structures_sdf: bytes | None = None,
    *,
    column_mapping: dict | None = None,
    expected_preview_sha256: str | None = None,
) -> dict:
    """Validate the reviewed source records and mapping before publishing any artifacts."""
    result = _import_files(
        run,
        registry_csv,
        assays_csv,
        structures_sdf,
        column_mapping=column_mapping,
        expected_preview_sha256=expected_preview_sha256,
    )
    return _remember(run, "import_dataset", result)


def _import_files(
    run,
    registry_csv,
    assays_csv,
    structures_sdf,
    *,
    column_mapping,
    expected_preview_sha256=None,
    origin=None,
):
    records, preview = prepare_import(
        registry_csv, assays_csv, structures_sdf, column_mapping=column_mapping
    )
    check_preview_digest(preview["preview_sha256"], expected_preview_sha256)
    provenance = _mapping_provenance(preview)
    inputs = {"registry.csv": (registry_csv, "text/csv"), "assays.csv": (assays_csv, "text/csv")}
    if structures_sdf is not None:
        inputs["structures.sdf"] = (structures_sdf, "chemical/x-mdl-sdfile")
    store = ExplorerStore(run)
    refs = {
        name: store.put("explorer_source", data, mime_type=mime)
        for name, (data, mime) in inputs.items()
    }
    hashes = {name: hashlib.sha256(data).hexdigest() for name, (data, _) in inputs.items()}
    counts = _counts(records["compounds"], records["observations"])
    lineage = {}
    parents = list(refs.values())
    if origin is not None:
        lineage["derived_from"] = {**origin, "counts": counts}
        lineage["continuation_ref"] = _publish(
            store,
            "explorer_continuation",
            {
                "source": origin,
                "counts": counts,
                "source_sha256": hashes,
                "registry_fields": ["compound_id", "batch_id", "smiles"],
                "preview_sha256": preview["preview_sha256"],
            },
        )
        parents.append(lineage["continuation_ref"])
    snapshot = _dataset_snapshot(
        hashes, provenance.get("column_mapping"), lineage.get("continuation_ref")
    )
    doc = {
        **lineage,
        **records,
        **provenance,
        "source_refs": refs,
        "source_sha256": hashes,
        "snapshot_sha256": snapshot,
        "derived_observations": derived_measurements(records["observations"]),
    }
    ref = _publish(store, "explorer_dataset", doc, *parents)
    return {
        **_scope(run),
        **lineage,
        "dataset_ref": ref,
        "effective_mapping": preview["effective_mapping"],
        "preview_sha256": preview["preview_sha256"],
        "snapshot_sha256": snapshot,
        "counts": counts,
        "excluded_records": len(records["exclusions"]),
        "exclusions": records["exclusions"][:100],
    }


def _counts(compounds, observations):
    return {
        "source_compounds": len({r["compound_id"] for r in compounds}),
        "structure_records": len(compounds),
        "assay_observations": len(observations),
    }


def _key(row):
    return row["compound_id"], row["batch_id"]


def _registered_source_refs(store, dataset_ref, dataset):
    refs = dataset.get("source_refs")
    names = ["registry.csv", "assays.csv"]
    if isinstance(refs, dict) and "structures.sdf" in refs:
        names.append("structures.sdf")
    if not isinstance(refs, dict) or set(refs) != set(names):
        raise ValueError("Unexpected original dataset source files")
    parents = [refs[name] for name in names]
    if "continuation_ref" in dataset:
        parents.append(dataset["continuation_ref"])
    if store.describe(dataset_ref)["parents"] != parents:
        raise ValueError("Original dataset files differ from the registered parents")
    return {name: refs[name] for name in names}


def _load_dataset(store, dataset_ref, *, verify_sources=False):
    """Reconcile mapped and fitted interpretations; return the exact source bytes checked."""
    dataset = _document(store, dataset_ref, "explorer_dataset")
    continued = "continuation_ref" in dataset
    if continued != ("derived_from" in dataset):
        raise ValueError("Incomplete continued dataset lineage")
    if not verify_sources and "column_mapping" not in dataset and not continued:
        return dataset, None
    originals = {}
    hashes = {}
    for name, ref in _registered_source_refs(store, dataset_ref, dataset).items():
        info = store.describe(ref)
        if info["kind"] != "explorer_source":
            raise ValueError("Expected an original Explorer source file")
        originals[name] = store.read(ref)  # Verifies bytes against the registered digest.
        hashes[name] = info["sha256"]
    mapping = dataset.get("column_mapping")
    snapshot = _dataset_snapshot(hashes, mapping, dataset.get("continuation_ref"))
    if dataset.get("source_sha256") != hashes or dataset.get("snapshot_sha256") != snapshot:
        raise ValueError("Original dataset checksums disagree with the snapshot")
    records, preview = prepare_import(
        originals["registry.csv"],
        originals["assays.csv"],
        originals.get("structures.sdf"),
        column_mapping=mapping,
    )
    provenance = _mapping_provenance(preview)
    if any(dataset.get(key) != provenance.get(key) for key in ("column_mapping", "preview_sha256")):
        raise ValueError(
            "The stored column mapping or preview digest differs from the source interpretation"
        )
    if any(dataset.get(name) != rows for name, rows in records.items()):
        raise ValueError("Dataset rows disagree with the original source records")
    if continued:
        anchor = dataset["continuation_ref"]
        receipt = _document(store, anchor, "explorer_continuation")
        counts = _counts(records["compounds"], records["observations"])
        if (
            store.describe(anchor)["parents"]
            or dataset["derived_from"] != {**receipt["source"], "counts": counts}
            or receipt["counts"] != counts
            or receipt["source_sha256"] != hashes
            or receipt["preview_sha256"] != preview["preview_sha256"]
            or receipt["registry_fields"] != ["compound_id", "batch_id", "smiles"]
        ):
            raise ValueError("Continued dataset disagrees with its registered source provenance")
    return dataset, originals


def _lineage(dataset):
    return {k: dataset[k] for k in ("derived_from", "continuation_ref") if k in dataset}


def _make_projection(dataset):
    from rdkit import Chem, rdBase
    from rdkit.Chem import Crippen, Descriptors

    reference = json.loads(
        files("cs_copilot.examples").joinpath("explorer_v1", "projection.json").read_bytes()
    )
    grid = reference["grid"]
    fixture = (
        "column_mapping" not in dataset
        and "continuation_ref" not in dataset
        and dataset["source_sha256"] == reference["input_sha256"]
    )
    method = (
        {"name": "illustrative-reference/v1", "description": reference["description"]}
        if fixture
        else {
            "name": "rdkit-descriptor-grid/v1",
            "rdkit_version": rdBase.rdkitVersion,
            "x": "molecular weight (Da)",
            "x_edges": [200, 400],
            "y": "Crippen logP",
            "y_edges": [1, 3],
            "boundary": "A value equal to an edge enters the higher bin.",
        }
    )
    excluded = {_key(row) for row in dataset["exclusions"]}
    points = []
    for row in dataset["compounds"]:
        if _key(row) in excluded:
            continue
        point = {"compound_id": row["compound_id"], "batch_id": row["batch_id"]}
        if fixture:
            point["node"] = reference["assignments"][row["compound_id"]]
        else:
            mol = Chem.MolFromSmiles(row["smiles"])
            weight, logp = Descriptors.MolWt(mol), Crippen.MolLogP(mol)
            point.update(
                node=grid[bisect_right(method["y_edges"], logp)][
                    bisect_right(method["x_edges"], weight)
                ],
                molecular_weight=weight,
                logp=logp,
            )
        points.append(point)
    return grid, method, points


def _node_counts(grid, points):
    identities = {node: set() for row in grid for node in row}
    for point in points:
        identities[point["node"]].add(point["compound_id"])
    return {node: len(ids) for node, ids in identities.items()}


def open_map(run: RunContext, dataset_ref: str, projection_ref: str | None = None) -> dict:
    """Open a verified native GTM projection, the bundled example, or a fixed descriptor grid."""
    from cs_copilot.examples.gtm import example_projection, example_snapshots, fit_info

    from .figure import map_png
    from .projection import EXAMPLE_KIND, map_geometry, read_projection

    store = ExplorerStore(run)
    parents = (dataset_ref,)
    evidence = {}
    dataset, _ = _load_dataset(store, dataset_ref, verify_sources=projection_ref is not None)
    example = projection_ref is None and dataset["snapshot_sha256"] in example_snapshots()
    if example:
        dataset, _ = _load_dataset(store, dataset_ref, verify_sources=True)
        projection_ref = store.put(
            EXAMPLE_KIND,
            _json(example_projection(dataset, dataset_ref)),
            mime_type="application/json",
            parents=parents,
        )
    if projection_ref is None:
        grid, method, points = _make_projection(dataset)
    else:
        projection = read_projection(run, projection_ref, dataset_ref, dataset)
        grid, method, points, evidence = map_geometry(projection, projection_ref)
        parents += (projection_ref,)
    counts = _node_counts(grid, points)
    figure = store.put(
        "explorer_figure",
        map_png(grid, counts, method),
        mime_type="image/png",
        parents=parents,
    )
    header = {
        **evidence,
        "dataset_ref": dataset_ref,
        "grid": grid,
        "method": method,
        "node_counts": counts,
        "figure_ref": figure,
    }
    map_doc = {**header, "points": points}
    view_context = {
        **map_doc,
        **_lineage(dataset),
        "run_id": run.layout.run_id,
        "snapshot_sha256": dataset["snapshot_sha256"],
        "excluded_records": len(evidence.get("projection_exclusions", dataset["exclusions"])),
        "derived_observations": dataset.get("derived_observations", {}),
    }
    if projection_ref is not None and store.describe(projection_ref)["kind"] == EXAMPLE_KIND:
        from .gtm_view import render_gtm_example

        view = render_gtm_example(
            view_context, dataset["compounds"], dataset["observations"], fit_info()
        )
    else:
        view = render_view(view_context, dataset["compounds"], dataset["observations"])
    header["view_ref"] = store.put(
        "explorer_view",
        view,
        mime_type="text/html",
        parents=(*parents, figure),
    )
    ref = _publish(
        store, "explorer_map", {**header, "points": points}, *parents, figure, header["view_ref"]
    )
    if projection_ref is not None:
        header["excluded_records"] = len(header.pop("projection_exclusions"))
        header["grid_shape"] = [len(grid), len(grid[0])]
        if len(counts) > _MAX_INLINE_MAP_CELLS:
            for key in ("grid", "node_counts", "node_density"):
                header.pop(key)
            header["geometry_in_map_ref"] = True
    return _remember(
        run, "open_map", {**_scope(run), **header, **_lineage(dataset), "map_ref": ref}
    )


def _load_map_inputs(store, map_ref, *, verify_sources=False):
    map_doc = _document(
        store,
        map_ref,
        "explorer_map",
        parent_fields=("dataset_ref", "projection_ref", "figure_ref", "view_ref"),
    )
    dataset_ref = map_doc["dataset_ref"]
    dataset, originals = _load_dataset(
        store, dataset_ref, verify_sources=verify_sources or bool(map_doc.get("projection_ref"))
    )
    if map_doc.get("projection_ref"):
        from .projection import map_geometry, read_projection

        projection = read_projection(store.run, map_doc["projection_ref"], dataset_ref, dataset)
        grid, method, points, evidence = map_geometry(projection, map_doc["projection_ref"])
        expected = dict(
            evidence,
            grid=grid,
            method=method,
            points=points,
            node_counts=_node_counts(grid, points),
        )
        if any(map_doc.get(key) != value for key, value in expected.items()):
            raise ValueError("Fitted map geometry differs from the verified projection")
    elif verify_sources:
        if map_doc["method"]["name"] == "fitted-gtm/v1":
            raise ValueError("A fitted map requires a registered projection")
        expected_keys = {_key(r) for r in dataset["compounds"]} - {
            _key(r) for r in dataset["exclusions"]
        }
        assignments = map_doc["points"]
        if (
            len(assignments) != len(expected_keys)
            or {_key(p) for p in assignments} != expected_keys
        ):
            raise ValueError("Map assignments differ from the original mappable structure records")
    return map_doc, dataset, originals


def _population_rows(map_doc, dataset, *, nodes=None, compounds=None):
    points = map_doc["points"]
    if nodes is not None:
        wanted = set(nodes)
        if unknown := wanted.difference(map_doc["node_counts"]):
            raise ValueError(f"Unknown map nodes: {sorted(unknown)}")
        points = [p for p in points if p["node"] in wanted]
    elif compounds is not None:
        wanted = set(compounds)
        if unknown := wanted.difference(p["compound_id"] for p in points):
            raise ValueError(f"Unknown or excluded compound IDs: {sorted(unknown)}")
        points = [p for p in points if p["compound_id"] in wanted]
    keys = {_key(p) for p in points}
    rows = [r for r in dataset["compounds"] if _key(r) in keys]
    assays = [r for r in dataset["observations"] if _key(r) in keys]
    return rows, assays


def _region_nodes(map_doc, region):
    """Resolve grid positions from the complete registered map, including empty cells."""
    if (
        not isinstance(region, (list, tuple))
        or len(region) != 2
        or not all(isinstance(corner, str) and corner for corner in region)
    ):
        raise ValueError("A region requires exactly two corner node IDs.")
    grid = map_doc.get("grid")
    if (
        not isinstance(grid, list)
        or not grid
        or not isinstance(grid[0], list)
        or not grid[0]
        or any(not isinstance(row, list) or len(row) != len(grid[0]) for row in grid)
    ):
        raise ValueError("A region requires a rectangular map grid.")
    positions = {}
    for y, row in enumerate(grid):
        for x, node in enumerate(row):
            if not isinstance(node, str) or not node or node in positions:
                raise ValueError("A region requires distinct node IDs on the registered grid.")
            positions[node] = (x, y)
    if (
        not isinstance(map_doc.get("node_counts"), dict)
        or positions.keys() != map_doc["node_counts"].keys()
    ):
        raise ValueError("Region grid nodes differ from the registered map nodes.")
    if any(corner not in positions for corner in region):
        raise ValueError("Unknown region corner. Both node IDs must belong to the registered map.")
    (x1, y1), (x2, y2) = (positions[corner] for corner in region)
    west, east = sorted((x1, x2))
    south, north = sorted((y1, y2))
    corners = [grid[south][west], grid[north][east]]
    nodes = sorted(node for row in grid[south : north + 1] for node in row[west : east + 1])
    return nodes, {
        "region": corners,
        "region_bounds": [west, south, east, north],
        "region_corner_nodes": [
            grid[south][west],
            grid[south][east],
            grid[north][west],
            grid[north][east],
        ],
    }


def _load_population(store, map_ref, *, nodes=None, compounds=None, region=None):
    if sum(value is not None for value in (nodes, compounds, region)) > 1:
        raise ValueError("Choose only one selector: nodes, compounds, or region.")
    map_doc, dataset, _ = _load_map_inputs(store, map_ref)
    selector = {}
    region_metadata = {}
    if region is not None:
        node_ids, region_metadata = _region_nodes(map_doc, region)
        selector = {"nodes": node_ids}
    elif nodes is not None:
        selector = {"nodes": sorted(set(nodes))}
    elif compounds is not None:
        selector = {"compounds": sorted(set(compounds))}
    rows, assays = _population_rows(map_doc, dataset, **selector)
    return map_doc, dataset, rows, assays, selector, region_metadata


def _map_axes(map_doc):
    method, grid = map_doc["method"], map_doc["grid"]
    fitted = bool(map_doc.get("projection_ref"))

    def axis(name, fallback, size):
        edges = method.get(f"{name}_edges")
        ticks = (
            _intervals(edges) if edges is not None else [str(i + int(fitted)) for i in range(size)]
        )
        return {"label": method.get(name, fallback), "ticks": ticks}

    return {"x": axis("x", "Grid column", len(grid[0])), "y": axis("y", "Grid row", len(grid))}


def _map_summary(map_doc, rows):
    """Describe the full selection in the source map's lower-left grid coordinates."""
    grid = map_doc.get("grid")
    method = map_doc.get("method") or {}
    fitted = method.get("name") == "fitted-gtm/v1" and bool(map_doc.get("projection_ref"))
    if not grid or not grid[0]:
        return None
    total_cells = sum(map(len, grid))
    if not fitted and (
        total_cells > _MAX_INLINE_MAP_CELLS
        or method.get("name") not in {"illustrative-reference/v1", "rdkit-descriptor-grid/v1"}
    ):
        return None
    totals = map_doc["node_counts"]
    selected = {node: set() for node in totals}
    keys = {_key(row) for row in rows}
    for point in map_doc["points"]:
        if _key(point) in keys:
            selected[point["node"]].add(point["compound_id"])

    large = total_cells > _MAX_INLINE_MAP_CELLS
    cells = [
        {
            "node": node,
            "x": x,
            "y": y,
            "selected_compounds": len(selected[node]),
            "total_compounds": totals[node],
            **({"responsibility_density": map_doc["node_density"][node]} if fitted else {}),
        }
        for y, line in enumerate(grid)
        for x, node in enumerate(line)
        if not large or totals[node] or map_doc["node_density"][node] > 0
    ]
    summary = {
        "method": method["name"],
        "origin": "lower-left",
        "count_unit": "distinct_source_compounds",
        **_map_axes(map_doc),
        "cells": cells,
    }
    if fitted:
        summary.update(
            projection_ref=map_doc["projection_ref"],
            model_ref=map_doc["model_ref"],
            model_sha256=map_doc["model_sha256"],
            grid_shape=[len(grid), len(grid[0])],
        )
    if large:
        cells.sort(key=lambda cell: (not cell["selected_compounds"], not cell["total_compounds"]))
        summary["cells"] = cells[:_MAX_INLINE_MAP_CELLS]
        summary["cell_preview"] = {
            "total_cells": total_cells,
            "returned_cells": len(summary["cells"]),
            "complete": len(summary["cells"]) == total_cells,
            "order": "selected, occupied, then positive-density cells in grid order",
            "all_cells_in": "map_ref",
        }
    return summary


def _page(run, map_ref, map_doc, rows, assays, cursor, limit, dataset):
    if not 1 <= limit <= 500 or cursor < 0 or cursor > max(len(rows), len(assays)):
        raise ValueError("Invalid cursor or limit (limit must be between 1 and 500)")
    end = cursor + limit
    result = {
        **_scope(run),
        **_lineage(dataset),
        "dataset_ref": map_doc["dataset_ref"],
        "map_ref": map_ref,
        "figure_ref": map_doc["figure_ref"],
        "counts": _counts(rows, assays),
        "compounds": rows[cursor:end],
        "observations": assays[cursor:end],
        "measurement_evidence": {
            r["observation_id"]: dataset["derived_observations"][r["observation_id"]]
            for r in assays[cursor:end]
            if r["observation_id"] in dataset.get("derived_observations", {})
        },
        "view_ref": map_doc.get("view_ref"),
        "next_cursor": end if end < max(len(rows), len(assays)) else None,
    }
    summary = _map_summary(map_doc, rows)
    if summary is not None:
        result["map_summary"] = summary
    if "projection_ref" in map_doc:
        result.update(projection_ref=map_doc["projection_ref"], model_ref=map_doc["model_ref"])
    return result


def _verify_registry_smiles(store, dataset_ref, dataset, rows):
    """Check only the candidate page identities against the original canonical registry."""
    registry_ref = _registered_source_refs(store, dataset_ref, dataset)["registry.csv"]
    info = store.describe(registry_ref)
    hashes = dataset["source_sha256"]
    if (
        info["kind"] != "explorer_source"
        or hashes.get("registry.csv") != info["sha256"]
        or _dataset_snapshot(hashes, None) != dataset["snapshot_sha256"]
    ):
        raise ValueError("Original registry differs from the dataset snapshot")
    expected = {_key(row): row["smiles"] for row in rows}
    found = set()
    data = store.read(registry_ref)
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
        for original in csv.DictReader(stream, strict=True):
            identity = _key(original)
            if identity in expected:
                if identity in found or original["smiles"] != expected[identity]:
                    raise ValueError("Selected structure differs from the original registry record")
                found.add(identity)
    if found != expected.keys():
        raise ValueError("Selected structure is missing from the original registry")


def _with_page_depictions(run, page, *, include_depictions, dataset=None):
    """Add images only after the read path has verified and scoped this exact page."""
    if type(include_depictions) is not bool:
        raise ValueError("include_depictions must be a boolean")
    if not include_depictions:
        return page
    from .depiction import MAX_RECORDS, depict_page

    rows = page["compounds"]
    if rows and "projection_ref" not in page:
        store = ExplorerStore(run)
        if dataset is None:
            dataset = _document(store, page["dataset_ref"], "explorer_dataset")
        # Mapped and fitted readers already reconciled the canonical rows with
        # the registered source files while opening the map. Original v1 maps
        # need only the registry here, without parsing unrelated structures.
        if "column_mapping" not in dataset and "continuation_ref" not in dataset:
            _verify_registry_smiles(store, page["dataset_ref"], dataset, rows[:MAX_RECORDS])
    return {**page, "depictions": depict_page(rows)}


def inspect_view(
    run: RunContext,
    map_ref: str,
    *,
    nodes: list[str] | None = None,
    compounds: list[str] | None = None,
    region: list[str] | None = None,
    cursor: int = 0,
    limit: int = 100,
    include_depictions: bool = False,
) -> dict:
    map_doc, dataset, rows, assays, _, region_metadata = _load_population(
        ExplorerStore(run), map_ref, nodes=nodes, compounds=compounds, region=region
    )
    page = {**_page(run, map_ref, map_doc, rows, assays, cursor, limit, dataset), **region_metadata}
    return _with_page_depictions(run, page, include_depictions=include_depictions, dataset=dataset)


def _membership(snapshot, rows, assays):
    return {
        "source_snapshot": snapshot,
        "structure_records": sorted([*_key(r)] for r in rows),
        "observations": sorted(r["observation_id"] for r in assays),
    }


def save_selection(
    run: RunContext,
    map_ref: str,
    *,
    name: str | None = None,
    nodes: list[str] | None = None,
    compounds: list[str] | None = None,
    region: list[str] | None = None,
) -> dict:
    if name is not None and (not name.strip() or len(name.strip()) > 100):
        raise ValueError("A selection name must contain between 1 and 100 characters")
    if name is not None:
        name = name.strip()
    store = ExplorerStore(run)
    map_doc, dataset, rows, assays, selector, region_metadata = _load_population(
        store, map_ref, nodes=nodes, compounds=compounds, region=region
    )
    membership = _membership(dataset["snapshot_sha256"], rows, assays)
    digest = hashlib.sha256(_json(membership)).hexdigest()
    selected_view = {
        **map_doc,
        **_lineage(dataset),
        "map_ref": map_ref,
        "run_id": run.layout.run_id,
        "snapshot_sha256": dataset["snapshot_sha256"],
        "derived_observations": dataset.get("derived_observations", {}),
    }
    view_ref = store.put(
        "explorer_selection_view",
        render_view(
            selected_view,
            dataset["compounds"],
            dataset["observations"],
            selected_keys={_key(row) for row in rows},
            region=region_metadata.get("region"),
            region_bounds=region_metadata.get("region_bounds"),
        ),
        mime_type="text/html",
        parents=(map_ref,),
    )
    ref = _publish(
        store,
        "explorer_selection",
        {
            "map_ref": map_ref,
            "view_ref": view_ref,
            "selector": selector,
            **({"region": region_metadata["region"]} if region_metadata else {}),
            "membership": membership,
            "membership_sha256": digest,
        },
        map_ref,
        view_ref,
    )
    return _remember(
        run,
        "save_selection",
        {
            **_page(run, map_ref, map_doc, rows, assays, 0, 100, dataset),
            **region_metadata,
            "view_ref": view_ref,
            "selection_ref": ref,
            "name": name,
            "membership_sha256": digest,
        },
    )


def _read_selection(store, ref):
    return _document(store, ref, "explorer_selection", parent_fields=("map_ref", "view_ref"))


def _verified_selection_rows(selection, map_doc, dataset):
    selector = selection["selector"]
    if not isinstance(selector, dict) or set(selector) not in (set(), {"nodes"}, {"compounds"}):
        raise ValueError("Invalid saved selection filter")
    for values in selector.values():
        if (
            not isinstance(values, list)
            or not all(isinstance(value, str) for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError("A saved selection filter requires distinct identifiers")
    region_metadata = {}
    if "region" in selection:
        nodes, region_metadata = _region_nodes(map_doc, selection["region"])
        if region_metadata["region"] != selection["region"] or selector != {"nodes": nodes}:
            raise ValueError(
                "Saved region corners differ from the canonical grid region and node selector."
            )
    rows, assays = _population_rows(map_doc, dataset, **selector)
    membership = _membership(dataset["snapshot_sha256"], rows, assays)
    if (
        membership != selection["membership"]
        or hashlib.sha256(_json(membership)).hexdigest() != selection["membership_sha256"]
    ):
        raise ValueError("Saved membership differs from the versioned source records")
    return rows, assays, region_metadata


def _saved(store, ref):
    selection = _read_selection(store, ref)
    map_doc, dataset, originals = _load_map_inputs(store, selection["map_ref"])
    rows, assays, region_metadata = _verified_selection_rows(selection, map_doc, dataset)
    return (selection, map_doc, dataset, rows, assays), originals, region_metadata


def get_selection(
    run: RunContext,
    selection_ref: str,
    *,
    cursor: int = 0,
    limit: int = 100,
    include_depictions: bool = False,
) -> dict:
    (selection, map_doc, dataset, rows, assays), _, region_metadata = _saved(
        ExplorerStore(run), selection_ref
    )
    page = {
        **_page(run, selection["map_ref"], map_doc, rows, assays, cursor, limit, dataset),
        **region_metadata,
        "view_ref": selection.get("view_ref"),
        "selection_ref": selection_ref,
        "membership_sha256": selection["membership_sha256"],
    }
    return _with_page_depictions(run, page, include_depictions=include_depictions, dataset=dataset)


def compare_selections(run: RunContext, left_ref: str, right_ref: str) -> dict:
    """Compare two verified memberships on the same immutable source grid."""
    from .comparison import compare_memberships, selection_label

    store = ExplorerStore(run)
    left = _read_selection(store, left_ref)
    right = _read_selection(store, right_ref) if right_ref != left_ref else left
    if left["map_ref"] != right["map_ref"]:
        raise ValueError("Select a common reference map before comparing memberships")
    map_doc, dataset, _ = _load_map_inputs(store, left["map_ref"], verify_sources=True)
    _verified_selection_rows(left, map_doc, dataset)
    if right_ref != left_ref:
        _verified_selection_rows(right, map_doc, dataset)
    result = compare_memberships(
        map_doc, left["membership"], right["membership"], _MAX_INLINE_MAP_CELLS
    )
    result["comparison_map"].update(_map_axes(map_doc))
    return {
        **_scope(run),
        "dataset_ref": map_doc["dataset_ref"],
        "map_ref": left["map_ref"],
        "left_ref": left_ref,
        "right_ref": right_ref,
        "left_label": selection_label(left["selector"], left.get("region")),
        "right_label": selection_label(right["selector"], right.get("region")),
        "left_membership_sha256": left["membership_sha256"],
        "right_membership_sha256": right["membership_sha256"],
        **result,
    }


def _mapped_assay_csv(data, assays, mapping):
    """Copy the original header and complete selected CSV records, including embedded newlines."""
    text = data.decode("utf-8-sig")
    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, strict=True)
    headers = next(reader)
    id_index = headers.index(mapping["observation_id"])
    canonical = {header: field for field, header in mapping.items()}
    keys = [canonical.get(header, header) for header in headers]
    selected = {row["observation_id"]: row for row in assays}
    start = stream.tell()
    records = [text[:start]]
    for cells in reader:
        end = stream.tell()
        if cells and cells[id_index] in selected:
            expected = selected.pop(cells[id_index])
            if dict(zip(keys, cells, strict=True)) != expected:
                raise ValueError("Mapped assay cells differ from the pinned source observation")
            records.append(text[start:end])
        start = end
    if selected:
        raise ValueError("Selected assay observations are missing from the original source")
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b""
    return bom + "".join(records).encode("utf-8")


def _assay_export_mapping(dataset):
    mapping = dataset.get("column_mapping", {}).get("assays")
    if mapping is None and "continuation_ref" in dataset:
        return {key: key for key in REQUIRED_FIELDS["assays"]}
    return mapping


def _encode_selection_files(rows, assays, assays_csv, structures_sdf, assay_mapping):
    if assay_mapping is not None:
        encoded_csv = _mapped_assay_csv(assays_csv, assays, assay_mapping)
    else:
        header = next(csv.reader(io.StringIO(assays_csv.decode("utf-8-sig"), newline="")))
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(assays)
        encoded_csv = output.getvalue().encode("utf-8")
    return {"csv": encoded_csv, "sdf": export_structures(rows, structures_sdf)}


def _load_selection_export(store, selection_ref):
    records, originals, _ = _saved(store, selection_ref)
    _, _, dataset, rows, assays = records
    if originals is None:
        sources = dataset["source_refs"]
        originals = {
            name: store.read(sources[name])
            for name in ("assays.csv", "structures.sdf")
            if name in sources
        }
    encoded = _encode_selection_files(
        rows,
        assays,
        originals["assays.csv"],
        originals.get("structures.sdf"),
        _assay_export_mapping(dataset),
    )
    return records, encoded


def read_selection_export(run: RunContext, selection_ref: str) -> dict[str, bytes]:
    """Read the saved membership and serialize its CSV and SDF without publishing artifacts."""
    _, encoded = _load_selection_export(ExplorerStore(run), selection_ref)
    return encoded


def export_selection(run: RunContext, selection_ref: str) -> dict:
    store = ExplorerStore(run)
    (selection, map_doc, dataset, rows, assays), encoded = _load_selection_export(
        store, selection_ref
    )
    csv_ref = store.put(
        "explorer_assay_export",
        encoded["csv"],
        mime_type="text/csv",
        parents=(selection_ref,),
    )
    sdf_ref = store.put(
        "explorer_structure_export",
        encoded["sdf"],
        mime_type="chemical/x-mdl-sdfile",
        parents=(selection_ref,),
    )
    excluded_keys = {_key(record) for record in dataset["exclusions"]}
    mapped_keys = {_key(point) for point in map_doc["points"]}
    outside_keys = mapped_keys.difference(_key(record) for record in rows)

    def population_counts(keys):
        return {
            "source_compounds": len({compound_id for compound_id, _ in keys}),
            "structure_records": len(keys),
            "assay_observations": sum(_key(row) in keys for row in dataset["observations"]),
        }

    manifest = {
        "selection_ref": selection_ref,
        "population_accounting": {
            "source_counts": _counts(dataset["compounds"], dataset["observations"]),
            "dataset_exclusions": {
                "counts": population_counts(excluded_keys),
                "dataset_ref": map_doc["dataset_ref"],
                "records_pointer": "/exclusions",
            },
            "mapped_outside_selection": {
                "counts": population_counts(outside_keys),
                "map_ref": selection["map_ref"],
                "selection_ref": selection_ref,
            },
        },
        "map_ref": selection["map_ref"],
        "dataset_ref": map_doc["dataset_ref"],
        "membership_sha256": selection["membership_sha256"],
        "source_sha256": dataset["source_sha256"],
        "sdf_ref": sdf_ref,
        "csv_ref": csv_ref,
        "counts": _counts(rows, assays),
        "output_sha256": {
            "sdf": store.describe(sdf_ref)["sha256"],
            "csv": store.describe(csv_ref)["sha256"],
        },
    }
    if "column_mapping" in dataset:
        manifest.update(
            column_mapping=dataset["column_mapping"], preview_sha256=dataset["preview_sha256"]
        )
    if "projection_ref" in map_doc:
        projection_keys = {_key(row) for row in map_doc["projection_exclusions"]} - excluded_keys
        manifest.update(
            projection_ref=map_doc["projection_ref"],
            model_ref=map_doc["model_ref"],
            model_sha256=map_doc["model_sha256"],
        )
        manifest["population_accounting"]["projection_only_exclusions"] = {
            "counts": population_counts(projection_keys),
            "projection_ref": map_doc["projection_ref"],
            "records_pointer": "/exclusions",
            "scope": "Additional excluded source records with valid registry structures",
        }
    ref = _publish(store, "explorer_export", manifest, selection_ref, csv_ref, sdf_ref)
    return {**_scope(run), **manifest, "manifest_ref": ref}
