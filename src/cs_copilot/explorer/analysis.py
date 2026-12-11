"""Attach reproducible, local MedChAImist calculations to a saved Explorer selection."""

from __future__ import annotations

import hashlib

from cs_copilot.workflows.working_set import PROPERTIES_SLOT_PREFIX


def properties_slot(selection_ref: str) -> str:
    return PROPERTIES_SLOT_PREFIX + selection_ref.rsplit("/", 1)[-1]


def _structures(rows: list[dict]) -> list[dict]:
    return [{key: row[key] for key in ("compound_id", "batch_id", "smiles")} for row in rows]


def analyze_properties(run, selection_ref: str) -> dict:
    """Compute properties for the exact original structures and publish one complete result."""
    from cs_copilot.workflows.runtime import _require_mutable_run

    from .artifacts import ExplorerStore
    from .medchaimist import compute_mol_properties
    from .service import _json, _key, _page, _publish, _remember, _saved
    from .viewer import render_view

    store = ExplorerStore(run)
    selection, map_doc, dataset, rows, assays = _saved(store, selection_ref)
    _require_mutable_run(run.refresh(), operation="analyze a saved Explorer selection")
    inputs = _structures(rows)
    if not inputs:
        raise ValueError("Select at least one structure to calculate molecular properties")
    result = compute_mol_properties(inputs)
    if _structures(result["records"]) != inputs:
        raise ValueError("Provider results do not match the selected source records")
    evidence = {
        **result,
        "selection_ref": selection_ref,
        "dataset_ref": map_doc["dataset_ref"],
        "map_ref": selection["map_ref"],
        "membership_sha256": selection["membership_sha256"],
        "input_sha256": hashlib.sha256(_json(inputs)).hexdigest(),
    }
    data_ref = _publish(store, "explorer_molecular_properties", evidence, selection_ref)
    enriched = {**evidence, "property_data_ref": data_ref}
    context = {
        **map_doc,
        "run_id": run.layout.run_id,
        "map_ref": selection["map_ref"],
        "selection_ref": selection_ref,
        "snapshot_sha256": dataset["snapshot_sha256"],
        "derived_observations": dataset.get("derived_observations", {}),
    }
    view_ref = store.put(
        "explorer_property_view",
        render_view(
            context, rows, assays, selected_keys={_key(row) for row in rows}, properties=enriched
        ),
        mime_type="text/html",
        parents=(selection_ref, data_ref),
    )
    links = {"selection_ref": selection_ref, "property_data_ref": data_ref, "view_ref": view_ref}
    analysis_ref = _publish(
        store, "explorer_property_analysis", links, selection_ref, data_ref, view_ref
    )
    return _remember(
        run,
        "analyze_properties",
        {
            **_page(run, selection["map_ref"], map_doc, rows, assays, 0, 25, dataset),
            **links,
            "analysis_ref": analysis_ref,
            "membership_sha256": selection["membership_sha256"],
            "properties": {**enriched, "records": result["records"][:25]},
        },
    )


def analysis_for_selection(store, selection_ref, requested_ref):
    """Find the most recently accepted result, or check an explicitly requested revision."""
    slot = properties_slot(selection_ref)
    latest = store.run.refresh().working_set["current"].get(slot)
    if requested_ref is None or requested_ref == latest:
        return latest
    for event in reversed(store.run.events):
        if event.event_type == "working_set_updated":
            patch = event.payload
        elif (
            event.event_type == "tool_progress" and event.payload.get("stage") == "result_accepted"
        ):
            patch = event.payload.get("working_set_update", {})
        else:
            continue
        if patch.get("current", {}).get(slot) == requested_ref:
            return requested_ref
    raise ValueError("The requested analysis was not accepted for this saved selection")


def read_properties(store, analysis_ref, page, rows, cursor, limit):
    """Verify the result's scientific parents and align the properties to the requested page."""
    from .service import _document, _json

    selection_ref = page["selection_ref"]
    links = _document(store, analysis_ref, "explorer_property_analysis")
    data_ref, view_ref = links["property_data_ref"], links["view_ref"]
    if links["selection_ref"] != selection_ref or store.describe(analysis_ref)["parents"] != [
        selection_ref,
        data_ref,
        view_ref,
    ]:
        raise ValueError("Property analysis belongs to a different selection or lineage")
    data = _document(store, data_ref, "explorer_molecular_properties")
    view = store.describe(view_ref)
    if (
        store.describe(data_ref)["parents"] != [selection_ref]
        or view["kind"] != "explorer_property_view"
        or view["parents"] != [selection_ref, data_ref]
        or any(
            data[key] != page[key]
            for key in ("selection_ref", "dataset_ref", "map_ref", "membership_sha256")
        )
    ):
        raise ValueError("Property data or view differs from the selection lineage")
    inputs = _structures(rows)
    if (
        data["input_sha256"] != hashlib.sha256(_json(inputs)).hexdigest()
        or _structures(data["records"]) != inputs
    ):
        raise ValueError("Property result structure identities differ from the saved selection")
    return {
        "analysis_ref": analysis_ref,
        "property_data_ref": data_ref,
        "view_ref": view_ref,
        "properties": {
            **data,
            "property_data_ref": data_ref,
            "records": data["records"][cursor : cursor + limit],
        },
    }
