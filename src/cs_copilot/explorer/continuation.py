"""Start an independent dataset from the verified rows of a local saved selection."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path

from cs_copilot.execution.tracing import current_tool_span_id
from cs_copilot.storage import S3
from cs_copilot.workflows import InvalidTransitionError, RunContext, RunStatus

from .artifacts import ExplorerStore
from .handoff import _load_bound_run, _publish_handoff_export, _scoped_handoff_source, _workspace
from .project_pins import _selection_target, _verify_selection_graph
from .registry import REQUIRED_FIELDS, _sdf_records
from .service import (
    _assay_export_mapping,
    _counts,
    _encode_selection_files,
    _import_files,
    _json,
    _key,
    _load_map_inputs,
    _mapped_assay_csv,
    _read_selection,
    _verified_selection_rows,
)


@dataclass(frozen=True, repr=False)
class ContinuationInputs:
    """In-process, selected source bytes and their immutable parent identity."""

    workspace: Path
    _source_json: bytes
    registry_csv: bytes
    assays_csv: bytes
    structures_sdf: bytes | None
    _mapping_json: bytes
    counts: dict
    export_files: dict[str, bytes] | None

    @property
    def source(self) -> dict:
        # A caller may add receipt metadata to its copy before using it in a child.
        return json.loads(self._source_json)

    @property
    def column_mapping(self) -> dict:
        return json.loads(self._mapping_json)


def _verified_inputs(source_run, selection_ref, *, expected=None):
    store = ExplorerStore(source_run)
    selection = _read_selection(store, selection_ref)
    source = _selection_target(
        source_run,
        selection_ref,
        store.describe(selection_ref)["sha256"],
        selection["membership_sha256"],
    )
    if expected is not None and expected != source:
        raise ValueError("Saved selection differs from the authorized continuation source")
    map_ref = selection["map_ref"]
    map_doc, dataset, originals = _load_map_inputs(store, map_ref, verify_sources=True)
    rows, assays, _ = _verified_selection_rows(selection, map_doc, dataset)
    checked = {selection_ref, map_ref, map_doc["dataset_ref"], *dataset["source_refs"].values()}
    if map_doc.get("projection_ref"):
        checked.update((map_doc["projection_ref"], map_doc["model_ref"]))
    if dataset.get("continuation_ref"):
        checked.add(dataset["continuation_ref"])
    _verify_selection_graph(source_run, [selection_ref], verified=checked)

    return source, dataset, originals, rows, assays


def _extract_selection(source_run, selection_ref, *, expected=None, export_files=False):
    source, dataset, originals, rows, assays = _verified_inputs(
        source_run, selection_ref, expected=expected
    )
    # Registry extras are outside the continuation contract. Keep exact identifier
    # and SMILES values under the three canonical names; never reconstruct via SDF.
    table = io.StringIO(newline="")
    writer = csv.DictWriter(
        table, fieldnames=REQUIRED_FIELDS["registry"], extrasaction="ignore", lineterminator="\r\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    source_mapping = _assay_export_mapping(dataset)
    assay_mapping = source_mapping or {k: k for k in REQUIRED_FIELDS["assays"]}
    assay_bytes = _mapped_assay_csv(originals["assays.csv"], assays, assay_mapping)
    original_sdf = originals.get("structures.sdf")
    sdf_bytes = None
    if original_sdf is not None:
        selected = {_key(row) for row in rows}
        # The source snapshot already reconciled each original block and its
        # structure with the registry. Preserve its input order and exact bytes.
        blocks = _sdf_records(original_sdf)
        sdf_bytes = b"".join(block for key, (block, _) in blocks.items() if key in selected)
    files = (
        _encode_selection_files(rows, assays, originals["assays.csv"], original_sdf, source_mapping)
        if export_files
        else None
    )
    return ContinuationInputs(
        _workspace(),
        _json(source),
        table.getvalue().encode("utf-8"),
        assay_bytes,
        sdf_bytes,
        _json({"assays": assay_mapping}),
        _counts(rows, assays),
        files,
    )


def read_completed_selection(source_run: RunContext, selection_ref: str) -> ContinuationInputs:
    """Read one direct owner reference from an explicitly completed local run."""
    _workspace()
    with (
        S3.scoped_session_prefix(f"sessions/{source_run.layout.session_id}"),
        S3.secure_local_reads(),
    ):
        source_run = _load_bound_run(source_run)
        if source_run.run.status is not RunStatus.COMPLETED:
            raise ValueError("Owner continuation requires a completed source run")
        return _extract_selection(source_run, selection_ref)


def _check_recipient(run, source):
    if (run.layout.session_id, run.layout.run_id) == (source["session_id"], source["run_id"]):
        raise ValueError("A continuation requires a separate recipient run")
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"), S3.secure_local_reads():
        bound = _load_bound_run(run)
    owner_source = bound.run.constraints.get("explorer_continuation")
    if owner_source is not None and owner_source != source:
        raise ValueError("This child run is bound to a different source selection")
    return bound


def _activate_dataset_once(run, ref):
    # MCP publishes memory together with result acceptance. Native retries
    # may follow later map/selection operations; never rewind those pointers.
    if current_tool_span_id() is not None:
        return
    update = {"dataset": ref, "map": None, "selection": None}
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        while True:
            revision = run.refresh().working_set["revision"]
            for event in run.events:
                if event.event_type == "working_set_updated":
                    patch = event.payload
                elif (
                    event.event_type == "tool_progress"
                    and event.payload.get("stage") == "result_accepted"
                ):
                    patch = event.payload.get("working_set_update") or {}
                else:
                    continue
                if patch.get("current", {}).get("dataset") == ref:
                    return
            try:
                run.update_working_set(current=update, expected_revision=revision)
                return
            except InvalidTransitionError:
                if run.refresh().working_set["revision"] == revision:
                    raise


def _import_subset(run, prepared):
    result = _import_files(
        run,
        prepared.registry_csv,
        prepared.assays_csv,
        prepared.structures_sdf,
        column_mapping=prepared.column_mapping,
        origin=prepared.source,
    )
    _activate_dataset_once(run, result["dataset_ref"])
    return {
        **result,
        "source": prepared.source,
        "membership_sha256": prepared.source["membership_sha256"],
    }


def import_continuation(child: RunContext, prepared: ContinuationInputs) -> dict:
    """Import a completed selection into the owner's explicitly linked child."""
    if _workspace() != prepared.workspace:
        raise ValueError("This continuation belongs to a different local workspace")
    bound = _check_recipient(child, prepared.source)
    if (
        child.layout.session_id != prepared.source["session_id"]
        or bound.run.constraints.get("explorer_continuation") != prepared.source
    ):
        raise ValueError("This child run is not bound to the supplied source selection")
    return _import_subset(child, prepared)


def _continue_export(recipient_run, handoff_ref):
    with _scoped_handoff_source(handoff_ref, require_exports=True) as (run, target, _):
        prepared = _extract_selection(
            run, target["selection_ref"], expected=target, export_files=True
        )
    _check_recipient(recipient_run, prepared.source)
    exported = _publish_handoff_export(
        recipient_run, prepared.source, prepared.counts, prepared.export_files
    )
    child = _import_subset(recipient_run, prepared)
    return {
        **exported,
        "dataset_ref": child["dataset_ref"],
        "continuation_ref": child["continuation_ref"],
        "snapshot_sha256": child["snapshot_sha256"],
    }
