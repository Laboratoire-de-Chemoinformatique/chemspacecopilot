"""Bind Explorer actions to the authorized MCP run and its artifact ledger."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StrictBool

from cs_copilot.execution.tracing import current_tool_span_id

MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024


class TextAttachment(BaseModel):
    """Original UTF-8 file content, up to 4 MiB."""

    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, Field(max_length=MAX_ATTACHMENT_BYTES)]

    def __str__(self) -> str:
        # Tool-call summaries and idempotency digests use this representation.
        return "attachment-sha256:" + hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class ArtifactAttachment(BaseModel):
    """An already registered artifact in the active run."""

    model_config = ConfigDict(extra="forbid")
    artifact_ref: Annotated[str, Field(max_length=512)]


Attachment = TextAttachment | ArtifactAttachment
PreviewDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", min_length=64, max_length=64)]
Region = Annotated[
    list[str],
    Field(
        min_length=2,
        max_length=2,
        description="Two opposite corner node IDs on this map, inclusive.",
    ),
]


class ColumnMapping(BaseModel):
    """Map canonical field names to the exact source headers in each table."""

    model_config = ConfigDict(extra="forbid", strict=True)
    registry: dict[str, str] = Field(default_factory=dict)
    assays: dict[str, str] = Field(default_factory=dict)

    def __str__(self) -> str:
        # Hash only the table mappings; headers can contain private identifiers.
        encoded = json.dumps(
            self.model_dump(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return "column-mapping-sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _attachment_bytes(source: Attachment, store: Any) -> bytes:
    if isinstance(source, TextAttachment):
        data = source.text.encode("utf-8")
        if len(data) <= MAX_ATTACHMENT_BYTES:
            return data
    elif store.describe(source.artifact_ref)["size_bytes"] <= MAX_ATTACHMENT_BYTES:
        return store.read(source.artifact_ref)
    raise ValueError("Explorer attachments must be at most 4 MiB each")


def _run(agent: Any) -> Any:
    run = getattr(agent, "run_context", None)
    if run is None:
        raise ValueError("Explorer requires an active workflow run")
    return run


def _import_inputs(registry_csv, assays_csv, structures_sdf, example, agent):
    if example is not None:
        from cs_copilot.examples.explorer import reference_inputs
        from cs_copilot.examples.gtm import EXAMPLES, gtm_inputs

        if any(item is not None for item in (registry_csv, assays_csv, structures_sdf)):
            raise ValueError("Choose the bundled example or provide source attachments")

        if example in EXAMPLES:
            return (*gtm_inputs(EXAMPLES[example]), None)
        if example != "explorer-v1":
            raise ValueError("Choose gtm-v1, gtm-chembl-v1, gtm-nci-v1 or explorer-v1")
        return reference_inputs()
    if registry_csv is None or assays_csv is None:
        raise ValueError("Supply registry_csv and assays_csv or choose a bundled example")
    from cs_copilot.explorer.artifacts import ExplorerStore

    store = ExplorerStore(_run(agent))
    return (
        _attachment_bytes(registry_csv, store),
        _attachment_bytes(assays_csv, store),
        _attachment_bytes(structures_sdf, store) if structures_sdf is not None else None,
    )


def _write(agent: Any, operation: Any, *args: Any, **kwargs: Any) -> dict:
    from cs_copilot.explorer.artifacts import explorer_registration

    with explorer_registration(
        tool_name=f"explorer_{operation.__name__}",
        task_id=agent.session_state.get("active_task_id"),
        span_id=current_tool_span_id(),
    ):
        return operation(_run(agent), *args, **kwargs)


class ExplorerFacade:
    def share_selection(
        self, selection_ref: str, *, include_exports: StrictBool = False, agent: Any = None
    ) -> dict:
        from cs_copilot.explorer.handoff import share_selection

        return share_selection(_run(agent), selection_ref, include_exports=include_exports)

    def open_handoff(
        self,
        handoff_ref: SecretStr,
        *,
        cursor: int = 0,
        limit: int = 100,
        include_depictions: StrictBool = False,
    ) -> dict:
        from cs_copilot.explorer.handoff import open_handoff

        # The local handle authorizes a single selection. Keep its value out of
        # the generic tool event's argument summary.
        return open_handoff(
            handoff_ref.get_secret_value(),
            cursor=cursor,
            limit=limit,
            include_depictions=include_depictions,
        )

    def compare_handoffs(self, left_handoff_ref: SecretStr, right_handoff_ref: SecretStr) -> dict:
        from cs_copilot.explorer.handoff import compare_local_handoffs

        return compare_local_handoffs(
            left_handoff_ref.get_secret_value(), right_handoff_ref.get_secret_value()
        )

    def export_handoff(
        self, handoff_ref: SecretStr, *, continue_analysis: StrictBool = False, agent: Any = None
    ) -> dict:
        from cs_copilot.explorer.handoff import export_handoff

        return _write(
            agent,
            export_handoff,
            handoff_ref.get_secret_value(),
            continue_analysis=continue_analysis,
        )

    def preview_import(
        self,
        registry_csv: Attachment | None = None,
        assays_csv: Attachment | None = None,
        structures_sdf: Attachment | None = None,
        *,
        example: Literal["gtm-v1", "gtm-chembl-v1", "gtm-nci-v1", "explorer-v1"] | None = None,
        column_mapping: ColumnMapping | None = None,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer.registry import preview_import

        return preview_import(
            *_import_inputs(registry_csv, assays_csv, structures_sdf, example, agent),
            column_mapping=column_mapping.model_dump() if column_mapping is not None else None,
        )

    def import_dataset(
        self,
        registry_csv: Attachment | None = None,
        assays_csv: Attachment | None = None,
        structures_sdf: Attachment | None = None,
        *,
        example: Literal["gtm-v1", "gtm-chembl-v1", "gtm-nci-v1", "explorer-v1"] | None = None,
        column_mapping: ColumnMapping | None = None,
        expected_preview_sha256: PreviewDigest | None = None,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service
        from cs_copilot.explorer.registry import ImportValidationError

        inputs = _import_inputs(registry_csv, assays_csv, structures_sdf, example, agent)
        try:
            return _write(
                agent,
                service.import_dataset,
                *inputs,
                column_mapping=column_mapping.model_dump() if column_mapping is not None else None,
                expected_preview_sha256=expected_preview_sha256,
            )
        except ImportValidationError:
            # Failed calls record their error in the run ledger. Return row-specific
            # diagnostics via the preview payload, where only its keys are audited.
            raise ValueError(
                "The inputs could not be imported. Use explorer_preview_import to inspect the validation issues."
            ) from None

    def open_map(
        self, dataset_ref: str, projection_ref: str | None = None, *, agent: Any = None
    ) -> dict:
        from cs_copilot.explorer import service

        return _write(agent, service.open_map, dataset_ref, projection_ref=projection_ref)

    def inspect_view(
        self,
        map_ref: str,
        *,
        nodes: list[str] | None = None,
        compounds: list[str] | None = None,
        region: Region | None = None,
        cursor: int = 0,
        limit: int = 100,
        include_depictions: StrictBool = False,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service

        return service.inspect_view(
            _run(agent),
            map_ref,
            nodes=nodes,
            compounds=compounds,
            region=region,
            cursor=cursor,
            limit=limit,
            include_depictions=include_depictions,
        )

    def save_selection(
        self,
        map_ref: str,
        *,
        nodes: list[str] | None = None,
        compounds: list[str] | None = None,
        region: Region | None = None,
        name: str | None = None,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service

        return _write(
            agent,
            service.save_selection,
            map_ref,
            nodes=nodes,
            compounds=compounds,
            region=region,
            name=name,
        )

    def get_selection(
        self,
        selection_ref: str,
        *,
        cursor: int = 0,
        limit: int = 100,
        include_depictions: StrictBool = False,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service

        return service.get_selection(
            _run(agent),
            selection_ref,
            cursor=cursor,
            limit=limit,
            include_depictions=include_depictions,
        )

    def compare_selections(self, left_ref: str, right_ref: str, *, agent: Any = None) -> dict:
        from cs_copilot.explorer import service

        return service.compare_selections(_run(agent), left_ref, right_ref)

    def export_selection(self, selection_ref: str, *, agent: Any = None) -> dict:
        from cs_copilot.explorer import service

        return _write(agent, service.export_selection, selection_ref)
