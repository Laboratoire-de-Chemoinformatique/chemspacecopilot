"""Bind Explorer actions to the authorized MCP run and its artifact ledger."""

from __future__ import annotations

import hashlib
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

    def open_handoff(self, handoff_ref: SecretStr, *, cursor: int = 0, limit: int = 100) -> dict:
        from cs_copilot.explorer.handoff import open_handoff

        # The local handle authorizes a single selection. Keep its value out of
        # the generic tool event's argument summary.
        return open_handoff(handoff_ref.get_secret_value(), cursor=cursor, limit=limit)

    def export_handoff(self, handoff_ref: SecretStr, *, agent: Any = None) -> dict:
        from cs_copilot.explorer.handoff import export_handoff

        return _write(agent, export_handoff, handoff_ref.get_secret_value())

    def import_dataset(
        self,
        registry_csv: Attachment | None = None,
        assays_csv: Attachment | None = None,
        structures_sdf: Attachment | None = None,
        *,
        example: Literal["explorer-v1"] | None = None,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.examples.explorer import reference_inputs
        from cs_copilot.explorer import service
        from cs_copilot.explorer.artifacts import ExplorerStore

        if example is not None:
            if example != "explorer-v1":
                raise ValueError("The bundled example is explorer-v1")
            if any(item is not None for item in (registry_csv, assays_csv, structures_sdf)):
                raise ValueError("Choose the bundled example or provide source attachments")
            return _write(agent, service.import_dataset, *reference_inputs())
        if registry_csv is None or assays_csv is None:
            raise ValueError(
                "Supply both registry_csv and assays_csv, or set example to explorer-v1"
            )
        store = ExplorerStore(_run(agent))
        return _write(
            agent,
            service.import_dataset,
            _attachment_bytes(registry_csv, store),
            _attachment_bytes(assays_csv, store),
            _attachment_bytes(structures_sdf, store) if structures_sdf is not None else None,
        )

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
        cursor: int = 0,
        limit: int = 100,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service

        return service.inspect_view(
            _run(agent), map_ref, nodes=nodes, compounds=compounds, cursor=cursor, limit=limit
        )

    def save_selection(
        self,
        map_ref: str,
        *,
        nodes: list[str] | None = None,
        compounds: list[str] | None = None,
        name: str | None = None,
        agent: Any = None,
    ) -> dict:
        from cs_copilot.explorer import service

        return _write(
            agent, service.save_selection, map_ref, nodes=nodes, compounds=compounds, name=name
        )

    def get_selection(
        self, selection_ref: str, *, cursor: int = 0, limit: int = 100, agent: Any = None
    ) -> dict:
        from cs_copilot.explorer import service

        return service.get_selection(_run(agent), selection_ref, cursor=cursor, limit=limit)

    def compare_selections(self, left_ref: str, right_ref: str, *, agent: Any = None) -> dict:
        from cs_copilot.explorer import service

        return service.compare_selections(_run(agent), left_ref, right_ref)

    def export_selection(self, selection_ref: str, *, agent: Any = None) -> dict:
        from cs_copilot.explorer import service

        return _write(agent, service.export_selection, selection_ref)
