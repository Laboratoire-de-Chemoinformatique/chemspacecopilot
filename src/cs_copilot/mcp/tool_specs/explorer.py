"""Small, transport-neutral host surface for the run-backed Explorer."""

from ..tool_adapter import ToolSpec
from .common import factory

_EXPLORER = factory("cs_copilot.mcp.facades.explorer:ExplorerFacade")


def _accepted_patch(tool, arguments, result):
    from cs_copilot.explorer.service import working_set_patch

    return working_set_patch(tool.removeprefix("explorer_"), result, arguments.get("name"))


_OPERATIONS = (
    (
        "import_dataset",
        "Import the bundled example with example='explorer-v1', or supply registry_csv and assays_csv "
        "plus optional structures_sdf as UTF-8 attachments or verified current-run artifacts. Returns dataset_ref.",
        False,
    ),
    (
        "open_map",
        "Build or reuse a map for dataset_ref. Supply projection_ref to open a registered native fitted GTM projection.",
        False,
    ),
    (
        "inspect_view",
        "Inspect a page of records on a map, optionally selecting nodes or compounds.",
        True,
    ),
    (
        "save_selection",
        "Save the selected nodes or compounds as an immutable selection_ref.",
        False,
    ),
    ("get_selection", "Reopen a saved selection_ref and page through its source records.", True),
    ("compare_selections", "Compare two saved selections from the current run.", True),
    (
        "export_selection",
        "Export a saved selection into verified, downloadable run artifacts.",
        False,
    ),
)

SPECS = [
    ToolSpec(
        mcp_name=f"explorer_{name}",
        toolkit_factory=_EXPLORER,
        method=name,
        summary=summary,
        read_only=read_only,
        idempotent=True,
        write_scope="none" if read_only else "session",
        manages_run_artifacts=not read_only,
        working_set_update=(
            _accepted_patch if name in {"import_dataset", "open_map", "save_selection"} else None
        ),
    )
    for name, summary, read_only in _OPERATIONS
]


def local_handoff_specs(profile: str) -> tuple[ToolSpec, ...]:
    """Additional per-server tools. They are never part of a static profile."""
    opened = ToolSpec(
        mcp_name="explorer_open_handoff",
        toolkit_factory=_EXPLORER,
        method="open_handoff",
        summary="Open a user-provided local handoff and page through the shared selection's verified source records.",
        group="explorer",
        read_only=True,
        idempotent=True,
        profiles=("explorer", "explorer-readonly"),
    )
    if profile == "explorer-readonly":
        return (opened,)
    if profile != "explorer":
        raise ValueError("Local handoffs require an Explorer profile.")
    shared = ToolSpec(
        mcp_name="explorer_share_selection",
        toolkit_factory=_EXPLORER,
        method="share_selection",
        summary="Create or reuse a private local handoff for one saved selection in the active run.",
        group="explorer",
        write_scope="external",
        risk="medium",
        idempotent=True,
        profiles=("explorer",),
    )
    return shared, opened
