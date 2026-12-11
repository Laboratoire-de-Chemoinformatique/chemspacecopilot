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
        "Import registry CSV, assay CSV and optional SDF as UTF-8 attachments or verified current-run artifact references. Returns dataset_ref.",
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
    (
        "get_selection",
        "Reopen a saved selection and page through source records and their latest accepted properties. Supply analysis_ref to pin a specific analysis.",
        True,
    ),
    (
        "analyze_properties",
        "Calculate molecular properties of each original structure in a saved selection using the server's local MedChAImist installation. Returns an analysis_ref and a view_ref.",
        False,
    ),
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
            _accepted_patch
            if name in {"import_dataset", "open_map", "save_selection", "analyze_properties"}
            else None
        ),
    )
    for name, summary, read_only in _OPERATIONS
]
