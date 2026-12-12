"""Small, transport-neutral host surface for the run-backed Explorer."""

from ..tool_adapter import ToolSpec
from .common import factory

_EXPLORER = factory("cs_copilot.mcp.facades.explorer:ExplorerFacade")
_DEPICTION_HINT = " Set include_depictions=true for up to four structure images on this page."


def _accepted_patch(tool, arguments, result):
    from cs_copilot.explorer.service import working_set_patch

    return working_set_patch(tool.removeprefix("explorer_"), result, arguments.get("name"))


def _continued_dataset_patch(_tool, arguments, result):
    if arguments.get("continue_analysis"):
        from cs_copilot.explorer.service import working_set_patch

        return working_set_patch("import_dataset", result)
    return None


def _verify_continuation_replay(arguments, result):
    from cs_copilot.explorer.handoff import verify_continuation_source

    verify_continuation_source(arguments["handoff_ref"].get_secret_value(), result["source"])


_OPERATIONS = (
    (
        "preview_import",
        "Preview UTF-8 registry/assay attachments, verified current-run artifacts, or the GTM or N7 examples. "
        "Inspect readiness, counts, issues and up to five sample rows per table. "
        "Optionally map canonical fields to source headers in column_mapping.registry or .assays.",
        True,
    ),
    (
        "import_dataset",
        "Use example='gtm-v1' to compare ChEMBL and NCI on one fitted GTM, 'gtm-chembl-v1' or 'gtm-nci-v1' for a single library, or 'explorer-v1' for the illustrative N7 fixture. "
        "Alternatively supply registry_csv and assays_csv "
        "plus optional structures_sdf as UTF-8 attachments or verified current-run artifacts. "
        "Use the same column_mapping and pass a ready preview's preview_sha256 as expected_preview_sha256 "
        "to verify the original files and mapping before saving. Returns dataset_ref.",
        False,
    ),
    (
        "open_map",
        "Open a map for dataset_ref. The gtm-v1 example uses its packaged fit automatically. Supply projection_ref to open a registered native fitted GTM projection.",
        False,
    ),
    (
        "inspect_view",
        "Inspect a page of records on a map. Optionally select by nodes, by compounds or by "
        "region=[corner_node, opposite_corner_node] for an inclusive rectangle." + _DEPICTION_HINT,
        True,
    ),
    (
        "save_selection",
        "Save an immutable selection_ref on this map. Optionally select by nodes, by compounds or by "
        "region=[corner_node, opposite_corner_node] for an inclusive rectangle.",
        False,
    ),
    (
        "get_selection",
        "Reopen a saved selection_ref and page through its source records." + _DEPICTION_HINT,
        True,
    ),
    (
        "compare_selections",
        "Compare two saved selections on the same map in the active run. Returns membership "
        "checksums, shared and distinct compounds, structure records and observations, and "
        "distinct source-compound counts by map node.",
        True,
    ),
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
        summary="Open a user-provided local handoff and page through the shared selection's verified source records."
        + _DEPICTION_HINT,
        group="explorer",
        read_only=True,
        idempotent=True,
        profiles=("explorer", "explorer-readonly"),
    )
    comparison = ToolSpec(
        mcp_name="explorer_compare_handoffs",
        toolkit_factory=_EXPLORER,
        method="compare_handoffs",
        summary="Compare two explicitly shared selections from the same source run and map. "
        "Returns shared and distinct source records, membership checksums, and counts at occupied nodes.",
        group="explorer",
        read_only=True,
        idempotent=True,
        profiles=("explorer", "explorer-readonly"),
    )
    if profile == "explorer-readonly":
        return opened, comparison
    if profile != "explorer":
        raise ValueError("Local handoffs require an Explorer profile.")
    shared = ToolSpec(
        mcp_name="explorer_share_selection",
        toolkit_factory=_EXPLORER,
        method="share_selection",
        summary=(
            "Share one saved selection from the active run. Set include_exports=true to issue "
            "a separate handoff that permits exporting its SDF and CSV into a recipient run."
        ),
        group="explorer",
        write_scope="external",
        risk="medium",
        idempotent=True,
        profiles=("explorer",),
    )
    exported = ToolSpec(
        mcp_name="explorer_export_handoff",
        toolkit_factory=_EXPLORER,
        method="export_handoff",
        summary=(
            "Export the verified SDF and CSV from an export-enabled local selection handoff "
            "into the active run. Read the returned sdf_ref and csv_ref as MCP resources. "
            "When asked to continue analysis, set continue_analysis=true to create a recipient dataset "
            "from the shared records, then pass its dataset_ref to explorer_open_map."
        ),
        group="explorer",
        write_scope="session",
        risk="medium",
        idempotent=True,
        manages_run_artifacts=True,
        working_set_update=_continued_dataset_patch,
        verify_replayed_result=_verify_continuation_replay,
        profiles=("explorer",),
    )
    return shared, opened, comparison, exported
