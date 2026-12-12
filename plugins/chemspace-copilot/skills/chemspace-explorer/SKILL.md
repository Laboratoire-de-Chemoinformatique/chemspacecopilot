---
name: chemspace-explorer
description: Open chemical-space maps, inspect the compounds and original assay observations in a region, save a reproducible selection, and reopen or export it through the ChemSpace Copilot server.
---

# ChemSpace Explorer

Use the connected ChemSpace Copilot MCP server. For an interactive map example,
call `explorer_import_dataset` with `{"example": "gtm-v1"}` and pass its
`dataset_ref` to `explorer_open_map`. This projects 897 ChEMBL EGFR compounds
onto a GTM fitted on 1,024 NCI structures. Inspect or save node N6 for examples
from both libraries. Keep the sources separate and preserve assay qualifiers.
The map's `view_ref` identifies the offline HTML. For a single library, import
`gtm-chembl-v1` or `gtm-nci-v1` on the same GTM.

For the small synthetic N7 assay fixture in a resource-capable client,
the bundled illustrative map is available at `cscopilot://examples/explorer-v1`.
Read `cscopilot://examples/explorer-v1/nodes/N7` for the two-stereoisomer region.
To save or share that region from a fresh chat, call `explorer_import_dataset`
with `{"example": "explorer-v1"}`, then pass its `dataset_ref` to
`explorer_open_map`. This imports the packaged registry, assays and SDF into
the current run. Save node `N7` from the returned `map_ref`.

For a user's registry and assay files, use the supplied CSV text or authorized
artifact references. When asked to preview them, call `explorer_preview_import`
with both files and any supplied SDF. For nonstandard column names,
`column_mapping` maps canonical fields to exact source headers separately
under `registry` and `assays`. Use the user's mapping or confirm ambiguous
headers. Preserve source IDs, relations and units.

Show `issues`, the effective mapping, sample records, counts and exclusions.
If the user requested review before import, wait for confirmation. When
importing the reviewed data, call `explorer_import_dataset` with the same
files and mapping and pass the returned `preview_sha256` as
`expected_preview_sha256`. If they differ, preview the changed input again.
Open the resulting dataset with `explorer_open_map` and inspect a region with
`explorer_inspect_view`. Show the map reference, selection rule, compound and
observation counts, and exclusions. Use the cursor for further pages.

When the user asks to see a chemical structure, call `explorer_get_selection`,
`explorer_inspect_view` or an authorized `explorer_open_handoff` with
`include_depictions: true` and the same reference, filters and cursor.
Display the returned PNG images with their compound and batch IDs. The
first four structure records on the page are eligible for drawings. Use a
page limit of four to browse further structures. If a drawing is unavailable,
show its original SMILES and the reported reason.

For a rectangle on the map, pass the two named opposite corners together as
`region` on `explorer_inspect_view`. For example, `{"region": ["N3", "N7"]}`
on the bundled map includes N3, N4, N6 and N7. Use the same `map_ref` and
`region` for every page. When the user asks to keep that area, pass both to
`explorer_save_selection` and give the user its `selection_ref`. A receiving
client can reopen those original records without reconstructing the rectangle.

Save a requested region from an open run map with `explorer_save_selection`.
Pass the user's chosen name, such as `Stereo pair`. To compare or export saved
selections in their source run, use `explorer_compare_selections` or
`explorer_export_selection`. Link the original-record CSV and SDF returned
by the server.

When the user wants a comparison image in Codex or Claude Code, use the
installed `chemspace-explorer compare` or `cscopilot explorer compare` in
the source session and workspace. Pass both scoped selection URIs from the
same map as `--left` and `--right`, the source `--session-id`, and the
user's new PNG path as `--figure`. Report the returned `downloaded.figure`,
shared compound scale and overlap. Report the number of displayed cells
when the preview is partial. Without a requested file, use
`explorer_compare_selections` for the comparison.

When the user asks to share a selection with another local client, call
`explorer_share_selection` in the source client with its `selection_ref`.
The default link permits inspection. Set `include_exports: true` only
when the user explicitly asks to let the recipient export the files.
Give the user the complete `handoff_ref` from the result to paste into the
destination client and state what it permits. Both clients use the same
OS account and private local ChemSpace workspace.

When given a `cscopilot://handoffs/…` link in the destination client, pass
it as `handoff_ref` to `explorer_open_handoff`. Report the returned source
selection URI, counts and requested records. Use its cursor for further
pages. This opens the selection for inspection within the current session.

When the user provides two local selection handoffs for comparison, call
`explorer_compare_handoffs` with the first link as `left_handoff_ref` and the
second as `right_handoff_ref`. Both selections must come from the same source
run and map. Inspection permission is sufficient. Report shared and distinct
compound IDs, batch records, original observation IDs and the occupied nodes.
Use the returned membership checksums to identify the pair in the result.

When the user asks to export a shared selection, use `explorer_export_handoff`
with its `handoff_ref` in a writable receiving client. Return the resulting
`sdf_ref`, `csv_ref`, `manifest_ref` and receiving session and run IDs.
Use `provenance_ref` to trace the files to the source selection. If the
link only permits inspection, ask the user to obtain a new link with
exports enabled from the source chat. For whole-map comparisons, connect
to the original run using its scoped selection URI.

When the user asks to continue analysis of an export-enabled handoff, set
`continue_analysis: true` on `explorer_export_handoff` in a writable receiving
client. Pass the returned `dataset_ref` to `explorer_open_map`. This map
contains the shared records, so find compounds by their original IDs when
their node positions change. Use `explorer_save_selection` for the narrower
set and `explorer_export_selection` for its files. Give the user the receiving
session and run IDs, the child dataset reference and the `continuation_ref`
that connects it to the saved source. Repeating continuation in the same run
reopens the existing child dataset and preserves a later selection.

When the user asks to save the files to a folder, use the receiving
`manifest_ref` and `session_id` with `chemspace-explorer download` or
`cscopilot explorer download`. Pass `--manifest`, `--session-id`,
`--workspace` and the user's requested `--output-dir` as separate arguments.
If the client cannot read the resources and the CLI is missing from PATH,
read `../../.mcp.json` relative to this skill directory. In a plugin installed
by setup, `mcpServers["chemspace-copilot"]` gives the absolute server command
and its `--default-workspace`. Use the CLI beside that server in the same
Python environment. Use the client's effective workspace if it overrides
the default. A source-checkout manifest can give a bare command and omit
the workspace. In that case use the project's installed CLI and configured
workspace. Report the saved paths after the download succeeds.

When the optional handoff tools are unavailable, give the user the complete
saved selection URI, session ID and run ID. Open a client on the same
workspace with those source IDs, then pass the URI as `selection_ref` to
`explorer_get_selection`.
