---
name: chemspace-explorer
description: Open chemical-space maps, inspect the compounds and original assay observations in a region, save a reproducible selection, and reopen or export it through the ChemSpace Copilot server.
---

# ChemSpace Explorer

Use the connected ChemSpace Copilot MCP server. In a resource-capable client,
the bundled illustrative map is available at `cscopilot://examples/explorer-v1`.
Read `cscopilot://examples/explorer-v1/nodes/N7` for the two-stereoisomer region.

For a user's registry and assay files, call `explorer_import_dataset` with
authorized artifact references or the supplied CSV text. Preserve the original
IDs, units and qualifiers. Open the resulting dataset with `explorer_open_map`
and use `explorer_inspect_view` to inspect a region. Show the map reference, the
selection rule, compound and observation counts, and any import exclusions.
Use the returned cursor when the user needs another page.

Save a requested region from an open run map with `explorer_save_selection`.
Pass the user's chosen name, such as `Stereo pair`. Give the user its
complete selection URI, run ID and session ID so another client can resume it.
When given a selection URI, use the same workspace, session and run, then call
`explorer_get_selection` to verify it before reporting. To compare or export,
call `explorer_compare_selections` or `explorer_export_selection`. Link the
original-record CSV and SDF resources returned by the server.
