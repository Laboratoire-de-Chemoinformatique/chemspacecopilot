---
name: chemspace-explorer
description: Open chemical-space maps, inspect the compounds and original assay observations in a region, save a reproducible selection, and reopen or export it through the ChemSpace Copilot server.
---

# ChemSpace Explorer

Use the connected ChemSpace Copilot MCP server. In a resource-capable client,
the bundled illustrative map is available at `cscopilot://examples/explorer-v1`.
Read `cscopilot://examples/explorer-v1/nodes/N7` for the two-stereoisomer region.
To save or share that region from a fresh chat, call `explorer_import_dataset`
with `{"example": "explorer-v1"}`, then pass its `dataset_ref` to
`explorer_open_map`. This imports the packaged registry, assays and SDF into
the current run. Save node `N7` from the returned `map_ref`.

For a user's registry and assay files, call `explorer_import_dataset` with
authorized artifact references or the supplied CSV text. Preserve the original
IDs, units and qualifiers. Open the resulting dataset with `explorer_open_map`
and use `explorer_inspect_view` to inspect a region. Show the map reference, the
selection rule, compound and observation counts, and any import exclusions.
Use the returned cursor when the user needs another page.

Save a requested region from an open run map with `explorer_save_selection`.
Pass the user's chosen name, such as `Stereo pair`. To compare or export saved
selections in their source run, use `explorer_compare_selections` or
`explorer_export_selection`. Link the original-record CSV and SDF returned
by the server.

When the user asks to share a selection with another local client, call
`explorer_share_selection` in the source client with its `selection_ref`.
Give the user the complete `handoff_ref` from the result to paste into the
destination client. Both clients must use the same OS account and local
ChemSpace workspace.

When given a `cscopilot://handoffs/…` link in the destination client, pass
it as `handoff_ref` to `explorer_open_handoff`. Report the returned source
selection URI, counts and requested records. Use its cursor for further
pages. This opens the selection for inspection within the current session.

When the optional handoff tools are unavailable, give the user the complete
saved selection URI, session ID and run ID. Open a client on the same
workspace with those source IDs, then pass the URI as `selection_ref` to
`explorer_get_selection`.
