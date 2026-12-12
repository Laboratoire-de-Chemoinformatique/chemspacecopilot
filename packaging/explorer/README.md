# ChemSpace Explorer

ChemSpace Explorer imports registry and assay CSVs, opens a molecular-weight/logP map, saves selections, and exports original SDF structures and measurements. Run `chemspace-explorer demo --html gtm.html` to explore ChEMBL compounds projected onto a fitted NCI reference GTM. Use `--library chembl` or `--library nci` for a single library on that same map. The bundled ChEMBL 37 sample and its derived data retain the [CC BY-SA 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/). The application runs locally on a CPU using Python 3.12 and requires no model credentials.

From the repository root, run `python -m pip install ./packaging/explorer` in a Python 3.12 virtual environment. To share a wheel, run `uv build packaging/explorer --out-dir dist/explorer` and install the resulting wheel with pip. Then run `chemspace-explorer demo --html map.html` for the interactive example or `chemspace-explorer import --reference` to start a durable run. Use `chemspace-explorer --help` to see the workflow commands and `chemspace-explorer doctor` to inspect your local installation.

The standalone command stores the same artifacts and run ledger as the full ChemSpace Copilot application. Use a common local `CHEMSPACE_WORKSPACE` and session ID to share a run.

To start a new analysis from a selection in a completed local run you own, use `chemspace-explorer continue --selection SOURCE_SELECTION_REF --session-id SOURCE_SESSION --child-run-id followup`. The returned `dataset_ref` is ready for `chemspace-explorer map --session-id SOURCE_SESSION --dataset CHILD_DATASET_REF`. Retry with the same child ID to recover the same dataset. A different source selection needs a fresh child ID.

To compare two saved selections in their source run, use `chemspace-explorer compare --left LEFT_REF --right RIGHT_REF --figure comparison.png`. Both panels use the same map coordinates and scale. The JSON result includes the original compound, batch and observation IDs in each group, with counts for the full group and a bounded sample of IDs.

To see the original structures in a saved selection, run `chemspace-explorer get --selection SELECTION_REF --limit 4 --structures-dir drawings` in its workspace and open `drawings/index.html`. The contact sheet embeds the drawings beside the original assay observations on that page. The directory also contains individual PNGs and their checksum index.

For your own CSVs, run `chemspace-explorer preview --registry registry.csv --assays assays.csv`. The preview shows original headers and which fields Explorer needs. If the names differ, supply a JSON file with the exact column names, for example `{"assays":{"value":"Reported result","unit":"Units"}}`, using `--column-mapping columns.json`. Check the displayed records and qualifiers. Run `chemspace-explorer import` with the same files and mapping and add `--expected-preview-sha256` followed by the checksum from the preview.

## Connect an MCP client

Install the optional server from the checkout with `python -m pip install './packaging/explorer[mcp]'`. For a local wheel, use `python -m pip install './cs_copilot_explorer-0.4.1rc10-py3-none-any.whl[mcp]'`. The extra adds the MCP SDK to the CPU application.

With Codex or Claude Code installed, run `chemspace-explorer setup codex`, `chemspace-explorer setup claude`, or `chemspace-explorer setup codex claude`. To configure another local MCP client, set its stdio command to the absolute path of `chemspace-explorer-mcp`. The default `explorer` profile supports importing, mapping, selecting and exporting. To inspect an existing run, pass `--profile explorer-readonly --session-id SESSION --run-id RUN` and set `CHEMSPACE_WORKSPACE` to its local workspace.

The standalone server defaults to the local CLI’s workspace (`~/.local/share/chemspace-copilot`). Set `CHEMSPACE_WORKSPACE` to select another local workspace. Use the full server for S3-backed runs.

To connect a hosted app to a private read-only run, the operator can configure an HTTPS MCP endpoint and their lab’s OAuth identity provider. Check its public discovery before logging in with `chemspace-explorer check-connection --url RESOURCE_URL --issuer ISSUER_URL --scope SCOPE`. The public endpoint, issuer and required scope come from the deployment.

Both profiles support run-scoped search/fetch and Explorer resources, including the interactive view for compatible MCP Apps hosts. The full `cscopilot-mcp` server also provides catalog workflows, generic specialist prompts, additional scientific toolkits and the Agno team. [Explorer guide](https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/blob/main/docs/getting-started/explorer.md)
