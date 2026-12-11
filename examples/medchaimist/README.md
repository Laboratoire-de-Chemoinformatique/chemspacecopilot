# Use MedChAImist from ChemSpace Explorer

Select a region in ChemSpace Explorer, calculate its molecular properties with the installed MedChAImist CLI, and reopen the results in Explorer. ChemSpace owns the map, selected compounds, assay observations and derived results. This workflow uses the stock `medchaimist --json tool mol_properties` command and works without a model key, running web service or MedChAImist session configuration. [MedChAImist CLI](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/README.md#L314-L333)

## Install the provider

Install ChemSpace as described in the [Explorer guide](../../docs/getting-started/explorer.md). An existing MedChAImist executable can be used directly. To install the verified 0.5.3 release in its own environment:

```sh
gh release download v0.5.3 --repo AxelRolov/MedChAImist --pattern 'medchaimist-0.5.3-py3-none-any.whl'
uv tool install ./medchaimist-0.5.3-py3-none-any.whl
```

ChemSpace uses `medchaimist` from the local PATH. Set `CHEMSPACE_MEDCHAIMIST` to the absolute path of the installed executable if it lives in a separate environment. The release wheel’s SHA-256 is `5262f9654de65a16f6c81af8057a54a9c0e2c574ae7207671f9086b7a4b21cea`. [MedChAImist 0.5.3 release](https://github.com/AxelRolov/MedChAImist/releases/tag/v0.5.3)

## Calculate properties for a saved selection

The example uses the standalone CPU command. With the full application, use `cscopilot demo` and `cscopilot explorer analyze` or `get`.

```sh
export CHEMSPACE_WORKSPACE="$PWD/chemspace-workspace"
export SESSION_ID=explorer
chemspace-explorer demo --node N7 --html original.html --json > selection.json
selection_ref=$(python -c 'import json; print(json.load(open("selection.json"))["selection_ref"])')
chemspace-explorer analyze --selection "$selection_ref" --html properties.html > analysis.json
```

Open `properties.html` in a browser. The structure table joins MedChAImist’s properties to the **original compound ID, batch ID and isomeric SMILES**. N7 contains opposite stereoisomers A/A1 and B/B1. Both have a calculated molecular weight of about 90.1 Da and logP of −0.55. Their three original observations include the measured bound `< 10 nM`.

Use `chemspace-explorer get --selection "$selection_ref"` to reopen the latest accepted result. Reading a saved result works with ChemSpace alone. For an exact earlier calculation, add `--analysis` with the `analysis_ref` returned by that calculation. The saved result records the provider version, operation, input digest and source membership. Each call analyzes up to 100 original structure records; larger selections can be narrowed in Explorer.

Claude Code and Codex can call `explorer_analyze_properties` through the ChemSpace plugin. Ask “Calculate MedChAImist molecular properties for this saved selection and show each compound and batch alongside its observed assay values.” Configure the provider on the machine that runs the ChemSpace MCP server.

## Optional export to the MedChAImist workbench

For a chemist who also wants to open the selection in MedChAImist itself, install MedChAImist with its `mcp` extra and follow the steps below. This export uses MedChAImist’s native loader. [Tested host source](https://github.com/AxelRolov/MedChAImist/tree/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3)

### Connect an existing selection

Use a ChemSpace installation with its MCP extra and a MedChAImist installation with its MCP extra. The two applications can use separate Python environments. Use the workspace path, session ID, run ID and `selection_ref` from the local ChemSpace run. For a first example, import the bundled registry, map it and save node N7. Substitute the references printed by each command.

```sh
export CHEMSPACE_WORKSPACE="$PWD/chemspace-workspace"
export SESSION_ID=lab
export USE_S3=false
cscopilot explorer import --reference
cscopilot explorer map --dataset DATASET_REF
cscopilot explorer save --map MAP_REF --node N7 --name "Stereo pair"
```

From the ChemSpace checkout, print the server definition. Use the absolute path of the ChemSpace executable if its environment is separate.

```sh
python examples/medchaimist/selection.py config \
  --workspace "$CHEMSPACE_WORKSPACE" --session-id lab --run-id RUN_ID \
  --command /absolute/path/to/cscopilot-mcp
```

Add the printed `chemspace-explorer` entry to MedChAImist’s existing `mcp_servers.json` under its XDG data directory (usually `~/.local/share/medchaimist/`), or supply the printed JSON object as `MCP_SERVERS_JSON` to the MedChAImist process. The example pins the local workspace, session and run and selects the three read-only Explorer tools. The MedChAImist backend must be able to execute ChemSpace and read that same workspace. [MedChAImist configuration format](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/mcp/config.py)

Start MedChAImist with this configuration. In **Settings → MCP servers**, check that `chemspace-explorer` connects. In Plan-Execute, ask “Use explorer_get_selection on SELECTION_REF and list each compound’s original isomeric SMILES, batch ID and the reported qualifier for each observation.” The pinned host code also accepts `agents: ["chemist"]` for its chemist specialist. [Host tool assignment](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/registry.py#L642-L658)

### Open the saved region in the workbench

From the ChemSpace checkout, run the import with the **MedChAImist interpreter** and the MCP configuration above. Use the same operating-system user and XDG data directory as the MedChAImist application.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py show SELECTION_REF
```

Open MedChAImist, choose the new **ChemSpace selection import** session in the sidebar, and open **Artifacts**. Each import creates a new local session and prints its title and thread ID. The import itself requires no model call. A fresh MedChAImist workbench asks you to configure a model at first launch.

The scatter plot has one point per original map cell. Hover over N7 in the example to see **2 of 2** distinct source compounds selected. N3 shows **0 of 1**. Point positions are grid indices. The original map method and bin labels accompany the plotted cells. The source tables retain the original batch IDs, isomeric structures and measurement qualifiers. The provenance table identifies the dataset, map, selection and membership checksum.

For large selections the plot counts cover the entire selection. Each native table previews up to 50 records and shows how many records it represents. Use the returned cursor with the `read` command for additional rows, or export the full CSV and SDF. If a saved map cannot supply grid coordinates, the workbench keeps the source tables and marks the plot unavailable.

The import uses the native MCP loader, session store and plot/table format of the installed MedChAImist. The ordinary MCP tool response in a chat remains available as text. [Host MCP response adapter](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/mcp/adapter.py#L62-L90) · [Host scatter renderer](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/frontend/src/components/artifacts/Plot.tsx#L89-L131)

For a portable view to open outside the workbench, run the following in ChemSpace and open `selection.html` in a browser.

```sh
cscopilot explorer get --workspace "$CHEMSPACE_WORKSPACE" --session-id lab \
  --run-id RUN_ID --selection SELECTION_REF --html selection.html
```

### Verify the workbench handoff without a model

Run the following with the **MedChAImist Python interpreter** and the same configuration. It calls the host’s registered tool directly. For larger selections, use the returned `next_cursor` with `--cursor` to request the next page.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py read SELECTION_REF --limit 3
```

For the bundled N7 selection, expect compounds A/A1 and B/B1 with opposite stereochemistry, observations r01 (`= 10 nM`), r02 (`< 10 nM`) and r03 (`= 20 nM`), and the same `membership_sha256` printed by ChemSpace. For file exchange, use `cscopilot explorer export --selection SELECTION_REF --output-dir NEW_DIRECTORY` and attach `structures.sdf` and `observations.csv` using the MedChAImist composer. Its SDF reader extracts the SD properties and isomeric SMILES. [Host file reader](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/datasets.py#L104-L133)

Run the native regression from the ChemSpace development environment.

```sh
MEDCHAIMIST_PYTHON=/path/to/medchaimist/python \
  python -m pytest -q tests/integration/test_medchaimist_handoff.py
```

To test the installed Codex plugin as the producer, use a Codex CLI with plugin
and app-server support. The test installs the local marketplace into a temporary
Codex profile, saves N7 through the plugin, and reopens it in MedChAImist. It
uses a loopback provider with no credentials or model turns. On Linux, set
`CHEMSPACE_TEST_BWRAP=1` to additionally disable host networking with bubblewrap.

```sh
CHEMSPACE_TEST_CODEX=codex MEDCHAIMIST_PYTHON=/path/to/medchaimist/python \
  python -m pytest -q -rs tests/integration/test_codex_medchaimist.py
```

## Verified application boundary

The cloud check used MedChAImist main at `d0ac9eee` (package version 0.5.3).
Its own MCP tool loader reopened a selection created by the installed Codex
plugin and returned the same membership digest. Its workspace upload and
dataset readers also reopened the generated SDF and assay CSV. The two
structures retained their opposite stereochemistry and custom SD properties.
The three observations retained their original IDs, values, qualifiers and units.

The same three host checks passed against the released 0.5.3 wheel. The compatibility workflow checks both that pinned source revision and the current `main` of AxelRolov/MedChAImist, logging the exact revision used by each job.

The headless Chromium check opens the released workbench, verifies the nine plotted cells, structure and assay rows, and membership checksum, then repeats after a server restart. A new profile normally requires model discovery to enter the workbench. The test supplies a loopback model catalog and verifies that it receives only discovery requests. Activate the full ChemSpace MCP environment, install Chromium and run the following from the checkout. The screenshot path is optional.

```sh
MEDCHAIMIST_UI_PYTHON=/path/to/installed/medchaimist/python \
  CHEMSPACE_BROWSER_SCREENSHOT="$PWD/medchaimist.png" \
  uv run --no-sync --with playwright --with pytest python -m pytest -q tests/integration/test_medchaimist_browser.py
```
