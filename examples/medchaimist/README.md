# Call ChemSpace Copilot from MedChAImist

Open **Settings → MCP servers** in MedChAImist and add ChemSpace as a server. MedChAImist's agent chooses tools and displays their responses. ChemSpace owns the maps, selections and original assay records. This uses the stock MedChAImist MCP client and a ChemSpace installation with the MCP extra. Choose the CPU `chemspace-explorer-mcp` server or the full application's `cscopilot-mcp` server. [MedChAImist main](https://github.com/AxelRolov/MedChAImist/tree/main)

A local stdio connection requires no ChemSpace API token. The machine running the MedChAImist backend needs access to the ChemSpace executable and workspace. The host can use its own configured model for chat, or invoke a ChemSpace tool directly as in the examples below.

## Connect to a local Explorer run

Use a ChemSpace installation with its MCP extra and a MedChAImist installation with its MCP extra. The two applications can use separate Python environments. Use the workspace path, session ID, run ID and `selection_ref` from the local ChemSpace run. For a first example, import the bundled registry, map it and save node N7. Substitute the references printed by each command.

```sh
export CHEMSPACE_WORKSPACE="$PWD/chemspace-workspace"
export SESSION_ID=lab
export USE_S3=false
cscopilot explorer import --reference
cscopilot explorer map --dataset DATASET_REF
cscopilot explorer save --map MAP_REF --node N7 --name "Stereo pair"
```

From the ChemSpace checkout, print the server definition. Use the absolute path of the full or CPU ChemSpace server from its installation environment.

```sh
python examples/medchaimist/selection.py config \
  --workspace "$CHEMSPACE_WORKSPACE" --session-id lab --run-id RUN_ID \
  --command /absolute/path/to/cscopilot-mcp
```

Add the printed `chemspace-explorer` entry to MedChAImist’s existing `mcp_servers.json` under its XDG data directory (usually `~/.local/share/medchaimist/`), or supply the printed JSON object as `MCP_SERVERS_JSON` to the MedChAImist process. The example pins the local workspace, session and run and exposes the three read-only Explorer operations plus search and fetch. The MedChAImist backend must be able to execute ChemSpace and read that same workspace. [MedChAImist configuration format](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/mcp/config.py)

Start MedChAImist with this configuration. In **Settings → MCP servers**, check that `chemspace-explorer` connects. In Plan-Execute, ask “Use explorer_get_selection on SELECTION_REF and list each compound’s original isomeric SMILES, batch ID and the reported qualifier for each observation.” The pinned host code also accepts `agents: ["chemist"]` for its chemist specialist. [Host tool assignment](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/registry.py#L642-L658)

## Preview your lab's CSV files

Use a writable `explorer` connection. In MedChAImist ask **“Preview these registry and assay files in ChemSpace. Show me how the columns map, including the measurement qualifier and unit, and wait for me to review the samples.”** If columns are missing, supply the exact source headers. For example, the Explorer field `batch_id` can read from a registry column called `Lot`. Blank cells, leading zeros, and the original unit and qualifier are meaningful.

Try the synthetic [registry CSV](../lab-import/registry.csv), [assay CSV](../lab-import/assays.csv) and [column mapping](../lab-import/columns.json) from the ChemSpace checkout. The preview reads the two tables without registering a dataset.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py preview \
  --registry examples/lab-import/registry.csv --assays examples/lab-import/assays.csv \
  --column-mapping examples/lab-import/columns.json
```

Check the preview. For this example it should show two compound batches and three observations, including `< 10 nM` and `= 0.020 µM`. Then ask **“Import exactly what I reviewed, using the preview checksum.”** With the helper, replace `REVIEWED_DIGEST` below with the returned `preview_sha256`. The receiving server rejects the import if the source files or mapping changed.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py import \
  --registry examples/lab-import/registry.csv --assays examples/lab-import/assays.csv \
  --column-mapping examples/lab-import/columns.json --expected-preview-sha256 REVIEWED_DIGEST
```

The returned dataset reference, session and run identify the imported data. Pin those coordinates in the MedChAImist connection if a later tool starts a new server process. You can then ask for a map or select either compound by its original sample ID.

## Receive local handoff links from Codex or Claude Code

If you want to open links across chats, generate a read-only server entry for the same ChemSpace workspace. Use the path of the server installed on the MedChAImist backend machine, under the same OS account as the sharing client.

```sh
python examples/medchaimist/selection.py config --local-handoffs \
  --workspace /absolute/path/to/chemspace-workspace \
  --command /absolute/path/to/chemspace-explorer-mcp
```

If you installed only the Explorer wheel, you can enter the configuration directly. Replace both example paths with your server executable and your plugin's workspace. Merge this entry into your existing `mcp_servers.json`.

```json
{
  "chemspace-explorer": {
    "transport": "stdio",
    "command": "/absolute/path/to/chemspace-explorer-mcp",
    "args": ["--profile", "explorer-readonly", "--local-handoffs"],
    "env": {"USE_S3": "false", "CHEMSPACE_WORKSPACE": "/absolute/path/to/chemspace-workspace"},
    "agents": ["chemist"]
  }
}
```

Use that entry in MedChAImist's native MCP settings. In Codex or Claude Code ask for a **local handoff link** to a saved selection. In MedChAImist ask **“Open this link using explorer_open_handoff and show the original assay rows.”** The link is enough to read the selection in a fresh chat. For a workbench table of selected map nodes, structures, assays and provenance, pass the same link to `selection.py show` using the MedChAImist interpreter. Pass it to `selection.py read` with `--cursor` and `--limit` to read a particular page.

MedChAImist can also create a link. Add `--local-handoffs` to a writable server entry attached to the source run. Ask the chemist agent to share the saved selection, or run `selection.py share SELECTION_REF` with the MedChAImist interpreter.

### Compare two local handoffs

Use a MedChAImist connection with `--profile explorer-readonly --local-handoffs` on the same machine, OS account and workspace as the publisher. Two ordinary read grants for selections saved on the same source map are sufficient. The receiving connection can start in a fresh session with no source session or run configured.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py compare-handoffs --show
```

Enter the left and right links at the two hidden terminal prompts. This runs `explorer_compare_handoffs` and creates a **ChemSpace shared selection comparison** session in the local history. Its **Artifacts** tab shows distinct compound, compound/batch and assay observation counts, along with shared identifiers and per-node counts. Each node row covers the selected records in that node. **Union** counts distinct compounds in either selection. A compound with batches in two nodes can contribute to both node rows. The workbench shows up to 50 rows per table and gives the full authorized count.

Omit `--show` for JSON. Scripts can supply the two links on standard input, one per line, or pass them as positional arguments. The helper’s saved workbench trace uses private placeholders for the links. It records both source selection references, artifact checksums and membership checksums so the comparison can be checked against its sources.

## Export the original SDF and assay CSV from a link

In Claude Code, Codex or the source MedChAImist chat, ask **“Share this selection and include permission to export its original SDF and CSV.”** The tool issues a separate link with `include_exports=true`. An earlier inspection link keeps its original permissions. With the example helper on a writable connection to the source run, the equivalent command is:

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py share SELECTION_REF --include-exports
```

In the receiving MedChAImist instance, use the local handoff configuration above with `--profile explorer`. The receiving account and private workspace must match the publisher. Ask **“Use explorer_export_handoff on this link and give me the export receipt.”** The receipt identifies the source selection, its membership checksum and the files in the receiving run.

To save and open the files locally, run the helper from the ChemSpace checkout in the MedChAImist environment:

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py export-handoff HANDOFF_LINK --output-dir ./N7
```

MedChAImist's native tool makes the export. Its server process can then exit. The helper uses the matching installed ChemSpace CLI and the returned receiving-run manifest to write `N7/structures.sdf`, `N7/observations.csv`, and `N7/manifest.json`. Use the installed server's executable and an absolute `CHEMSPACE_WORKSPACE` in the MedChAImist entry for this shortcut. The command verifies both file digests and preserves existing files. Upload the SDF and CSV to the MedChAImist workbench to inspect them there.

If you already exported in a chat, use its receipt to download the same files after it closes. In the ChemSpace environment, run the following with the receiving session and manifest printed by the tool:

```sh
chemspace-explorer download --workspace /absolute/path/to/chemspace-workspace \
  --session-id RECEIVING_SESSION --manifest MANIFEST_REF --output-dir ./N7
```

### Continue analysis inside the receiving chat

Connect a separate writable `explorer` session with `--local-handoffs` to the same local workspace. Use an export-enabled link. The ordinary export returns the shared files. Adding `continue_analysis: true` to `explorer_export_handoff` also creates a dataset in the receiving run containing the selected compound/batch records and their original observations. The result includes the child `dataset_ref`, its `snapshot_sha256`, a `continuation_ref` for lineage, and the parent selection and membership checksums under `source`.

For the bundled N7 stereo pair, run this command with the MedChAImist interpreter. Enter the link at the hidden prompt, or supply it as one line on standard input.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py export-handoff \
  --continue-analysis --compound A --output-dir ./compound-A
```

The helper reopens the **receiving** session and run using the returned IDs. It calls `explorer_open_map` on the child dataset, saves a new selection for A, then exports that selection. `narrowed_export` identifies the new map, saved selection, membership checksum and files; the outer receipt still describes the entire N7 grant. The SDF contains A/A1 with its original stereo assignment. The CSV contains `r01 = 10 nM` and `r02 < 10 nM`. B/B1 and its measurement remain in the original N7 selection and in the receiving child dataset.

Omit `--compound` to accept the child before choosing a new analysis. To continue in an interactive MedChAImist chat, set the server entry’s `--session-id` and `--run-id` to the receiving IDs, then ask **“Map this dataset, save compound A, and export that selection.”** The host’s standard tool wrapper can start a new server process on each call. Pinning the receiving run keeps those calls on the same dataset. With that connection, `selection.py show CHILD_SELECTION_REF --include-depictions` displays the narrowed structure in the answer and the parent selection and membership checksums in the workbench provenance table.

## Save a selection from MedChAImist

Add `--profile explorer` to the configuration command above to let the host import datasets, open maps, save selections and export source records. In MedChAImist, ask “On MAP_REF, save node N7 as Stereo pair and return its ChemSpace selection reference.” The resulting selection is available to the other clients that can access this ChemSpace run. Use `explorer-readonly` for a connection that only needs inspection.

To exercise those same registered tools without a model turn, use the **MedChAImist interpreter** with the generated configuration:

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py save MAP_REF --node N7 --name "Stereo pair"
/path/to/medchaimist/python examples/medchaimist/selection.py read SELECTION_REF --limit 3
```

To save a rectangle, give two opposite node IDs from the same map. For example, the bundled grid's `N3` and `N7` enclose `N3`, `N4`, `N6` and `N7`, including the corner cells. A fresh client pinned to this run can reopen the resulting selection and its original measurements.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py save MAP_REF --region N3 N7 --name "Four map cells"
/path/to/medchaimist/python examples/medchaimist/selection.py read SELECTION_REF --limit 4
```

### Compare two saved selections

Pin MedChAImist’s `explorer-readonly` or `explorer` server to the source session and run. Pass two saved selection references from the same map. For two local handoff links, use `compare-handoffs` as described above.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py compare LEFT_REF RIGHT_REF
/path/to/medchaimist/python examples/medchaimist/selection.py compare LEFT_REF RIGHT_REF --show
```

The first command prints the native MCP result. With `--show`, open **ChemSpace selection comparison → Artifacts** in the workbench. The totals table counts distinct compound IDs, compound/batch records and assay observations separately. Each side includes its shared members. Hover over a node to see the left, right and shared counts on its source coordinates. Two selections can occupy a node with different compounds and have zero shared IDs there.

The node table gives exact counts beside bars on the same scale, from zero to the largest left or right node count anywhere on the source map. It shows up to 50 nodes, starting with nodes occupied by either selection. The plot shows up to 256, and its caption gives the full grid size. A compound with batches in multiple nodes counts once in each occupied node and once in the whole-selection total. The provenance table includes both membership checksums, the exact selection and map references, and fitted-model provenance when available.

### Open the saved region in the workbench

From the ChemSpace checkout, run the import with the **MedChAImist interpreter** and the MCP configuration above. Use the same operating-system user and XDG data directory as the MedChAImist application.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py show SELECTION_REF
```

Open MedChAImist, choose the new **ChemSpace selection import** session in the sidebar, and open **Artifacts**. Each import creates a new local session and prints its title and thread ID. The import itself requires no model call. A fresh MedChAImist workbench asks you to configure a model at first launch.

The scatter plot has one point per original map cell. Hover over N7 in the example to see **2 of 2** distinct source compounds selected. N3 shows **0 of 1**. Point positions are grid indices. The original map method and bin labels accompany the plotted cells. The source tables retain the original batch IDs, isomeric structures and measurement qualifiers. The provenance table identifies the dataset, map, selection and membership checksum.

To request the original structure drawings from ChemSpace, use the following options in the MedChAImist environment. The read command prints the current page with verified PNGs as base64 in `depictions.records[].data`. The show command displays each original PNG with its compound and batch ID in the new session’s answer. Its file is also available under **Files**. The **ChemSpace source drawings in page order** table identifies each file by compound, batch, original SMILES checksum and PNG checksum.

```sh
/path/to/medchaimist/python examples/medchaimist/selection.py read SELECTION_REF --limit 4 --include-depictions
/path/to/medchaimist/python examples/medchaimist/selection.py show SELECTION_REF --include-depictions
```

ChemSpace attempts the first four structure records on each requested page. Use `--cursor` and `--limit 4` to read later records. A structure that cannot be drawn carries its reason. Each call stays within the saved selection or local handoff. The stock agent tool wrapper keeps the MCP text and discards image blocks. For this opt-in read, the example uses the MCP client installed with MedChAImist and its configured ChemSpace connection to receive the image bytes directly. It verifies each image against the compound, batch, exact source SMILES, PNG dimensions and SHA-256 before returning or saving it. [MedChAImist tool adapter](https://github.com/AxelRolov/MedChAImist/blob/d0ac9eeeccd7e2cde1f98e24e36eb1d71664cdf3/backend/medchaimist/tools/mcp/adapter.py)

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

For the installed three-client test, point to the ChemSpace CLI from the wheel you want to check. Claude Code shares one selection with permission to export, Codex reads both exported files using that link, and the stock MedChAImist client opens the same link. The dedicated MedChAImist test above also saves files into a new folder and opens them using the host's dataset reader.

```sh
CHEMSPACE_TEST_SETUP_CLI=/path/to/chemspace-explorer \
  CHEMSPACE_TEST_CLAUDE=/path/to/claude CHEMSPACE_TEST_CODEX=/path/to/codex \
  MEDCHAIMIST_PYTHON=/path/to/medchaimist/python \
  python -m pytest -q tests/integration/test_installed_client_setup.py
```

## Verified application boundary

The cloud check used MedChAImist main at `d0ac9eee` (package version 0.5.3).
Its own MCP tool loader reopened a selection created by the installed Codex
plugin and returned the same membership digest. Its workspace upload and
dataset readers also reopened the generated SDF and assay CSV. The two
structures retained their opposite stereochemistry and custom SD properties.
The three observations retained their original IDs, values, qualifiers and units.

The same three host checks passed against the 0.5.3 wheel. The native client and release are private. Public pull requests test the generated MedChAImist server configuration and its pinned public MCP adapter against both ChemSpace distributions. A fresh read-only client reopens the saved N6 selection and verifies the two library counts, membership digest and ChEMBL observations.

To exercise the native loader and workbench locally, use the `MEDCHAIMIST_PYTHON` command above. For a trusted CI run, a maintainer can configure `MEDCHAIMIST_READ_TOKEN` with read-only contents access to `AxelRolov/MedChAImist` and manually dispatch **MedChAImist compatibility** on the default branch. That job checks the SHA-256 of the 0.5.3 wheel and logs the commit of the current MedChAImist `main`. Pull requests do not use this credential.

The headless Chromium check opens the released workbench, verifies the nine plotted cells, structure and assay rows, and membership checksum, then repeats after a server restart. A new profile normally requires model discovery to enter the workbench. The test supplies a loopback model catalog and verifies that it receives only discovery requests. Activate the full ChemSpace MCP environment, install Chromium and run the following from the checkout. The screenshot path is optional.

```sh
MEDCHAIMIST_UI_PYTHON=/path/to/installed/medchaimist/python \
  CHEMSPACE_BROWSER_SCREENSHOT="$PWD/medchaimist.png" \
  uv run --no-sync --with playwright --with pytest python -m pytest -q tests/integration/test_medchaimist_browser.py
```
