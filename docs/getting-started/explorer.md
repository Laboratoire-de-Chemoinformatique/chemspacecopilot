# Explorer command line

## Install the standalone CPU application

On Linux with Python 3.12, open a terminal at the repository root and run

```sh
python3.12 -m venv .venv-explorer
. .venv-explorer/bin/activate
python -m pip install ./packaging/explorer
chemspace-explorer demo --html gtm.html
```

Open `gtm.html` in a browser. The command writes the map locally and leaves the browser closed. Run `chemspace-explorer doctor` for installation diagnostics or `chemspace-explorer import --reference` to start saving work. An administrator can build the redistributable wheel with `uv build packaging/explorer --out-dir dist/explorer`. The base wheel has six direct dependencies. The optional MCP install makes the same maps and saved selections available to your local clients.

The examples below use the full application's `cscopilot explorer` command. For the standalone install use `chemspace-explorer` in its place. For example, `chemspace-explorer save --map "$map_ref" --node N7 --name "Stereo pair"` saves the same selection as the full application.

### Earlier Linux benchmark for the small N7 fixture

This historical test used the illustrative fixture, now requested with `demo --node N7 --html demo.html`. It does not time the larger GTM. In that run the first map was visible **66.5 seconds** after starting virtual-environment creation. The test ran outside the checkout on Debian 13 x86-64 with a four-core CPU quota, 16 GiB of memory, Python 3.12.14 and pip 25.0.1. It used a fresh home, workspace, virtual environment and pip cache.

| Phase | Wall time |
|---|---:|
| Create the virtual environment | 9.1 s |
| Install the local 0.4.0 candidate wheel and its dependencies | 46.0 s |
| Run `chemspace-explorer demo --html demo.html` and write the interactive HTML | 6.6 s |
| From the same demo command until N7 was visible in Chromium 156, including browser launch | 10.7 s |

The 123,168-byte candidate wheel came from source revision `c837739` (wheel SHA-256 prefix `796b9dd2a444`). Pip fetched 16 dependency wheels totalling 81.7 MiB from public PyPI through the host's HTTPS proxy. Installation added 310.1 MiB of regular files to the environment. The browser loaded the generated HTML over loopback with off-host requests blocked. Clicking N7 displayed two structures and the original observations `r01`, `r02` and `r03`.

## Use Explorer from Codex or Claude Code

With uv installed, open a terminal in the directory containing the CPU wheel. These two commands install a persistent Python 3.12 tool and register it with your local clients. Use either client name or both.

```sh
uv tool install --python 3.12 './cs_copilot_explorer-0.4.1rc10-py3-none-any.whl[mcp]'
"$(uv tool dir --bin)/chemspace-explorer" setup codex claude
```

Restart Codex or Claude Code and launch it as usual with your existing sign-in. The client starts the installed Explorer server from any project. Explorer needs no additional provider API key. To check the installation, run `"$(uv tool dir --bin)/chemspace-explorer" doctor`.

If you use pip, install the MCP extra in the Python 3.12 environment above and run setup there.

```sh
python -m pip install './packaging/explorer[mcp]'
chemspace-explorer setup codex claude
```

To use the same wheel with pip, replace the source package path with `'./cs_copilot_explorer-0.4.1rc10-py3-none-any.whl[mcp]'`. Setup records the server executable and your workspace so the client can start ChemSpace from another shell or project. Add `--workspace "/path/to/lab data"` to choose another default. After an upgrade, rerun setup and restart the clients to refresh their tools.

MedChAImist can use the same local `chemspace-explorer-mcp` executable in its existing MCP server settings. The CPU server supports the `explorer` and `explorer-readonly` profiles. Full ChemSpace also supports the broader Agno and scientific workflows. [Client compatibility](../testing/explorer-clients.md)

To try a handoff, launch either client and ask **“Import the bundled explorer-v1 example, open the map, save node N7 as Stereo pair, and give me a handoff link.”** In a fresh chat with the other client, paste the link and ask to see the structures and assay measurements. Expect two stereoisomers and three observations, including `< 10 nM`. Both clients use the same OS account and private local workspace. Explorer needs no additional model credentials.

If the recipient needs files, explicitly ask the source chat to **share Stereo pair with exports of its selected structures and original assay rows**. Paste the resulting link into a writable Explorer chat and request the SDF, CSV and manifest. The returned file references belong to that receiving run. Earlier inspection links continue to allow inspection only. Whole-map comparisons use the original session and run. [Handoff tools and permissions](../testing/explorer-clients.md#local-selection-handoffs)

To save the exported files locally, copy the `manifest_ref` and `session_id` from the **receiving** client's export result into this command. Use a new output directory. The command verifies the exported bytes and also works after the chat has closed.

```sh
chemspace-explorer download --manifest "MANIFEST_REF" --session-id "RECIPIENT_SESSION" --output-dir ./N7
```

In the full installation use `cscopilot explorer download` with the same arguments. Add `--workspace "/path/to/lab data"` if you used a custom workspace.

### Compare two selections in a fresh client

Use two local clients under the same OS account and point them at the same private ChemSpace workspace. Each link must grant access to a saved selection on the same source map and run. The installed Codex and Claude Code plugins already enable local handoffs.

1. **In Claude Code**, ask “Import the bundled explorer-v1 dataset and open its map. Save N7 as Stereo pair. On the same map, save compounds B and C together as B and C. Give me a separate inspection handoff link for each selection, labeled left (Stereo pair) and right (B and C).”
2. **In a fresh Codex or MedChAImist chat**, paste both links and ask “Compare these two shared ChemSpace selections. Use Stereo pair as left and B and C as right. Which compounds, batches and assay observations overlap? Show the counts at the selected nodes.”
3. **Check the result.** Compound B, batch B1 and observation r03 are in both selections. A/A1 and r01/r02 are left-only. C/C1 and r04 are right-only. At N7, the left selection has two compounds and the right has one. At N3, the right selection has one. Node counts cover the union of the two selections. For assay qualifiers and units, open the left link and check r02 `< 10 nM`.

The receiving client uses `explorer_compare_handoffs` with the two local links. It can start its own session and run. Read-only links are sufficient. For a whole-map comparison or to select additional records, reopen the source run.

For **MedChAImist**, install the same CPU server on the machine running the MedChAImist backend. From the extracted local setup kit or source checkout, generate a server entry using the absolute executable and the same workspace.

```sh
python3 examples/medchaimist/selection.py config --local-handoffs \
  --command "$(uv tool dir --bin)/chemspace-explorer-mcp" \
  --workspace "$HOME/.local/share/chemspace-copilot"
```

Add the printed entry in **Settings → MCP servers** and start a fresh chat. Use your own workspace path if you chose one during setup. MedChAImist uses its configured chat model. [MedChAImist connection options](#open-a-chemspace-selection-from-medchaimist)

## Run the standalone Explorer with Docker

From the repository root, build the CPU image and import the example. Docker downloads the Python base image and package wheels during the build. The commands run offline afterward. A named volume keeps the workspace when each container exits.

```sh
docker build -f packaging/explorer/Dockerfile -t chemspace-explorer:local .
docker run --rm --network none -v chemspace-explorer-work:/work chemspace-explorer:local import --reference
```

Paste the returned `dataset_ref` in the first command below. Open the resulting `map.html` in your browser. Run the other Explorer commands with the same volume to save and reopen selections.

```sh
docker run --rm --network none -v chemspace-explorer-work:/work chemspace-explorer:local map --dataset 'PASTE_DATASET_REF' --html map.html
docker run --rm --network none -v chemspace-explorer-work:/work --entrypoint cat chemspace-explorer:local /work/map.html > map.html
```

To import local files, also mount their directory with `--mount "type=bind,src=$PWD,dst=/inputs,readonly"` and use paths such as `/inputs/registry.csv`. The image runs as user `explorer` (UID 10001). To use an organizational HTTPS proxy, pass `--secret id=pip_ca,src=/path/to/combined-ca-bundle.pem` to the build. Docker mounts the CA bundle only while pip downloads packages.

## Compare ChEMBL and NCI on one GTM

The offline HTML demo uses one 25 × 25 ChemographyKit GTM trained only on 1,024 NCI structures. We projected 897 EGFR compounds from ChEMBL 37 onto those same nodes. No ChEMBL record entered training. Open the combined view or either library by itself.

```sh
chemspace-explorer demo --html comparison.html --workspace ./lab --json
chemspace-explorer demo --library chembl --html chembl.html
chemspace-explorer demo --library nci --html nci.html
```

In the combined view, pink rings show ChEMBL counts on NCI density. At N6 there are 23 ChEMBL compounds, eight NCI structures and 24 IC₅₀ observations. Drag over the map to select a region. The library tabs keep the same region. They use a common color scale for summed posterior probabilities per 1,000 library records. The node with the highest posterior probability determines membership. Sixty-six nodes have members from both samples. A shared node alone establishes neither similarity nor biological activity.

Click **IC₅₀** to choose a single human EGFR binding assay. Each node shows median pIC₅₀ from exact values in that assay. The data retain all 978 records from 79 assays, including 280 lower bounds. Bounds remain in the inspector and CSV. The NCI sample has no assay records. The CSV repeats a structure for each matching observation and leaves measurement fields blank for NCI.

The browser works offline. Its selection is temporary. To save a region to the run, use the `map_ref` and `session_id` printed by the first command with the same workspace.

```sh
chemspace-explorer save --workspace ./lab --session-id SESSION --map MAP_REF --node N6 --name "Shared node"
```

From Claude Code, Codex or MedChAImist, ask the connected Explorer server to import `gtm-v1`, open its map and inspect N6. For separate datasets, choose `gtm-chembl-v1` or `gtm-nci-v1`. The server verifies the snapshot and stored projection before using the bundled fit. The model ID is a fingerprint of the fitted state. Opening the example does not load a serialized model. For new data follow [Project a dataset against an existing GTM](fitted-explorer.md). Ordinary imports without a projection use the descriptor grid.

### Source and reproducibility

[ChEMBL 37 from EMBL-EBI](https://www.ebi.ac.uk/chembl/) and the adapted ChEMBL data are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The sample uses two activity pages for CHEMBL203 and filters to qualified single-protein IC₅₀ records. The NCI structures are from RDKit’s `NCI/first_5K.smi`. See the [filter details, attribution and batch conventions](../../src/cs_copilot/examples/gtm_v1/NOTICE.md). The samples are illustrative subsets of both databases.

With the full application environment, run `python scripts/build_gtm_example.py /tmp/gtm-refit` from the checkout to refit from the frozen CSVs. Pass `--activity-pages FIRST.json SECOND.json` to reconstruct them from archived ChEMBL 37 responses and RDKit instead. `fit.json` records the query, offsets, parameters and hashes. The model hash covers the ordered latent coordinates, fitted means and precision as little-endian doubles. The generator checks the batched assignments and densities against a second full-matrix projection. Numeric fingerprints may vary across BLAS, PyTorch and CPU versions.

## Preview the illustrative assay fixture

Use `cscopilot demo --node N7` to preview the bundled chemical-space map. To save a selection and take its original records into another tool, use the Explorer commands below. They work offline with the local storage backend and require no model credentials.

## Save a synthetic N7 selection as HTML

```sh
chemspace-explorer demo --node N7 --html selection.html --workspace ./lab
```

Open the printed HTML path in a browser to inspect node N7, its two compounds and three observations. Choose `--node N3` to save a different region, or add `--json` for the references, population counts and original rows. The full application accepts the same options with `cscopilot demo`.

Each invocation creates a local run and requires a new output filename. The command prints the absolute workspace, session ID, run ID and saved selection reference for handoff. To reopen the selection in a new process, replace `SESSION` and `SELECTION_REF` with those values.

```sh
chemspace-explorer get --workspace ./lab --session-id SESSION --selection SELECTION_REF
```

Set `USE_S3=false` when reopening in a shell configured for remote storage.

## Save a selection

This shell example uses Python to copy the artifact references from each JSON result. Run it from a directory where you want to keep the exported files.

```sh
export CHEMSPACE_WORKSPACE="$HOME/.local/share/chemspace-copilot"
export SESSION_ID=explorer
cscopilot doctor --profile explorer

cscopilot explorer import --reference > dataset.json
dataset_ref=$(python -c 'import json; print(json.load(open("dataset.json"))["dataset_ref"])')
cscopilot explorer map --dataset "$dataset_ref" --figure map.png --html map.html > map.json
map_ref=$(python -c 'import json; print(json.load(open("map.json"))["map_ref"])')
cscopilot explorer inspect --map "$map_ref" --node N7
cscopilot explorer save --map "$map_ref" --node N7 --name "Stereo pair" > selection.json
selection_ref=$(python -c 'import json; print(json.load(open("selection.json"))["selection_ref"])')
cscopilot explorer get --selection "$selection_ref" --html selected.html
cscopilot explorer export --selection "$selection_ref" --output-dir selected-records
```

The bundled N7 selection contains two original stereoisomers and three assay observations. Its grid uses illustrative, precomputed coordinates. The export writes `structures.sdf`, `observations.csv` and `manifest.json`. The manifest identifies the saved selection and records the checksums for the SDF and CSV. Choose a new output directory if a previous export already contains those files. In new manifests, `population_accounting` distinguishes invalid source structures from mapped structures outside the selection and includes their linked observation counts. [Review the exported structures and measurements in KNIME](knime.md)

### Download 2-D structure drawings

Use `--structures-dir` on `inspect` to draw a region, or on `get` to draw the records in a saved selection. From the same source session as the N7 example above:

```sh
chemspace-explorer inspect --map "$map_ref" --node N7 --structures-dir ./n7-drawings
chemspace-explorer get --selection "$selection_ref" --structures-dir ./saved-n7-drawings
```

Open `index.html` in either folder to see the two stereoisomers and the original assay values, including `r02 < 10 nM`. The self-contained sheet also opens offline. The folder contains individual PNGs and an `index.json` linking each drawing to its original compound ID, batch ID, source SMILES checksum and PNG checksum. The full application uses `cscopilot explorer inspect` and `cscopilot explorer get` with the same flags.

The server attempts the first four compound/batch records on the requested page, in their original order. The index gives a reason for unavailable drawings and the number of page records beyond the four-record cap. To review a larger selection in groups of four, pass `--limit 4`, then pass the returned `next_cursor` as `--cursor` and choose a new folder for each page. A page containing only assay rows still produces an index and a sheet. Existing files are preserved.

### Inspect and save a rectangle

On the bundled map above, use two opposite corner node IDs to select every grid cell inside the rectangle, including its edges. For example, N3 and N7 enclose N3, N4, N6 and N7. You can give the corners in either order. Supplying the same node twice selects one cell.

```sh
cscopilot explorer inspect --map "$map_ref" --region N3 N7
cscopilot explorer save --map "$map_ref" --region N3 N7 --name "Upper left" > region.json
cscopilot explorer save --map "$map_ref" --node N3 --node N4 --node N6 --node N7 > four-nodes.json
python - <<'PY'
import json
from pathlib import Path

region = json.loads(Path("region.json").read_text())
nodes = json.loads(Path("four-nodes.json").read_text())
assert region["membership_sha256"] == nodes["membership_sha256"]
print(region["region"], region["membership_sha256"])
PY
```

The rectangle contains A/A1, B/B1 and C/C1. Its four assay observations include r02 `< 10 nM` and r04 `= 0.05 µM`. The equal membership checksums verify that saving the four nodes explicitly preserves the same records. The JSON reports canonical corners as `["N3", "N7"]`. Use the `selection_ref` from `region.json` to reopen the rectangle. The standalone commands are `chemspace-explorer inspect` and `chemspace-explorer save`, with the same flags.

### Compare two saved selections

From the same session and workspace used above, save compounds B and C together as the second selection. Compare it with node N7 and write the figure to a new PNG file.

```sh
cscopilot explorer save --map "$map_ref" --compound B --compound C --name "B and C" > compounds-b-c.json
right_ref=$(python -c 'import json; print(json.load(open("compounds-b-c.json"))["selection_ref"])')
cscopilot explorer compare --left "$selection_ref" --right "$right_ref" --figure comparison.png
```

The standalone command is `chemspace-explorer compare --left "$selection_ref" --right "$right_ref" --figure comparison.png`. Both references must identify saved selections on the same source map and run. With the bundled example, the left panel places A and B in N7. The right panel places B in N7 and C in N3. B and its original assay observation r03 occur in both selections. The panels share one color scale for distinct compounds per node. The figure labels its map method and reports full membership totals for compounds, batch records and assay observations. On large maps, gray marks cells outside the returned preview. Omit `--figure` for JSON only. With the option, `downloaded.figure` gives the local path.

To read longer tables, supply `--limit` and the returned `next_cursor` as `--cursor` to `inspect` or `get`. You can repeat `--node` to select several nodes or use `--compound` to select original compound IDs.

## Open a ChemSpace selection from MedChAImist

Configure MedChAImist as an MCP client of the ChemSpace Explorer server. From the checkout, use `examples/medchaimist/selection.py config` to generate a server entry for your workspace, session and run. Add that entry to MedChAImist’s `mcp_servers.json`, then ask it to call `explorer_get_selection` with your saved selection reference. The setup and workbench example are in `examples/medchaimist/README.md`.

## Import your records

```sh
cscopilot explorer import --registry registry.csv --assays assays.csv --sdf structures.sdf
```

Supply UTF-8 CSV files. Explorer accepts the headers below directly. If your columns have different names, you can map them before import. Additional columns and original measurement strings are retained.

| Input | Required columns |
|---|---|
| Registry | `compound_id`, `batch_id`, `smiles` |
| Assays | `observation_id`, `compound_id`, `batch_id`, `assay_id`, `endpoint`, `relation`, `value`, `unit` |

For example, suppose both files use `Vendor ID` for the compound ID and the assays use `Reported value` for the measurement. The other headers already match. Save this as `mapping.json`. The keys are Explorer fields and the values are the exact, case-sensitive column headers in your CSVs.

```json
{
  "registry": {"compound_id": "Vendor ID"},
  "assays": {"compound_id": "Vendor ID", "value": "Reported value"}
}
```

Preview the actual files and mapping. The CLI prints JSON and requires no run, session or workspace.

```sh
chemspace-explorer preview --registry registry.csv --assays assays.csv --column-mapping mapping.json
```

Check `ready`, `issues`, `effective_mapping`, the sample structures and measurements, and the exclusions. When the preview is ready and matches your intent, copy its `preview_sha256` into the import command. Use the same files and mapping. If you have an original structure file, include `--sdf structures.sdf` on both commands.

```sh
chemspace-explorer import --registry registry.csv --assays assays.csv --column-mapping mapping.json --expected-preview-sha256 SHA256_FROM_REVIEWED_PREVIEW
```

An input or effective mapping change requires a fresh matching preview. For columns already named as above, omit `--column-mapping`. To try the review on the packaged files, use `chemspace-explorer preview --reference`. The full CLI uses `cscopilot explorer preview` and `cscopilot explorer import` with the same options. In a writable Codex or Claude Code chat you can request the same preview and confirm the import there. [Explorer client setup](../testing/explorer-clients.md)

A compound/batch pair identifies each registry row. An observation ID identifies each assay row. Invalid structures remain in the original dataset and appear in the exclusions. The optional SDF must identify every valid compound/batch pair using the matching SD properties and stereochemistry. Supplying the SDF preserves its coordinates and custom properties on export. For a new dataset, the map uses fixed molecular weight and logP bins. The `method` in the map result records the axes and bin edges.

## Open a fitted GTM projection

Use a full ChemSpace Copilot MCP server with the GTM tools to compute a projection. In a single run, import the original registry and assay files with `explorer_import_dataset`. Fit a GTM from SMILES with the supported Morgan count fingerprint profile and save it with `gtm_save_model_and_data`. Take the registered `gtm_model_path` artifact URI from the saved result. A model from an earlier release may lack the descriptor and preparation metadata needed to reproduce its input features.

Call `gtm_project_explorer_dataset` with the `dataset_ref` and `model_ref`. It returns a `projection_ref`. Pass the same `dataset_ref` and this `projection_ref` to `explorer_open_map`. A standalone CPU installation can also open that projection against the same workspace and session.

```sh
chemspace-explorer map --dataset "$dataset_ref" --projection "$projection_ref" --figure fitted.png --html fitted.html
```

The map places each assigned compound/batch record in its highest-responsibility native node. Exact ties use the lowest native node ID. A cell label such as `N3` names native node 3. Both GTM axes start at one in the lower left. The cell count is the number of distinct assigned source compounds. The separate responsibility density sums the model's probability for that node across assigned records. Selections and exports preserve the original structures and observations.

The reader verifies the source files, dataset snapshot, model checksum and registered producer before opening the data-only projection. Version 1 supports square grids through 128 by 128 nodes and projection documents up to 64 MiB. For grids over 256 cells, the CLI and MCP return a bounded summary. The full grid, node densities and assignments remain in the verified map artifact. [Fitted-model training and admission](fitted-explorer.md)

## Reopen a result

Keep the returned artifact reference, session ID and workspace. The default local directory is `~/.local/share/chemspace-copilot`. Set `CHEMSPACE_WORKSPACE` to a shared absolute directory or pass `--workspace` on each Explorer command. The session defaults to `SESSION_ID` or `explorer`. Use `--session-id` to override it.

A fresh CLI process can reopen a selection from another working directory using the same workspace and session. The artifact reference supplies the run ID. Import starts a new run by default. To import into an existing one, pass its `--run-id` and owning session. To use the source run's regular tools and resources from an MCP client, configure its server with that workspace, session and run ID.

### Continue a completed selection in a new run

On Linux, if you own the local workspace, you can use a saved selection from a **completed** run as the starting dataset for a new analysis. Have the original `selection_ref` and `session_id` ready. Choose a fresh ID for the child in that same session. The following commands follow up the saved Stereo pair in session `lab`.

```sh
chemspace-explorer continue --session-id lab --selection "$SOURCE_SELECTION" --child-run-id stereo-followup
chemspace-explorer map --session-id lab --dataset "$CHILD_DATASET"
chemspace-explorer save --session-id lab --map "$CHILD_MAP" --compound A --name "Follow up A"
chemspace-explorer export --session-id lab --selection "$CHILD_SELECTION" --output-dir followup-A
```

Use the `dataset_ref` returned by `continue` for `CHILD_DATASET`, then the new `map_ref` and `selection_ref` for the following commands. In the full distribution, use `cscopilot explorer` with the same arguments. For a custom workspace add `--workspace "/path/to/lab data"` to each command.

The first result identifies the child run and dataset, the source selection and its checksums, and a child-owned `continuation_ref` documenting the lineage. The child registry contains the selected compound IDs, batch IDs and source SMILES. The child assay table retains the original measurements and columns, and the supplied structures retain their SDF properties. For the reference Stereo pair, selecting A in the child returns A/A1 with r01 `= 10 nM` and r02 `< 10 nM`. The child builds its own map over its subset.

Repeat the **same command and child ID** after an interruption. A matching retry recovers the same dataset and preserves any later map and selection in the child. A different source selection needs a fresh child ID. The original run must already have completed through its workflow. For this owner command, use the canonical selection URI from the source run.

### Private project pins

A project pin gives a saved selection a name you can reopen from another working directory or session on the same computer. The source workspace must stay at the same path. Project and pin names are exact and case-sensitive. Both the standalone and full CLI use the same local account's pins.

```bash
chemspace-explorer project pin "Stereo pair" --project "SAR review" \
  --workspace ./lab --session-id chemist --selection "$selection_ref"
chemspace-explorer project list --project "SAR review"
chemspace-explorer project resolve "Stereo pair" --project "SAR review" --limit 5
chemspace-explorer project unpin "Stereo pair" --project "SAR review" --if-revision 1
```

Use the revision returned by `pin` or `list` for `--if-revision`. Repeating the same pin returns the existing revision. Assigning a name to a different selection requires unpinning it first. Resolving checks the original selection, membership and source artifact checksums before returning records. Removing a bookmark writes a removal event and preserves the original run.

The first explicit pin creates a private local ledger containing names, source locations, revisions and digests. On Linux it lives under `$XDG_STATE_HOME` or `~/.local/state`. On macOS the default is `~/Library/Application Support`, and on Windows it uses the signed-in account's Local AppData and inherited profile access controls. Source records stay in their original workspaces.
