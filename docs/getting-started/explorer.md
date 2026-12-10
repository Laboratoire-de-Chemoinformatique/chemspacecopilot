# Explorer command line

## Install the standalone CPU application

On Linux with Python 3.12, open a terminal at the repository root and run

```sh
python3.12 -m venv .venv-explorer
. .venv-explorer/bin/activate
python -m pip install ./packaging/explorer
chemspace-explorer
```

This opens the bundled map. Run `chemspace-explorer doctor` for installation diagnostics or `chemspace-explorer import --reference` to start saving work. An administrator can build the redistributable wheel with `uv build packaging/explorer --out-dir dist/explorer`. The wheel has six direct dependencies. It installs a dedicated command and can share a workspace with the full application's MCP server.

The examples below use the full application's `cscopilot explorer` command. For the standalone install use `chemspace-explorer` in its place. For example, `chemspace-explorer save --map "$map_ref" --node N7 --name "Stereo pair"` saves the same selection as the full application.

## Preview the example

Use `cscopilot demo --node N7` to preview the bundled chemical-space map. To save a selection and take its original records into another tool, use the Explorer commands below. They work offline with the local storage backend and require no model credentials.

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

The bundled N7 selection contains two original stereoisomers and three assay observations. Its grid uses illustrative, precomputed coordinates. The export writes `structures.sdf`, `observations.csv` and `manifest.json`. The manifest identifies the saved selection and records the checksums for the SDF and CSV. Choose a new output directory if a previous export already contains those files.

To compare two saved selections from the same map, run `cscopilot explorer compare --left "$first_selection_ref" --right "$second_selection_ref"`. To read longer tables, supply `--limit` and the returned `next_cursor` as `--cursor` to `inspect` or `get`. You can repeat `--node` to select several nodes or use `--compound` to select original compound IDs.

## Import your records

```sh
cscopilot explorer import --registry registry.csv --assays assays.csv --sdf structures.sdf
```

Supply UTF-8 CSV files with these headers. Additional columns and original measurement strings are retained.

| Input | Required columns |
|---|---|
| Registry | `compound_id`, `batch_id`, `smiles` |
| Assays | `observation_id`, `compound_id`, `batch_id`, `assay_id`, `endpoint`, `relation`, `value`, `unit` |

A compound/batch pair identifies each registry row. An observation ID identifies each assay row. Invalid structures remain in the original dataset and appear in the exclusions. The optional SDF must identify every valid compound/batch pair using the matching SD properties and stereochemistry. Supplying the SDF preserves its coordinates and custom properties on export. For a new dataset, the map uses fixed molecular weight and logP bins. The `method` in the map result records the axes and bin edges.

## Reopen a result

Keep the returned artifact reference, session ID and workspace. The default local directory is `~/.local/share/chemspace-copilot`. Set `CHEMSPACE_WORKSPACE` to a shared absolute directory or pass `--workspace` on each Explorer command. The session defaults to `SESSION_ID` or `explorer`. Use `--session-id` to override it.

A fresh CLI process can reopen a selection from another working directory using the same workspace and session. The artifact reference supplies the run ID. Import starts a new run by default. To import into an existing one, pass its `--run-id` and owning session. When sharing the result with a local MCP client, configure that server with the same workspace, session and run ID.
