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

## Preview the example

Use `cscopilot demo --node N7` to preview the bundled chemical-space map. To save a selection and take its original records into another tool, use the Explorer commands below. They work offline with the local storage backend and require no model credentials.

## Save the demo as HTML

```sh
chemspace-explorer demo --html selection.html --workspace ./lab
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
