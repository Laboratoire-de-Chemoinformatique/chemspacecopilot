# Resume an Explorer selection with LangGraph

This example pauses a LangGraph thread after saving node N7. A second Python process opens the same SQLite checkpoint, reconnects to the original ChemSpace run and verifies the selection membership digest before exporting the assay CSV and structures SDF. It uses local MCP calls with no model or API key.

From a ChemSpace checkout, install the scientific server and the optional graph client in separate environments. These POSIX commands use Python 3.12.

```sh
uv sync --frozen --extra mcp
uv venv --python 3.12 .venv-langgraph
uv pip install --python .venv-langgraph/bin/python \
  langgraph==1.3.1 langgraph-checkpoint-sqlite==3.1.3 mcp==1.26.0
export PATH="$PWD/.venv/bin:$PATH"
```

Start a thread with the bundled registry and capture its receipt.

```sh
.venv-langgraph/bin/python examples/langgraph/explorer.py \
  --checkpoint ./lab-graph.sqlite --workspace ./lab-data start > graph-start.json
```

Resume it in a new process to download the files.

```sh
thread=$(.venv/bin/python -c 'import json; print(json.load(open("graph-start.json"))["thread_id"])')
.venv-langgraph/bin/python examples/langgraph/explorer.py \
  --checkpoint ./lab-graph.sqlite --workspace ./lab-data \
  resume "$thread" --output-dir ./n7-export
```

The SQLite thread stores the session ID, run ID, artifact references and SHA-256 digests. The live MCP client belongs to LangGraph's runtime context. The full structures and observations remain in the ChemSpace workspace. Keep both the checkpoint file and that workspace when resuming. The final receipt names the registered export manifest and the digests checked before writing each local file.

For N7, expect the two opposite stereoisomers A/A1 and B/B1 in `structures.sdf`. In `observations.csv`, r01 is `= 10 nM`, r02 is `< 10 nM`, and r03 is `= 20 nM`.

Run the two-process regression from the ChemSpace development environment.

```sh
LANGGRAPH_PYTHON="$PWD/.venv-langgraph/bin/python" \
  .venv/bin/python -m pytest -q tests/integration/mcp/test_langgraph_explorer.py
```
