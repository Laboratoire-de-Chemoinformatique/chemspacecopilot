# ChemSpace Explorer

ChemSpace Explorer imports registry and assay CSVs, opens a molecular-weight/logP map, saves selections, and exports original SDF structures and measurements. The bundled example includes an illustrative precomputed map. The application runs locally on a CPU using Python 3.12 and requires no model credentials.

From the repository root, run `python -m pip install ./packaging/explorer` in a Python 3.12 virtual environment. To share a wheel, run `uv build packaging/explorer --out-dir dist/explorer` and install the resulting wheel with pip. Then run `chemspace-explorer` to view the example or `chemspace-explorer import --reference` to start a durable run. Use `chemspace-explorer --help` to see the workflow commands and `chemspace-explorer doctor` to inspect your local installation.

The standalone command stores the same artifacts and run ledger as the full ChemSpace Copilot application. Use a common `CHEMSPACE_WORKSPACE` and session ID to work with both. Install the full application for its Agno team, Chainlit, MCP server and cloud storage integrations. [Explorer guide](https://github.com/Laboratoire-de-Chemoinformatique/chemspacecopilot/blob/main/docs/getting-started/explorer.md)
