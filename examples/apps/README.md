# Show an Explorer selection in an MCP Apps host

The read-only Explorer tools can render a map and the original compound, batch and assay rows inside a client that supports MCP Apps. For the N7 example the map shows **2 of 2** selected compounds in N7, while the observations include r02 with the qualifier **<** and the reported value **10 nM**. The source references expand beneath the tables.

## Connect an existing run

Save a selection and keep the workspace directory, session ID, run ID and `selection_ref` from the CLI. Install the full application with the MCP extra on the server. [Explorer quickstart](../../docs/getting-started/explorer.md)

For a local host that can launch stdio, configure the following command using the absolute executable path and your recorded values. Set `CHEMSPACE_WORKSPACE` to the absolute workspace directory in the host's server environment and `USE_S3=false`.

```sh
/absolute/path/to/.venv/bin/cscopilot-mcp --transport stdio \
  --profile explorer-readonly --session-id YOUR_SESSION --run-id YOUR_RUN \
  --llm-policy disabled --no-prompts --no-chatgpt-compat
```

Ask the host to use `explorer_get_selection` on your saved reference. Use `explorer_inspect_view` with a map reference to inspect a region. Both return the same structured evidence and readable text to ordinary MCP clients. A compatible host also renders the inline view. When the host permits UI tool calls, **Previous** and **Next** page through the selection or region. Otherwise the view displays the next cursor for the client.

If a writable connection has run `explorer_analyze_properties`, opening the selection shows its calculated molecular properties by compound, batch and original SMILES, together with the provider and version. The widget pins that analysis revision when requesting another page. Pass an explicit `analysis_ref` to reopen an earlier calculation.

For a hosted client such as ChatGPT or Claude, use the authenticated transport supported by your installation and account. The inline view requires a stateful connection that preserves the host's MCP initialization capabilities. Enable resources for this route. The fixed-run Explorer profile exposes its normal run-scoped resources and the bundled example. The restricted launchers in the private desktop guide pass `--no-resources` and therefore use the native text/structured fallback. [Host authentication and access](../desktop/README.md)

## Protocol and verification

An Apps host advertises `capabilities.extensions["io.modelcontextprotocol/ui"].mimeTypes` containing `text/html;profile=mcp-app` in MCP initialization. The server then adds `_meta.ui.resourceUri` to the two existing tools and offers the static `ui://chemspace/explorer/v1` resource. The view uses the SEP-1865 `2026-01-26` handshake and the host's JSON-RPC bridge. Its CSP declares no network or external asset origins. Each displayed result comes from the same run-scoped tool used by native clients. The plot uses compatible geometry supplied by the server. If geometry is unavailable, the original records remain readable. [Stable specification](https://github.com/modelcontextprotocol/ext-apps/blob/87bcdc8cb626d214917f7485595169d1540db61d/specification/2026-01-26/apps.mdx)

Run the protocol and Chromium tests from a checkout with the full MCP extra installed. Use a system Chromium executable or install Chromium through Playwright. The screenshot path is optional.

```sh
CHEMSPACE_MCP_APP_SCREENSHOT="$PWD/explorer-app.png" \
  uv run --extra mcp --with playwright python -m pytest -o addopts='' \
  tests/integration/mcp/test_explorer_app.py
```

Set `CHEMSPACE_MCP_APP_SCHEMA` to a local copy of the official generated schema to validate the exchanged Apps messages during the browser test. The test uses the Python MCP SDK, a sandboxed Chromium iframe and a local reference host. It covers native fallback, the no-resources setting, paging, qualifiers, empty and unavailable geometry, tool errors, cancellation and teardown. A signed-in ChatGPT or Claude host requires a separate end-to-end acceptance check. [Official schema used for verification](https://github.com/modelcontextprotocol/ext-apps/blob/87bcdc8cb626d214917f7485595169d1540db61d/src/generated/schema.json)
