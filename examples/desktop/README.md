# Open a saved Explorer selection in Claude or ChatGPT

Use the same saved map and selection across clients. These recipes expose three native MCP tools for one existing run. They read original records, inspect a map, and compare selections. ChemSpace still writes operational events when it serves requests. A model host can receive the records that its user asks a tool to return.

## Prepare the run

Install the full application and its MCP extra on the computer that holds the workspace. From a checkout with a supported Python 3.12 environment, run the following commands.

```sh
uv sync --extra mcp
uv run --extra mcp cscopilot-mcp --help
```

Save a selection through the Explorer CLI, then keep its `selection.json` and the absolute workspace directory. The standalone Explorer can create the selection. The full application supplies the MCP server. For the bundled N7 example, a successful read returns compounds A and B and observation IDs r01, r02 and r03. The r02 measurement retains the qualifier `<`. [Explorer quickstart](../../docs/getting-started/explorer.md)

## Claude Desktop on macOS

1. Build the local development extension from the checkout.

   ```sh
   python3 scripts/build_claude_desktop.py dist/chemspace-explorer.mcpb
   ```

2. In Claude Desktop, go to **Settings → Desktop app → Manage** beside Extensions. Open **Advanced settings → Install Extension** and select the file. Some versions have **Settings → Extensions**. Installation requires a workspace policy that permits unsigned custom extensions. [Anthropic’s local extension instructions](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop)
3. Select `.venv/bin/cscopilot-mcp` from the full installation and the workspace directory containing `sessions/`. Copy `session_id` and `run_id` from `selection.json`. The bundle contains only its manifest and a Node launcher. It uses the installed ChemSpace environment and checks that the selected ledger exists before launching.
4. Enable ChemSpace Explorer in a conversation and give Claude the exact `selection_ref`. For example, ask “Use explorer_get_selection on this reference and list the original observation IDs and qualifiers.” Open a new conversation and repeat with the same reference to verify continuity.

The manifest targets macOS. The backend uses POSIX descriptor-relative file operations. A Linux server running the remote recipe below is an option for a Windows workstation. The MCPB uses local stdio and requires neither a web server nor a model API key in ChemSpace.

## Private HTTPS for a single account

Run the upstream on a Linux workstation or server with the workspace and the full MCP environment. Keep the upstream process and the TLS gateway on the same machine. Provide a random `CS_COPILOT_MCP_AUTH_TOKEN` through your service manager or secret store. Set the external URL to the address used by the client.

```sh
.venv/bin/python examples/desktop/serve_private.py \
  --workspace "$CHEMSPACE_WORKSPACE" \
  --session-id "$SESSION_ID" --run-id "$RUN_ID" \
  --external-url https://mcp.lab.example/mcp
```

The launcher requires a nonempty upstream token and an existing local run. It binds the server to `127.0.0.1:8765` with the `explorer-readonly` profile. It disables the embedded LLM, generic resources, prompts and search/fetch compatibility tools. Configure your existing gateway to forward the HTTPS `/mcp` route to that loopback port, preserve streaming and `Mcp-Session-Id`, and allow access to the intended account. If it forwards a client `Origin`, supply its exact value using the launcher's `--allowed-origin`. A private-network-only gateway also needs a route from the chosen host.

| Host | How to connect |
| --- | --- |
| **ChatGPT with Secure MCP Tunnel** | Where your account and workspace permit it, a local outbound tunnel can connect ChatGPT to the private installation. Follow the tunnel setup and use the **fixed-run stdio** command below as the local MCP command. In ChatGPT Plugins, choose **Add custom MCP server → Tunnel** and select the associated tunnel. [OpenAI’s connection guide](https://developers.openai.com/plugins/deploy/connect-chatgpt) · [Tunnel provisioning steps](../mcp/secure_mcp_tunnel.md) |
| **ChatGPT with an HTTPS gateway** | Provide a client-reachable HTTPS endpoint. For account sign-in, the gateway must implement MCP OAuth 2.1 with protected-resource and issuer discovery, a client registration or identification mode supported by ChatGPT, PKCE and audience/scope validation. Restrict authorization to the intended account. After verification the gateway replaces the inbound Authorization header with the private upstream bearer. Advertise the protected tools’ OAuth security schemes as required by the host. Add the HTTPS `/mcp` URL as a custom MCP server and complete sign-in. The native ChemSpace verifier accepts one configured token. Implementing the OAuth side and externally advertised tool metadata belongs to the gateway deployment. [OpenAI authentication](https://developers.openai.com/plugins/build/auth) |
| **Claude remote connector** | Provide an authenticated HTTPS endpoint reachable from Anthropic’s network. In connector settings add the full `/mcp` URL. Where available, choose **API key → Authorization: Bearer** and supply the token value alone. With this configuration the TLS gateway forwards the Authorization header to the upstream. Everyone who can use that connector shares its credential, so limit access to one owner. An identity-aware OAuth gateway is also possible. A workstation-only VPN address requires another reachable route. [Anthropic’s remote connector and sign-in options](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) |

For the OpenAI tunnel's stdio profile, configure this command with the **absolute values** from your saved run. Set `CHEMSPACE_WORKSPACE` and `USE_S3=false` in the tunnel service environment. This route starts the local command directly and has no HTTP upstream bearer.

```sh
/absolute/path/to/.venv/bin/cscopilot-mcp \
  --transport stdio --profile explorer-readonly \
  --session-id YOUR_SESSION --run-id YOUR_RUN \
  --llm-policy disabled --no-resources --no-prompts --no-chatgpt-compat
```

To check an installation, inspect the discovered tools. The list should contain only `explorer_inspect_view`, `explorer_get_selection` and `explorer_compare_selections`. Call `explorer_get_selection` with your saved reference. Compare its `membership_sha256` and the original records with the CLI result. Restart the upstream and repeat. Rotate the private bearer by updating its secret and the service or connector that supplies it before restarting. This recipe gives one process access to one owner’s run. Multi-user operation requires per-user identity, run authorization and storage isolation.

## Verification

The integration test builds a reproducible MCPB, reads the unpacked manifest as a host would, launches the installed backend twice through the MCP SDK, and opens the same saved N7 selection. It also starts the private loopback server, checks that unauthenticated requests receive HTTP 401 and reads the saved selection with the gateway bearer. Run from the checkout with its MCP and test dependencies.

```sh
uv run --extra mcp pytest -o addopts='' tests/integration/test_claude_desktop_bundle.py
npx --yes @anthropic-ai/mcpb@2.1.2 validate examples/desktop/extension/manifest.json
```

Linux protocol tests cover the launcher and loopback upstream. A macOS Claude Desktop install, configured TLS gateway, hosted account sign-in and a live tunnel each require separate host acceptance. The generated development extension is unsigned. [MCPB manifest specification](https://github.com/modelcontextprotocol/mcpb/blob/70fe3b34cd6dff1b3bba046638edc72a6467a4fb/MANIFEST.md)
