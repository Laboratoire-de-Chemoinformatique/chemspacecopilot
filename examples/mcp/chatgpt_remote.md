# Connect ChatGPT Apps or Claude to a private Explorer run

Give the user a reachable HTTPS MCP URL and the saved selection URI from the run they may read. ChatGPT and Claude initiate the connection. The user signs in with the institution’s identity provider. A host subscription or workspace policy controls access to custom apps and connectors. The institution’s grant controls access to the ChemSpace data.

## Operator setup

Assign this **run and authorized subject** a dedicated resource URL, such as `https://review-7.chemspace.example/mcp`. The grant permits inspection of the pinned run, including its other readable artifacts. Use a new URL/audience for a different run or subject. Keep the original session ID, run ID and private workspace beside the server.

Configure an existing OAuth authorization server for authorization code with PKCE S256, the exact resource URL as audience, and the read scope, for example `explorer:read`. Register each hosted client using the exact callback URI the host shows for this connector, or use a client registration method the host and provider both support. The provider’s published metadata must advertise the appropriate authorization and token endpoints. Confirm the subject identifier the provider will issue to that client. If the provider issues pairwise subject identifiers, ChatGPT and Claude can require separate endpoints and grants.

Use a separate confidential client for ChemSpace to introspect access tokens over HTTPS using HTTP Basic authentication. Supply **its** secret to the service manager as `CS_COPILOT_MCP_INTROSPECTION_SECRET`. The sample uses local storage, default stateful Streamable HTTP for MCP Apps, and a reverse proxy on the same machine. Substitute the real values before starting the process. Use a release with the MCP extra.

```sh
USE_S3=false CHEMSPACE_WORKSPACE=/srv/chemspace/private-workspace \
  chemspace-explorer-mcp --transport streamable-http --profile explorer-readonly --llm-policy disabled \
  --session-id lab-review --run-id mcp-session-REPLACE_WITH_SAVED_RUN \
  --host 127.0.0.1 --port 8000 --allowed-host review-7.chemspace.example \
  --auth-issuer-url https://login.example.org/realms/lab \
  --auth-resource-url https://review-7.chemspace.example/mcp \
  --auth-introspection-url https://login.example.org/realms/lab/protocol/openid-connect/token/introspect \
  --auth-introspection-client-id chemspace-introspector \
  --auth-subject subject-from-issuer --auth-scope explorer:read
```

The full distribution uses `cscopilot-mcp` with the same flags. Keep `CS_COPILOT_MCP_AUTH_TOKEN` unset in introspection mode. The ChemSpace process needs access to the source run and to the issuer’s introspection endpoint. Reading the run requires no model credentials.

Forward these public HTTPS paths to the same private listener. Support Streamable HTTP and preserve `Authorization`, `WWW-Authenticate` and MCP session headers.

| Public path | Response before sign-in |
| --- | --- |
| `/mcp` | HTTP 401 and a Bearer challenge containing the public `resource_metadata` URL. |
| `/.well-known/oauth-protected-resource/mcp` | HTTP 200 with the exact public `resource`, the institutional issuer in `authorization_servers`, and the read scope in `scopes_supported`. |

If the proxy forwards an `Origin`, use `--allowed-origin` for the exact expected origin. Configure a certificate trusted by the host and proxy rules that leave RFC 9728 discovery publicly readable. Check discovery before registering the app. This command runs without a workspace or access token and stops before user authorization.

```sh
chemspace-explorer check-connection --url https://review-7.chemspace.example/mcp \
  --issuer https://login.example.org/realms/lab --scope explorer:read
```

Use `cscopilot explorer check-connection` with the full distribution. A successful discovery check establishes that a host can learn how to request authorization from the configured issuer. The actual sign-in and tool call are separate acceptance checks.

## Register the connector and read a saved selection

1. In **ChatGPT**, use the workspace’s developer-mode app creation controls. In **Claude**, open **Settings → Connectors** and add a custom connector. Enter the public MCP URL ending in `/mcp`, choose OAuth where requested, and supply the hosted client’s registered ID and client secret if required. The confidential introspection credentials stay on the ChemSpace server. [ChatGPT developer mode](https://platform.openai.com/docs/guides/developer-mode) · [Claude custom connectors](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp)
2. Complete the institution’s sign-in and consent in the hosted client. Let the host handle the OAuth exchange and tokens. Supply only the saved selection URI in chat.
3. Ask **“Use ChemSpace to reopen this selection. Show the compound and batch IDs, the original assay values with their comparison signs and units, and the membership checksum.”** Supply the full saved `cscopilot://runs/…/artifacts/…` URI. The bundled N7 selection contains A/A1 and B/B1, with r01 `= 10 nM`, r02 `< 10 nM` and r03 `= 20 nM`. Verify the checksum against the source result.

The read-only Explorer tools support inspection and comparison of selections already saved on the same map. The host chooses which tools and resources its interface presents. For acceptance, record the hosted client, grant scope, successful sign-in and checksum from a real institutional deployment. Local HTTP/SDK checks cover the protocol. Access to a public HTTPS endpoint, institution-managed issuer and an enabled hosted account is needed to verify either signed-in web application. [Claim requirements and troubleshooting](../../docs/testing/explorer-clients.md#diagnose-a-connection)

## Other remote setups

A managed gateway with an existing static bearer credential can continue to protect a private upstream with `CS_COPILOT_MCP_AUTH_TOKEN`. Its credential authorizes the holder for the entire configured profile and run. For a full-installation workflow readiness drill, `cscopilot-mcp-check` starts a temporary local server. Its `--url` option probes a configured endpoint, and its `--json` report includes connector naming and smoke prompts. The standard workflow profile, SSE and private tunnel options are documented separately. [MCP server](../../docs/mcp.md) · [Secure MCP Tunnel runbook](secure_mcp_tunnel.md)
