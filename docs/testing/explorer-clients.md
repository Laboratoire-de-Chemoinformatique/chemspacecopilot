# Connect a client to ChemSpace Explorer

Codex, ChatGPT, Claude and MedChAImist act as clients. ChemSpace Copilot is the MCP server. It owns each dataset, map, saved selection and export. A client attached to the source run can reopen a selection by its artifact reference. Local clients under the same OS account can also read an explicitly shared selection across separate runs using a handoff link and the same workspace.

| Client | How it calls ChemSpace | Verification |
| --- | --- | --- |
| Codex | Install the ChemSpace plugin and connect over local stdio. | Codex reopened the selection saved by Claude Code. With the source session and run explicitly configured, it compared that selection with the whole map and exported the CSV and SDF from a different working directory. |
| Claude Code | Install the ChemSpace plugin and connect over local stdio. | Claude Code 2.1.337 imported the bundled dataset, opened its map and saved N7 using its installed plugin. A scripted loopback model supplied the tool choices. |
| MedChAImist | Add ChemSpace in **Settings → MCP servers**. Select `explorer-readonly` for reading, or `explorer` to save and export. | Its native MCP client retrieved the same N7 saved in Claude Code and read by Codex. Its workbench displayed a map, two original stereoisomers and three assays across a restart. The cloud check covers the 0.5.3 release and upstream main. |
| ChatGPT web and Claude web | Register the saved run’s HTTPS URL as an OAuth app or custom connector. Sign in through the institution’s identity provider. | On two loopback TLS endpoints, the MCP SDK discovered the resource, completed authorization code with PKCE S256 and reopened N7. An institution must still verify signed-in access in each hosted app. |
| Claude Desktop | Configure local stdio or use the unsigned development bundle. | The bundle validator and fresh stdio sessions passed. Native macOS Desktop installation and signing remain release checks. |
| Agno and LangGraph | Connect their MCP clients to the same Explorer server. | Agno reopened the saved run. The LangGraph recipe restored the run and selection references from a SQLite checkpoint. |

Both native plugins were tested on Linux from full and CPU wheels installed outside the checkout. The tests ran setup twice, started both clients in a fresh project without the server on PATH or a workspace environment variable, and compared the selection checksum and original assay rows. A pre-existing unrelated plugin and its settings survived. Claude Code used scripted local model responses. Signed-in subscription entitlement and usage limits are managed by the host. The CPU server also passed the stock MedChAImist client tests against released 0.5.3 and the current main checkout. Its read-only HTTP endpoint returned 401 without a valid credential and returned the saved N7 records to an authorized MCP client.

For the N7 example, verify two original stereoisomers A/A1 and B/B1, and three observations r01 (= 10 nM), r02 (< 10 nM) and r03 (= 20 nM). The selection reference and membership checksum identify the result across clients. The source checkout includes local setup in `plugins/chemspace-copilot/README.md` and `examples/medchaimist/README.md`. For a hosted client, use the OAuth instructions below. [MedChAImist source](https://github.com/AxelRolov/MedChAImist/tree/main) · [ChatGPT developer mode](https://platform.openai.com/docs/guides/developer-mode) · [Claude custom connectors](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp)

## Request structure images from a client

Set `include_depictions: true` on `explorer_inspect_view`, `explorer_get_selection` or `explorer_open_handoff`. The server draws the first four compound/batch rows on the current page from their original registry SMILES. Use `limit: 4` and the returned `next_cursor` to see successive groups. Measurements and source records remain available when a drawing is unavailable.

MCP returns the usual JSON envelope as its first text block. Each successful drawing follows as a native PNG image block, in the order of `data.depictions.records`. Each record identifies its compound and batch and gives the SHA-256 of the source SMILES. A successful record also gives the image checksum and dimensions. Skip records with an `unavailable` reason when pairing images with rows. The same metadata appears in `structuredContent`, along with the RDKit version under `depictions.renderer` in the data object. A client can verify each image by hashing its decoded bytes.

## Local selection handoffs

The installed plugins enable local handoffs. For a manually configured local stdio server, add `--local-handoffs`. Both clients use the same OS account and private user-controlled workspace.

| User request | Source client, writable Explorer | Receiving client |
| --- | --- | --- |
| Inspect one saved selection | Call `explorer_share_selection(selection_ref)` and give the user its `handoff_ref`. | Call `explorer_open_handoff(handoff_ref)` on either Explorer profile to read the selected rows, counts and checksums. Paging verifies the source again. |
| Compare two saved selections | From the same source map and run, share each selection separately to obtain two inspection links. | Call `explorer_compare_handoffs(left_handoff_ref, right_handoff_ref)` on either local handoff profile. It returns overlap and differences by compound, batch and observation, with node counts for the selected records. |
| Export files for that selection | When explicitly requested, call `explorer_share_selection(selection_ref, include_exports=True)` and give the user the new link. Earlier links keep their inspection-only permission. | Call `explorer_export_handoff(handoff_ref)` on writable `explorer`. Read the returned `csv_ref`, `sdf_ref` and `manifest_ref` as artifacts of this receiving run. |

The export reports the receiving `run_id` and `session_id`, file digests in `output_sha256`, and the original selection and membership checksums under `source`. The `provenance_ref` records the connection to the source. For N7, check the exported SDF for A/A1 and B/B1 and the assay CSV for r01, r02 and r03 with their original relations and units. Use two shared links to compare their selected records in a fresh client. To inspect the full grid or select a new region, connect to the source run using its session and run IDs. [Cross-client example](../getting-started/explorer.md#compare-two-selections-in-a-fresh-client)

The link is local to the account and workspace path where it was created. A group-writable lab directory requires a separate access model. Linux tests cover separate chats, client restarts and working directories. The host filesystem must support opening local files relative to a directory descriptor without following symbolic links. Native Windows Python lacks that capability. Remote HTTP clients use their configured access to the source run.

## Local restore drill

Stop writers to the local Explorer workspace before making a filesystem backup. Restore a complete copy to a new directory. Set `CHEMSPACE_WORKSPACE` to that directory and keep the original session ID. Reopen the saved selection, compare its membership checksum and export the structures and observations. This tests a cold, single-workspace restore. Database, live multi-writer and object-store backups require their own restore checks.

The installed-package smoke test runs the drill using a disposable example. It makes the original storage path unavailable before trying the restored copy. Run it with the Python environment that contains the standalone wheel and RDKit.

```sh
python packaging/explorer/smoke_install.py --command chemspace-explorer
```

## HTTP access for incoming clients

ChatGPT Apps and Claude custom connectors can reopen an existing selection through an institution-hosted, read-only Explorer endpoint. The endpoint grants its authorized subject read access to **the pinned run**, including other readable artifacts in that run. Choose a run the user may inspect in full. A local selection handoff URI works only in a local client.

For a Keycloak deployment, the provider-specific guide shows how to register the clients, configure the audience, and expose it through introspection. [Configure Keycloak for a private Explorer run](../getting-started/explorer-keycloak.md)

### Deploy one protected run

1. Start with the absolute ChemSpace workspace path, original `session_id` and `run_id`, and a saved `selection_ref` from that run. The full installation or the standalone CPU distribution needs its `mcp` extra. The Explorer server can read an existing run without a model API key.
2. Assign a distinct public HTTPS MCP URL to this **run and authorized subject**. For example, use `https://review-7.chemspace.example/mcp`. This exact URL is the OAuth resource indicator and expected token audience. Use a different audience for another run or subject so an existing grant stays bound to its original data.
3. Configure the institution’s authorization server for the hosted client’s authorization-code flow with PKCE S256. Configure the resource audience above and an access scope, for example `explorer:read`. Enable a client registration method supported by both the provider and the host, or pre-register each host using its displayed callback URI. The provider must publish discoverable authorization and token endpoints. Obtain the subject identifier (`sub`) the provider actually issues to this client. Pairwise subject identifiers can differ between ChatGPT and Claude.
4. Configure the issuer to introspect access tokens intended for this resource. Register a **separate confidential client for ChemSpace** to call the issuer’s RFC 7662 HTTPS introspection endpoint using HTTP Basic authentication. Configure its secret through the service manager or secret store as `CS_COPILOT_MCP_INTROSPECTION_SECRET`. Keep the shared-token setting `CS_COPILOT_MCP_AUTH_TOKEN` unset for this deployment. The hosted connector gets its own OAuth client registration when required.
5. Launch the server on a private listener. Replace the example values with the existing run, subject and URLs. Supply `--auth-scope` once per required scope. Use stateful Streamable HTTP with the flags shown. The standalone executable can be replaced by `cscopilot-mcp` from the full installation.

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

Forward both paths on the public HTTPS origin to that instance. The MCP path is `/mcp`. The anonymously readable RFC 9728 metadata path is `/.well-known/oauth-protected-resource/mcp`. Give each path its correct upstream route and preserve the bearer authorization header, `WWW-Authenticate`, and MCP transport headers. The proxy must support Streamable HTTP. If it forwards an `Origin` header, allow the exact expected origin with `--allowed-origin`. Keep bearer headers, introspection credentials and payloads out of logs.

Check discovery from a network that can reach the public endpoint. The standalone CLI and full `cscopilot explorer check-connection` command check the HTTP challenge, resource and issuer metadata, requested scope and PKCE S256 support before sign-in. They need no token or local Explorer workspace.

```sh
chemspace-explorer check-connection --url https://review-7.chemspace.example/mcp \
  --issuer https://login.example.org/realms/lab --scope explorer:read
```

To inspect the two public responses directly:

```sh
curl --silent --show-error --max-time 15 --dump-header - --output /dev/null \
  https://review-7.chemspace.example/mcp
curl --fail --silent --show-error \
  https://review-7.chemspace.example/.well-known/oauth-protected-resource/mcp
```

The first response should be HTTP 401 with a Bearer challenge whose `resource_metadata` URL points to the second route. The metadata must name the exact public MCP URL in `resource`, the institutional issuer in `authorization_servers`, and the configured scope in `scopes_supported`. Its issuer and sign-in endpoints must be reachable by the hosted client. ChemSpace introspects the access token on each authenticated request. The server needs its own trusted, direct HTTPS connection to that endpoint. Keep the issuer metadata URL and the returned issuer and audience strings consistent, including trailing slashes. An unavailable issuer denies the read.

### Connect from ChatGPT or Claude

In a ChatGPT workspace with custom apps enabled, use the app creation controls in developer mode. In Claude, open **Settings → Connectors** and add a custom connector. Enter the HTTPS MCP URL, choose OAuth where prompted, and use the host’s registered OAuth client details if the provider requires them. Authorize access on the institution’s sign-in page. The host manages the token exchange. Give the chat the saved selection URI. Keep access tokens, refresh tokens and the introspection secret out of chat and clipboard workflows. A subscription or organization policy controls which app features appear in the host. The institution controls authorization to the run. [ChatGPT developer mode](https://platform.openai.com/docs/guides/developer-mode) · [Claude custom connectors](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp)

For a first check, ask **“Use ChemSpace to reopen this saved selection. Show the original compound and batch IDs, all assay observations with their qualifiers and units, and the membership checksum.”** Supply the original `cscopilot://runs/…/artifacts/…` URI. For the bundled N7 selection, expect A/A1 and B/B1 and three original observations, including `r02 < 10 nM`. Compare the checksum against the source result. Record host/client version, public resource URL, read scope and outcome for each hosted client. Direct hosted-account sign-in and institutional IdP configuration need verification in that deployment.

### Diagnose a connection

| Symptom | Operator check |
| --- | --- |
| Initial 401 | This is expected before sign-in. Follow its `resource_metadata` URL. A 404 or private hostname there points to reverse-proxy routing or an incorrect public resource URI. |
| Login or callback fails | Check issuer discovery, host client registration, PKCE S256 and the issuer’s resource and scope grants. Copy the exact callback URI shown by the host when setting up this connector. |
| 401 after sign-in | Verify connectivity, certificate trust and credentials for introspection. Its response needs `active: true`, matching `iss`, `aud` containing the exact resource URL, the pinned `sub`, a nonempty `client_id` and a future numeric `exp`. An optional `nbf` must have passed. If the issuer returns `token_type`, it must be Bearer. Ask the IdP operator to check redacted diagnostics. |
| 403 for the signed-in user | Check whether the introspection response’s space-delimited `scope` covers every configured scope. Match exact spelling and case, then reauthorize the connector if the grant changed. |
| Wrong records or an unavailable operation | Verify the original workspace, session, run and selection URI. Both selections in a comparison must belong to the same source map. The read-only profile allows inspection and comparison. Prepare datasets, saved selections and exports in a writable source client. |

Private gateways with deployment-managed bearer credentials can continue to use `CS_COPILOT_MCP_AUTH_TOKEN` as a separate configuration for trusted upstream callers. That shared credential authorizes its holder for the configured run. A deployment using the institutional OAuth flow above authenticates each request with the IdP.
