# Connect Keycloak to a private Explorer run

A reader can sign in through Keycloak and use an MCP client to inspect a saved ChemSpace run. Give this run and reader a dedicated HTTPS resource URL and use an existing workspace, session and run. The grant covers the readable artifacts in that run. A saved selection URI tells the client which artifact to open first. [Prepare the run and configure the client](../testing/explorer-clients.md#http-access-for-incoming-clients)

## Register the reader and the two clients

The following names are examples. The procedure was exercised with stock Keycloak **26.8.2** and an OpenID Connect realm named `chemspace`.

| Who | Keycloak configuration | Used by |
| --- | --- | --- |
| Reader | Create or identify the authorized realm user. Obtain the exact issuer-issued `sub` for the client and reader. The tested realm used the public subject from Keycloak's **Subject (sub)** mapper. Pairwise subjects can differ across client registrations. | Explorer checks this value against `--auth-subject` on every authenticated request. |
| Incoming client | Register an OpenID Connect client, for example `chemspace-client`. For a public native client, turn **Client authentication** off, **Standard flow** on, and set the PKCE method to **S256**. Turn off implicit flow and direct access grants. Allow the exact callback URI. For a hosted connector, use the callback and client authentication method supported by that host. | The MCP client initiates sign-in, receives the callback and exchanges a code. Its client ID appears as `client_id` in introspection. |
| Explorer server | Register a separate confidential client, for example `chemspace-resource`, with **Client authentication** on and a client secret. This client needs permission to introspect the user token. It can have standard flow, direct access grants and implicit flow off. | Only the Explorer server uses these credentials, through HTTP Basic authentication at the introspection endpoint. |

In the native test, the preregistered callback was an exact `http://127.0.0.1:<port>/callback` URI. A hosted client supplies its own HTTPS callback. Preregistration works with the native SDK through its client-information store. Configure the corresponding registration in each host you plan to use. [Keycloak client setup](https://www.keycloak.org/docs/latest/server_admin/#assembly-managing-clients_server_administration_guide)

## Grant the read scope and set its claims

1. Under **Client scopes**, create an OpenID Connect scope named `explorer.read` and enable **Include in token scope**. Assign it as an **Optional** client scope to `chemspace-client`. The incoming client requests this scope during authorization.
2. On that scope's **Mappers** tab, add an **Audience** mapper with **Included Custom Audience** set to the exact published MCP URL, including the path, for example `https://review-7.chemspace.example/mcp`. Enable **Add to access token** and **Add to token introspection**.
3. Add a second **Audience** mapper. Set **Included Client Audience** to `chemspace-resource`, with the same two output settings. In the tested release, Keycloak returned `active: false` to this confidential introspector when the MCP URL was the only audience. The server still requires the exact URL audience.
4. Ensure a **Subject (sub)** mapper applies to the requesting client and includes the subject in both access token and introspection. A realm that already provides this through its default client scopes can use that mapper. In the minimal test realm, adding this mapper to `explorer.read` supplied the missing introspection subject.

Under the requesting client's **Client scopes → Evaluate**, select the reader and the optional scope to check the generated claims. An active RFC 7662 response needs the exact `iss` and `sub`, a nonempty issuing `client_id`, the resource URL in `aud`, a future numeric `exp`, and `explorer.read` in the space-separated `scope`. The JWT access token and the introspection response have separately configurable mapper outputs. Check the latter if the server still returns 401 after sign-in. [Keycloak protocol mappers and client scopes](https://www.keycloak.org/docs/latest/server_admin/#_client_scopes) · [Keycloak OIDC endpoints](https://www.keycloak.org/securing-apps/oidc-layers)

## Start the run and check discovery

For the example realm, the issuer is `https://login.example.org/realms/chemspace`. Its OpenID configuration is at `<issuer>/.well-known/openid-configuration`. Its authorization, token and introspection endpoints are under `<issuer>/protocol/openid-connect/` at `auth`, `token` and `token/introspect`, respectively.

Set `CHEMSPACE_WORKSPACE` to the existing absolute workspace path. Set `EXPLORER_SESSION`, `EXPLORER_RUN` and `EXPLORER_SUBJECT` to the session, run and exact subject. Supply the confidential client's secret through the server's `CS_COPILOT_MCP_INTROSPECTION_SECRET` environment variable.

```sh
EXPLORER_ISSUER=https://login.example.org/realms/chemspace
EXPLORER_RESOURCE=https://review-7.chemspace.example/mcp

USE_S3=false chemspace-explorer-mcp --transport streamable-http \
  --profile explorer-readonly --llm-policy disabled --host 127.0.0.1 --port 8000 \
  --session-id "$EXPLORER_SESSION" --run-id "$EXPLORER_RUN" \
  --auth-issuer-url "$EXPLORER_ISSUER" --auth-resource-url "$EXPLORER_RESOURCE" \
  --auth-introspection-url "$EXPLORER_ISSUER/protocol/openid-connect/token/introspect" \
  --auth-introspection-client-id chemspace-resource \
  --auth-subject "$EXPLORER_SUBJECT" --auth-scope explorer.read
```

Route the published HTTPS origin's `/mcp` and `/.well-known/oauth-protected-resource/mcp` paths to the private listener, preserving the public host. Trust the issuer's HTTPS certificate on the server and the published certificates on the client. From a client machine, check the unsigned-in discovery flow before opening a saved selection.

```sh
chemspace-explorer check-connection --url "$EXPLORER_RESOURCE" \
  --issuer "$EXPLORER_ISSUER" --scope explorer.read
```

## What was exercised

The release check used the stock Keycloak 26.8.2 distribution on Java 21, a synthetic realm and user, and locally trusted TLS on loopback. The standalone discovery command confirmed the resource, realm issuer, scope and S256. The native MCP Python SDK 1.26.0 followed the challenge, authenticated through the Keycloak form and exchanged the authorization code with PKCE. The read-only ChemSpace server advertised five tools and returned A/A1, B/B1 and all three original observations in the bundled N7 selection, including `r02 < 10 nM`. The membership checksum matched the source. Keycloak accepted revocation and the next protected request returned HTTP 401. Hosted ChatGPT and Claude account sign-in still needs to be verified in the intended deployment. [Keycloak 26.8.2 release](https://github.com/keycloak/keycloak/releases/tag/26.8.2)
