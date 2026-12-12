"""Loopback-only OAuth test issuer. The MCP SDK owns the authorization and token routes."""

import asyncio
import base64
import os
import secrets
import socket
import ssl
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from urllib.parse import parse_qs, urlsplit

import httpx
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken, AuthorizationCode, construct_redirect_uri
from mcp.server.auth.routes import create_auth_routes
from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyHttpUrl
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from test_streamable_http_smoke import _free_port, _terminate_process

SCOPE = "explorer.read"
SUBJECT = "synthetic-researcher"


def _tls(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Loopback acceptance")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), True)
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), False
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .sign(key, hashes.SHA256())
    )
    ca_file, key_file = tmp_path / "loopback.pem", tmp_path / "loopback.key"
    ca_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_file, key_file


class Issuer:
    def __init__(self, url, ca_file):
        self.url, self.ca_file = url, ca_file
        self.ssl_context = ssl.create_default_context(cafile=ca_file)
        self.secret = secrets.token_urlsafe(32)
        self.client = OAuthClientInformationFull(
            client_id="test-mcp-client",
            client_secret=secrets.token_urlsafe(32),
            token_endpoint_auth_method="client_secret_post",
            grant_types=["authorization_code"],
            redirect_uris=[url + "callback"],
            scope=SCOPE,
        )
        self.codes, self.claims = {}, {}
        self.callbacks = asyncio.Queue()

    async def get_client(self, client_id):
        return self.client if client_id == self.client.client_id else None

    async def authorize(self, client, params):
        # The synthetic account approves this local test client. The SDK validates
        # the registered redirect URI, response type, scope and S256 method.
        assert params.resource == self.resource and params.scopes == [SCOPE]
        code = secrets.token_urlsafe(32)
        self.codes[code] = AuthorizationCode(
            code=code,
            client_id=client.client_id,
            scopes=params.scopes,
            expires_at=time.time() + 60,
            code_challenge=params.code_challenge,
            redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly,
            resource=params.resource,
        )
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def load_authorization_code(self, client, authorization_code):
        return self.codes.get(authorization_code)

    async def exchange_authorization_code(self, client, authorization_code):
        # Reached only after the SDK has validated the PKCE verifier and the client.
        grant = self.codes.pop(authorization_code.code)
        token = secrets.token_urlsafe(32)
        self.claims[token] = {
            "active": True,
            "iss": self.url,
            "sub": SUBJECT,
            "aud": grant.resource,
            "client_id": client.client_id,
            "exp": int(time.time()) + 300,
            "scope": " ".join(grant.scopes),
        }
        return OAuthToken(access_token=token, expires_in=300, scope=SCOPE)

    async def load_access_token(self, token):
        if token in self.claims:
            return AccessToken(token=token, client_id=self.client.client_id, scopes=[SCOPE])

    async def load_refresh_token(self, client, token):
        return None

    async def revoke_token(self, token):
        self.claims.pop(token.token, None)

    async def introspect(self, request):
        credentials = base64.b64encode(f"chemspace-reader:{self.secret}".encode()).decode()
        if not secrets.compare_digest(
            request.headers.get("authorization", ""), "Basic " + credentials
        ):
            return Response(status_code=401)
        token = (await request.form())["token"]
        return JSONResponse(self.claims.get(token, {"active": False}))

    async def callback(self, request):
        self.callbacks.put_nowait((request.query_params["code"], request.query_params["state"]))
        return Response("Authorization complete")

    def app(self):
        routes = create_auth_routes(
            self,
            AnyHttpUrl(self.url),
            client_registration_options=ClientRegistrationOptions(valid_scopes=[SCOPE]),
            revocation_options=RevocationOptions(enabled=True),
        )
        return Starlette(
            routes=[
                *routes,
                Route("/introspect", self.introspect, methods=["POST"]),
                Route("/callback", self.callback),
            ]
        )


class ClientStore:
    """A pre-registered client and volatile tokens for one MCP client session."""

    def __init__(self, client):
        self.client, self.tokens = client, None

    async def get_client_info(self):
        return self.client

    async def set_client_info(self, client_info):
        self.client = client_info

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens


@asynccontextmanager
async def authorized_client(resource_url, issuer, *, initialize=True):
    """Drive the SDK client through HTTPS discovery, authorization, callback and token exchange."""
    async with httpx.AsyncClient(verify=issuer.ssl_context, trust_env=False) as browser:

        async def redirect(url):
            location = urlsplit(url)
            assert location._replace(query="").geturl() == issuer.url + "authorize"
            parameters = parse_qs(location.query)
            assert parameters["code_challenge_method"] == ["S256"]
            assert len(parameters["code_challenge"][0]) == 43
            assert parameters["state"][0] and parameters["resource"] == [resource_url]
            result = await browser.get(url, follow_redirects=True)
            result.raise_for_status()
            assert str(result.url).split("?")[0] == str(issuer.client.redirect_uris[0])

        auth = OAuthClientProvider(
            resource_url,
            issuer.client,
            ClientStore(issuer.client),
            redirect,
            issuer.callbacks.get,
            timeout=20,
        )
        async with (
            httpx.AsyncClient(auth=auth, verify=issuer.ssl_context, trust_env=False) as http,
            streamable_http_client(resource_url, http_client=http) as (reader, writer, _),
            ClientSession(reader, writer) as session,
        ):
            if initialize:
                await session.initialize()
            yield session


async def _forward(reader, writer, backend):
    """Terminate TLS outside the real HTTP CLI without changing its headers or streaming body."""
    try:
        upstream, target = await asyncio.open_connection("127.0.0.1", backend)
    except OSError:
        writer.close()
        return

    async def relay(source, dest):
        while data := await source.read(65536):
            dest.write(data)
            await dest.drain()

    tasks = [
        asyncio.create_task(relay(reader, target)),
        asyncio.create_task(relay(upstream, writer)),
    ]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        target.close()


@asynccontextmanager
async def oauth_explorer(tmp_path, selection, env=None):
    """Expose the installed, run-pinned CLI and its authorization server on distinct TLS origins."""
    ca_file, key_file = _tls(tmp_path)
    issuer_socket = socket.create_server(("127.0.0.1", 0))
    issuer = Issuer(f"https://127.0.0.1:{issuer_socket.getsockname()[1]}/", ca_file)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(ca_file, key_file)
    tunnel = await asyncio.start_server(
        lambda r, w: _forward(r, w, backend), "127.0.0.1", 0, ssl=tls
    )
    backend = _free_port()
    issuer.resource = f"https://127.0.0.1:{tunnel.sockets[0].getsockname()[1]}/mcp"
    server = uvicorn.Server(
        uvicorn.Config(
            issuer.app(),
            ssl_certfile=str(ca_file),
            ssl_keyfile=str(key_file),
            log_level="error",
            access_log=False,
            lifespan="off",
            ws="none",
        )
    )
    issuer_task = asyncio.create_task(server.serve(sockets=[issuer_socket]))
    environment = {
        **os.environ,
        **(env or {}),
        "SSL_CERT_FILE": str(ca_file),
        "CS_COPILOT_MCP_INTROSPECTION_SECRET": issuer.secret,
    }
    environment.pop("CS_COPILOT_MCP_AUTH_TOKEN", None)
    executable = environment.get("CHEMSPACE_TEST_MCP_SERVER")
    command = [executable] if executable else [sys.executable, "-m", "cs_copilot.mcp"]
    proc = None
    try:
        async with tunnel:
            proc = await asyncio.create_subprocess_exec(
                *command,
                "--transport",
                "streamable-http",
                "--port",
                str(backend),
                "--profile",
                "explorer-readonly",
                "--llm-policy",
                "disabled",
                "--log-level",
                "error",
                "--session-id",
                selection["session_id"],
                "--run-id",
                selection["run_id"],
                "--auth-issuer-url",
                issuer.url,
                "--auth-resource-url",
                issuer.resource,
                "--auth-subject",
                SUBJECT,
                "--auth-scope",
                SCOPE,
                "--auth-introspection-url",
                issuer.url + "introspect",
                "--auth-introspection-client-id",
                "chemspace-reader",
                cwd=tmp_path,
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            async with (
                asyncio.timeout(60),
                httpx.AsyncClient(verify=issuer.ssl_context, trust_env=False) as web,
            ):
                while True:
                    if proc.returncode is not None:
                        _, errors = await proc.communicate()
                        raise RuntimeError(errors.decode(errors="replace")[-1200:])
                    try:
                        if (await web.post(issuer.resource)).status_code == 401:
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(0.1)
            yield issuer.resource, issuer
    finally:
        if proc is not None:
            await _terminate_process(proc)
        server.should_exit = True
        await asyncio.wait_for(issuer_task, 10)
