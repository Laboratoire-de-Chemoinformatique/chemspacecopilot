"""Startup boundaries and protected-resource discovery for the one-run OAuth pilot."""

import asyncio
import shutil
import time

import pytest

pytest.importorskip("mcp.server.fastmcp")

from cs_copilot.mcp import __main__ as launcher
from cs_copilot.mcp.auth import DEFAULT_AUTH_TOKEN_ENV
from cs_copilot.mcp.server import build_server
from cs_copilot.mcp.session import BootstrapConfig, bootstrap
from cs_copilot.workflows import RunContext

_ISSUER = "https://login.example/realms/lab"
_RESOURCE = "https://explorer.example/mcp"
_FLAGS = {
    "--transport": "streamable-http",
    "--profile": "explorer-readonly",
    "--session-id": "lab-session",
    "--run-id": "published-run",
    "--auth-introspection-url": _ISSUER + "/introspect",
    "--auth-issuer-url": _ISSUER,
    "--auth-resource-url": _RESOURCE,
    "--auth-introspection-client-id": "resource-server",
    "--auth-subject": "authorized-subject",
    "--auth-scope": "explorer.read",
}


def _args(changes=None):
    flags = {**_FLAGS, **(changes or {})}
    return [item for key, value in flags.items() if value is not None for item in (key, value)]


@pytest.fixture(autouse=True)
def clean_launcher(monkeypatch, tmp_path):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv(launcher._INTROSPECTION_SECRET_ENV, "fixture-credential")
    monkeypatch.delenv(DEFAULT_AUTH_TOKEN_ENV, raising=False)
    monkeypatch.delenv("CS_COPILOT_MCP_LLM_POLICY", raising=False)
    monkeypatch.setattr(launcher, "load_dotenv", lambda: None)
    monkeypatch.setattr(launcher, "configure_logging", lambda level: None)


@pytest.mark.parametrize(
    ("changes", "extra", "reason"),
    [
        ({"--transport": "stdio"}, [], "streamable-http"),
        ({"--transport": "sse"}, [], "streamable-http"),
        ({"--profile": "standard"}, [], "explorer-readonly"),
        ({"--profile": "explorer"}, [], "explorer-readonly"),
        ({"--session-id": None}, [], "explicit --session-id and --run-id"),
        ({"--run-id": None}, [], "explicit --session-id and --run-id"),
        ({"--session-id": "non canonical"}, [], "session_id"),
        ({"--run-id": " run"}, [], "run_id"),
        ({"--auth-introspection-url": None}, [], "require --auth-introspection-url"),
        ({"--auth-introspection-client-id": None}, [], "--auth-introspection-client-id"),
        ({"--auth-subject": None}, [], "--auth-subject"),
        ({"--auth-issuer-url": None}, [], "--auth-issuer-url"),
        ({"--auth-resource-url": None}, [], "--auth-resource-url"),
        ({"--auth-scope": None}, [], "--auth-scope"),
        ({"--auth-scope": "two scopes"}, [], "scope token"),
        ({"--auth-issuer-url": "http://login.example"}, [], "HTTPS"),
        ({"--auth-resource-url": "http://explorer.example/mcp"}, [], "HTTPS"),
        ({"--auth-introspection-url": "http://login.example/check"}, [], "HTTPS"),
        ({}, ["--disable-dns-rebinding-protection"], "DNS-rebinding"),
        ({}, ["--local-handoffs"], "stdio"),
        ({}, ["--auth-token", "unused"], "static bearer"),
        ({}, ["--auth-token-env", "EMPTY_VARIABLE"], "static bearer"),
        ({}, ["--auth-client-id", "static"], "static bearer"),
        ({}, ["--llm-policy", "agno-model"], "in-process model"),
    ],
)
def test_invalid_configuration_never_bootstraps(
    monkeypatch, tmp_path, capsys, changes, extra, reason
):
    monkeypatch.setenv("SESSION_ID", "environment-session")
    monkeypatch.setenv("CS_COPILOT_RUN_ID", "environment-run")
    monkeypatch.setattr(launcher, "bootstrap", lambda config: pytest.fail("opened a run"))
    with pytest.raises(SystemExit) as rejected:
        launcher.main([*_args(changes), *extra])
    assert rejected.value.code == 2
    error = capsys.readouterr().err
    assert reason in error and "fixture-credential" not in error
    assert not (tmp_path / "workspace").exists()


def test_credentials_are_exclusive_and_opt_in(monkeypatch, capsys):
    monkeypatch.setenv(DEFAULT_AUTH_TOKEN_ENV, "static-fixture")
    with pytest.raises(SystemExit):
        launcher._parse_args(_args())
    error = capsys.readouterr().err
    assert DEFAULT_AUTH_TOKEN_ENV in error and "static-fixture" not in error
    assert launcher._parse_args([]).introspection is None
    with pytest.raises(SystemExit):
        launcher._parse_args(["--transport", "streamable-http"])
    with pytest.raises(SystemExit):
        launcher._parse_args(["--auth-subject", "explicit-configuration"])
    monkeypatch.delenv(launcher._INTROSPECTION_SECRET_ENV)
    assert launcher._parse_args([]).introspection is None
    monkeypatch.delenv(DEFAULT_AUTH_TOKEN_ENV)
    with pytest.raises(SystemExit):
        launcher._parse_args(_args())
    assert launcher._INTROSPECTION_SECRET_ENV in capsys.readouterr().err


@pytest.mark.parametrize("standalone", [False, True])
def test_only_an_existing_run_can_be_served(tmp_path, monkeypatch, standalone):
    from cs_copilot.mcp import server as server_module
    from cs_copilot.workflows.runtime import EventReplayError

    monkeypatch.setattr(server_module, "build_server", lambda *a, **kw: pytest.fail("served a run"))
    with pytest.raises(EventReplayError, match="no events"):
        launcher.main(_args(), explorer_only=standalone)
    assert not (tmp_path / "workspace").exists()


def test_launcher_resumes_exact_selected_session_and_run(monkeypatch, tmp_path):
    from cs_copilot.mcp import server as server_module

    session, run = _FLAGS["--session-id"], _FLAGS["--run-id"]
    RunContext.create("mcp-session", session_id=session, run_id=run)
    monkeypatch.setenv("SESSION_ID", "other-session")
    monkeypatch.setenv("CS_COPILOT_RUN_ID", "other-run")
    captured = {}

    class Server:
        def run(self, transport):
            captured["transport"] = transport

    def capture(ctx, **kwargs):
        captured.update(kwargs)
        assert (ctx.run_context.layout.session_id, ctx.run_context.layout.run_id) == (session, run)
        return Server()

    monkeypatch.setattr(server_module, "build_server", capture)
    launcher.main(_args(), explorer_only=True)
    assert captured["transport"] == "streamable-http"
    assert captured["auth_introspection"].subject == _FLAGS["--auth-subject"]
    assert not captured["auth_token"] and not captured["include_prompts"]
    assert not captured["local_handoffs"] and not captured["enable_agno_team_tool"]
    assert len(list((tmp_path / "workspace").rglob("manifest.json"))) == 1


def test_launcher_rejects_existing_ledger_with_different_run_identity(monkeypatch, tmp_path):
    from cs_copilot.mcp import server as server_module

    session = _FLAGS["--session-id"]
    actual = RunContext.create("mcp-session", session_id=session, run_id="other-run")
    ledger = tmp_path / "workspace" / "sessions" / session / actual.layout.run_root
    misplaced = ledger.with_name(_FLAGS["--run-id"])
    shutil.copytree(ledger, misplaced)
    monkeypatch.setattr(
        server_module, "build_server", lambda *a, **kw: pytest.fail("served an unselected run")
    )
    with pytest.raises(ValueError, match="exact session and run"):
        launcher.main(_args())
    assert len(list((misplaced / "events").glob("*.jsonl"))) == 1


def test_sdk_protected_metadata_and_tool_schemes(monkeypatch):
    import httpx

    from cs_copilot.mcp.context import MCPAgentContext

    profile = "explorer-readonly"
    session_id, run_id = _FLAGS["--session-id"], _FLAGS["--run-id"]
    RunContext.create("mcp-session", session_id=session_id, run_id=run_id)
    ctx = bootstrap(BootstrapConfig(session_id=session_id, run_id=run_id, profile=profile))
    config = launcher._parse_args([*_args(), "--auth-scope", "reports.read"]).introspection
    server = build_server(ctx, profile=profile, auth_introspection=config)

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.streamable_http_app()), base_url=_RESOURCE
        ) as http:
            challenge = await http.post(_RESOURCE)
            assert challenge.status_code == 401
            metadata_url = "https://explorer.example/.well-known/oauth-protected-resource/mcp"
            assert f'resource_metadata="{metadata_url}"' in challenge.headers["www-authenticate"]
            discovery = await http.get(metadata_url)
            assert discovery.status_code == 200
            body = discovery.json()
            assert body["resource"] == _RESOURCE
            assert body["authorization_servers"] == [_ISSUER]
            assert body["scopes_supported"] == ["explorer.read", "reports.read"]
            assert body["bearer_methods_supported"] == ["header"]
            assert "fixture-credential" not in discovery.text
            assert (
                await http.get("https://explorer.example/.well-known/oauth-authorization-server")
            ).status_code == 404

    asyncio.run(request())
    assert server.settings.transport_security.enable_dns_rebinding_protection
    assert "explorer.example" in server.settings.transport_security.allowed_hosts
    with pytest.raises(ValueError, match="Streamable HTTP"):
        asyncio.run(server.run_stdio_async())
    with pytest.raises(ValueError, match="Streamable HTTP"):
        server.sse_app()
    with pytest.raises(ValueError, match="single authentication mode"):
        build_server(ctx, profile=profile, auth_introspection=config, auth_token="mixed")
    with pytest.raises(ValueError, match="explorer-readonly"):
        build_server(ctx, profile="explorer", auth_introspection=config)
    with pytest.raises(ValueError, match="explorer-readonly"):
        build_server(MCPAgentContext(), profile=profile, auth_introspection=config)
    scheme = [{"type": "oauth2", "scopes": ["explorer.read", "reports.read"]}]
    native = asyncio.run(server.list_tools())
    assert len(native) == 5 and all(t.meta == {"securitySchemes": scheme} for t in native)
    monkeypatch.setattr(server, "_supports_explorer_ui", lambda: True)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert tools["explorer_compare_selections"].meta == {
        "securitySchemes": scheme,
        "ui": {"resourceUri": "ui://chemspace/explorer/v1"},
    }
    assert tools["search"].meta == {"securitySchemes": scheme}
    baseline = build_server(ctx, profile=profile, include_prompts=False)
    assert all("securitySchemes" not in (t.meta or {}) for t in asyncio.run(baseline.list_tools()))


def test_stateless_http_authenticates_every_request_and_lists_plain_tools(monkeypatch):
    import httpx

    args = launcher._parse_args([*_args(), "--stateless-http"])
    RunContext.create("mcp-session", session_id=args.session_id, run_id=args.run_id)
    ctx = bootstrap(
        BootstrapConfig(session_id=args.session_id, run_id=args.run_id, profile=args.profile)
    )
    server = build_server(
        ctx,
        profile=args.profile,
        auth_introspection=args.introspection,
        stateless_http=True,
        json_response=True,
    )

    async def issuer_claims(token):
        assert token == "test-access"
        return {
            "active": True,
            "iss": _ISSUER,
            "sub": _FLAGS["--auth-subject"],
            "aud": _RESOURCE,
            "client_id": "reader-app",
            "exp": int(time.time()) + 60,
            "scope": _FLAGS["--auth-scope"],
        }

    monkeypatch.setattr(server._token_verifier, "_introspect", issuer_claims)

    async def check():
        app = server.streamable_http_app()
        async with (
            server.session_manager.run(),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http,
        ):
            request = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}
            headers = {"Accept": "application/json, text/event-stream"}
            reply = await http.post(
                _RESOURCE, json=request, headers={**headers, "Authorization": "Bearer test-access"}
            )
            assert reply.status_code == 200
            assert "Mcp-Session-Id" not in reply.headers
            tools = reply.json()["result"]["tools"]
            assert len(tools) == 5
            assert all(
                tool["_meta"]
                == {"securitySchemes": [{"type": "oauth2", "scopes": ["explorer.read"]}]}
                for tool in tools
            )
            assert (await http.post(_RESOURCE, json=request, headers=headers)).status_code == 401

    asyncio.run(check())
