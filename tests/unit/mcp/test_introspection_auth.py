"""RFC 7662 request binding, metadata and fail-closed provider behavior."""

import asyncio
import base64
import json
import logging
import ssl
import time
from dataclasses import replace
from urllib.parse import parse_qs

import pytest

from cs_copilot.mcp import auth

httpx = pytest.importorskip("httpx")
pytest.importorskip("mcp")


@pytest.fixture
def config():
    return auth.IntrospectionConfig(
        issuer_url="https://login.example/",
        resource_url="https://service.example/mcp",
        introspection_url="https://login.example/private/introspect",
        client_id="local:server+ id",
        client_secret="demo:p+ss&%",
        subject="private-demo-user",
        required_scopes=["explorer.read"],
    )


@pytest.fixture
def claims(config):
    return {
        "active": True,
        "iss": config.issuer_url,
        "sub": config.subject,
        "aud": config.resource_url,
        "exp": time.time() + 60,
        "client_id": "registered-client",
        "scope": "explorer.read standard",
    }


def mock_provider(monkeypatch, handler):
    # Mock just the HTTPS transport. The real HTTPX client still constructs its
    # Basic auth header, form, timeout, redirect policy and streaming response.
    async def send(transport, request):
        return await handler(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)


def test_basic_auth_and_revocation_are_checked_for_each_request(
    config, claims, monkeypatch, caplog
):
    seen = []
    access = "simulated.opaque+token"

    async def provider(request):
        assert request.method == "POST" and str(request.url) == config.introspection_url
        assert request.headers["Content-Type"] == "application/x-www-form-urlencoded"
        assert request.headers["Accept"] == "application/json"
        assert request.headers["Accept-Encoding"] == "identity"
        scheme, encoded = request.headers["Authorization"].split(" ")
        assert scheme == "Basic"
        assert base64.b64decode(encoded) == b"local%3Aserver%2B+id:demo%3Ap%2Bss%26%25"
        fields = parse_qs((await request.aread()).decode(), strict_parsing=True)
        assert fields == {"token": [access], "token_type_hint": ["access_token"]}
        seen.append(1)
        return httpx.Response(200, json=claims if len(seen) == 1 else {"active": False})

    mock_provider(monkeypatch, provider)
    verifier = auth.IntrospectionTokenVerifier(config)
    assert verifier._tls.check_hostname and verifier._tls.verify_mode == ssl.CERT_REQUIRED
    with caplog.at_level(logging.DEBUG):
        allowed = asyncio.run(verifier.verify_token(access))
        denied = asyncio.run(verifier.verify_token(access))
    assert len(seen) == 2 and denied is None
    assert allowed.token == access and allowed.client_id == "registered-client"
    assert allowed.resource == config.resource_url and allowed.scopes == [
        "explorer.read",
        "standard",
    ]
    assert allowed.expires_at == int(claims["exp"])
    assert access not in caplog.text and config.client_secret not in caplog.text
    assert config.client_secret not in repr(config) and config.client_secret not in repr(verifier)


@pytest.mark.parametrize(
    "changes",
    [
        {"active": False},
        {"active": 1},
        {"active": "true"},
        {"sub": "another"},
        {"iss": "https://login.example"},
        {"aud": "https://service.example/"},
        {"aud": ["https://other.example", None]},
        {"aud": []},
        {"aud": {"resource": "unused"}},
        {"exp": 0},
        {"exp": "9999999999"},
        {"exp": True},
        {"exp": None},
        {"exp": float("nan")},
        {"nbf": float("inf")},
        {"nbf": None},
        {"nbf": "0"},
        {"nbf": time.time() + 999999},
        {"client_id": ""},
        {"client_id": "\nclient"},
        {"client_id": "   "},
        {"client_id": "á"},
        {"scope": ["explorer.read"]},
        {"scope": "read\twrite"},
        {"scope": r"read\write"},
        {"scope": 'r"ead'},
        {"scope": "two  spaces"},
        {"scope": None},
        {"token_type": "mac"},
        {"token_type": None},
    ],
)
def test_unbound_or_malformed_claims_are_denied(config, claims, changes, monkeypatch):
    async def introspect(self, token):
        return {**claims, **changes}

    monkeypatch.setattr(auth.IntrospectionTokenVerifier, "_introspect", introspect)
    assert asyncio.run(auth.IntrospectionTokenVerifier(config).verify_token("fixture")) is None


@pytest.mark.parametrize("missing", ["active", "sub", "iss", "aud", "exp", "client_id"])
def test_required_claims_cannot_be_absent(config, claims, missing):
    claims.pop(missing)
    assert auth.IntrospectionTokenVerifier(config)._access_token("fixture", claims) is None


@pytest.mark.parametrize("scope,expected", [(None, []), ("", []), ("other.read", ["other.read"])])
def test_valid_but_insufficient_scopes_are_passed_to_sdk_as_granted(
    config, claims, scope, expected
):
    claims.update(aud=["another-service", config.resource_url], nbf=0, token_type="bearer")
    if scope is None:
        del claims["scope"]
    else:
        claims["scope"] = scope
    allowed = auth.IntrospectionTokenVerifier(config)._access_token("fixture", claims)
    assert allowed.scopes == expected
    assert auth.build_introspection_auth_settings(config).required_scopes == ["explorer.read"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("issuer_url", "http://login.example"),
        ("issuer_url", "https://user@login.example"),
        ("issuer_url", "https://login.example?"),
        ("resource_url", "https://service.example/#fragment"),
        ("resource_url", "https://service.example:0/mcp"),
        ("introspection_url", "https://"),
        ("introspection_url", "https://[::1]extra/example"),
        ("introspection_url", "https://e.example:bad"),
        ("introspection_url", "https://example.test/path with spaces"),
        ("introspection_url", "relative/path"),
        ("client_id", ""),
        ("subject", "\nname"),
        ("client_secret", " "),
        ("required_scopes", []),
        ("required_scopes", "explorer.read"),
        ("required_scopes", ["a", "b c"]),
    ],
)
def test_invalid_configuration_raises_without_echoing_values(config, name, value):
    with pytest.raises(ValueError) as exc:
        replace(config, **{name: value})
    assert config.client_secret not in str(exc.value)
    if "https:" in str(value):
        assert value not in str(exc.value)


def test_metadata_pins_match_verifier_claims_including_bare_issuer(config):
    from mcp.shared.auth import ProtectedResourceMetadata
    from pydantic import UrlConstraints

    config = replace(config, issuer_url="https://login.example")
    if not hasattr(UrlConstraints, "preserve_empty_path"):
        with pytest.raises(ValueError, match="without normalization"):
            auth.build_introspection_auth_settings(config)
        return
    settings = auth.build_introspection_auth_settings(config)
    published = ProtectedResourceMetadata(
        resource=settings.resource_server_url,
        authorization_servers=[settings.issuer_url],
        scopes_supported=settings.required_scopes,
    ).model_dump(mode="json")
    assert published["authorization_servers"] == [config.issuer_url]
    assert published["resource"] == config.resource_url


def test_normalized_identity_is_rejected_before_advertising_it(config):
    with pytest.raises(ValueError, match="without normalization"):
        auth.build_introspection_auth_settings(
            replace(config, resource_url="https://SERVICE.example/mcp")
        )


@pytest.mark.parametrize(
    "kind",
    [
        "offline",
        "redirect",
        "denied",
        "unavailable",
        "not-json",
        "malformed",
        "not-object",
        "duplicate-claim",
        "non-json-number",
        "compressed",
        "declared-too-large",
        "chunked-too-large",
        "deadline",
    ],
)
def test_provider_failures_do_not_authenticate_or_follow_another_url(
    config, claims, monkeypatch, kind
):
    seen = []

    async def provider(request):
        seen.append(str(request.url))
        headers = {"Content-Type": "application/json"}
        if kind == "offline":
            raise httpx.ConnectError("simulated unavailable provider")
        if kind == "deadline":
            await asyncio.sleep(1)
        if kind == "redirect":
            return httpx.Response(307, headers={"Location": "https://other.example/"})
        if kind in ("denied", "unavailable"):
            return httpx.Response(401 if kind == "denied" else 503, json=claims)
        body = json.dumps(claims).encode()
        if kind == "not-json":
            headers["Content-Type"] = "text/plain"
        elif kind == "malformed":
            body = b"{"
        elif kind == "not-object":
            body = b"[]"
        elif kind == "duplicate-claim":
            body = body.replace(b'"active": true', b'"active": false, "active": true')
        elif kind == "non-json-number":
            body = body.replace(b'"active": true', b'"extra": NaN, "active": true')
        elif kind == "compressed":
            headers["Content-Encoding"] = "gzip"
            return httpx.Response(200, headers=headers, stream=httpx.ByteStream(b"unused"))
        elif kind == "declared-too-large":
            headers["Content-Length"] = str(auth._MAX_INTROSPECTION_BYTES + 1)
        elif kind == "chunked-too-large":
            body += b" " * auth._MAX_INTROSPECTION_BYTES
            return httpx.Response(200, headers=headers, stream=httpx.ByteStream(body))
        return httpx.Response(200, headers=headers, content=body)

    if kind == "deadline":
        monkeypatch.setattr(auth, "_INTROSPECTION_TIMEOUT", 0.05)
    mock_provider(monkeypatch, provider)
    result = asyncio.run(auth.IntrospectionTokenVerifier(config).verify_token("fixture"))
    assert result is None and seen == [config.introspection_url]
