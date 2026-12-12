import pytest

from cs_copilot.mcp.discovery import _inspect

httpx = pytest.importorskip("httpx")
pytest.importorskip("mcp")

RESOURCE = "https://explorer.example/studies/one/mcp"
ISSUER = "https://login.example/realms/lab"
RESOURCE_METADATA = "https://explorer.example/.well-known/oauth-protected-resource/studies/one/mcp"
ISSUER_METADATA = f"{ISSUER}/.well-known/openid-configuration"


@pytest.fixture
def endpoints():
    return {
        RESOURCE: httpx.Response(
            401,
            headers={
                "WWW-Authenticate": f'Bearer resource_metadata="{RESOURCE_METADATA}"',
                "Set-Cookie": "unused=unneeded; Secure; Path=/",
            },
        ),
        RESOURCE_METADATA: httpx.Response(
            200,
            json={
                "resource": RESOURCE,
                "authorization_servers": [ISSUER],
                "scopes_supported": ["explorer.read"],
            },
        ),
        ISSUER_METADATA: httpx.Response(
            200,
            json={
                "issuer": ISSUER,
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
                "authorization_endpoint": ISSUER + "/authorize",
                "token_endpoint": ISSUER + "/token",
            },
        ),
    }


def inspect(endpoints):
    def serve(request):
        assert request.method == "GET"
        assert "Authorization" not in request.headers and "Cookie" not in request.headers
        return endpoints.get(str(request.url), httpx.Response(404))

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        return _inspect(client, RESOURCE, ISSUER, ["explorer.read"])


@pytest.mark.parametrize("grant_types", [None, ["refresh_token", "authorization_code"]])
def test_discovery_checks_the_issuer_and_scopes_without_credentials(endpoints, grant_types):
    if grant_types is not None:
        metadata = endpoints[ISSUER_METADATA].json()
        endpoints[ISSUER_METADATA] = httpx.Response(
            200, json={**metadata, "grant_types_supported": grant_types}
        )
    result = inspect(endpoints)
    assert result == {
        "ready": True,
        "check": "oauth_discovery",
        "issuer": ISSUER,
        "resource": RESOURCE,
        "resource_metadata_url": RESOURCE_METADATA,
        "issuer_metadata_url": ISSUER_METADATA,
        "scopes_supported": ["explorer.read"],
        "pkce_method": "S256",
    }


@pytest.mark.parametrize(
    ("url", "key", "value", "error"),
    [
        (RESOURCE_METADATA, "resource", "https://explorer.example/studies/two/mcp", "match --url"),
        (RESOURCE_METADATA, "authorization_servers", ["https://wrong.example"], "expected issuer"),
        (RESOURCE_METADATA, "scopes_supported", ["offline_access"], "requested scopes"),
        (ISSUER_METADATA, "issuer", ISSUER + "/", "match --issuer"),
        (ISSUER_METADATA, "grant_types_supported", ["client_credentials"], "authorization_code"),
        (ISSUER_METADATA, "grant_types_supported", [], "authorization_code"),
        (ISSUER_METADATA, "grant_types_supported", None, "authorization_code"),
        (ISSUER_METADATA, "grant_types_supported", "authorization_code", "grant_types_supported"),
        (
            ISSUER_METADATA,
            "grant_types_supported",
            ["authorization_code", 1],
            "grant_types_supported",
        ),
        (ISSUER_METADATA, "code_challenge_methods_supported", ["plain"], "advertise S256"),
        (ISSUER_METADATA, "authorization_endpoint", "http://login.example/code", "HTTPS URL"),
    ],
)
def test_misconfigured_discovery_identifies_the_stage(endpoints, url, key, value, error):
    endpoints[url] = httpx.Response(200, json={**endpoints[url].json(), key: value})
    with pytest.raises(ValueError, match=error):
        inspect(endpoints)


def test_unexpected_metadata_origin_and_redirects_are_not_followed(endpoints):
    endpoints[RESOURCE] = httpx.Response(
        401,
        headers={
            "WWW-Authenticate": 'Bearer resource_metadata="https://unexpected.example/metadata"',
        },
    )
    with pytest.raises(ValueError, match="same origin"):
        inspect(endpoints)
    endpoints[RESOURCE] = httpx.Response(302, headers={"Location": "https://unexpected.example"})
    with pytest.raises(ValueError, match="got 302"):
        inspect(endpoints)


def test_bad_url_is_rejected_before_opening_a_workspace(tmp_path, monkeypatch, capsys):
    from cs_copilot.commands import main

    workspace = tmp_path / "must-not-exist"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    with pytest.raises(SystemExit) as error:
        main(
            [
                "explorer",
                "check-connection",
                "--url",
                "http://example.invalid/mcp",
                "--issuer",
                ISSUER,
            ]
        )
    assert error.value.code == 1
    assert "HTTPS URL" in capsys.readouterr().err
    assert not workspace.exists()
