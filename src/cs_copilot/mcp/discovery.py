"""Inspect a private Explorer installation's public OAuth metadata before signing in."""

import json
import ssl
from urllib.parse import urlsplit

from .auth import is_pinned_https_url


def _https_origin(url):
    if not is_pinned_https_url(url):
        raise ValueError("Use an absolute HTTPS URL without credentials, a query or a fragment.")
    parts = urlsplit(url)
    return parts.hostname.lower(), parts.port or 443


def _metadata(client, url, *, allow_missing=False):
    # Even same-host discovery needs only public documents.
    client.cookies.clear()
    with client.stream("GET", url, headers={"Accept": "application/json"}) as response:
        if allow_missing and response.status_code in (404, 410):
            return None
        if response.status_code != 200:
            raise ValueError(f"Metadata at {url} returned HTTP {response.status_code}.")
        body = bytearray()
        for chunk in response.iter_bytes(chunk_size=8192):
            body.extend(chunk)
            if len(body) > 256 * 1024:
                raise ValueError(f"Metadata at {url} exceeds 256 KiB.")
    try:
        metadata = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise ValueError(f"Metadata at {url} must be a JSON object.") from None
    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata at {url} must be a JSON object.")
    return metadata


def _inspect(client, resource, issuer, scopes):
    from mcp.client.auth.utils import (
        build_oauth_authorization_server_metadata_discovery_urls,
        extract_resource_metadata_from_www_auth,
    )

    origin = _https_origin(resource)
    _https_origin(issuer)
    with client.stream("GET", resource, headers={"Accept": "text/event-stream"}) as response:
        if response.status_code != 401:
            raise ValueError(
                f"Expected a private MCP endpoint to return HTTP 401, got {response.status_code}."
            )
        challenge = response.headers.get("WWW-Authenticate", "")
        if not challenge.lower().startswith("bearer "):
            raise ValueError("The MCP endpoint must return a Bearer authentication challenge.")
        resource_metadata_url = extract_resource_metadata_from_www_auth(response)
    if not resource_metadata_url or _https_origin(resource_metadata_url) != origin:
        raise ValueError(
            "Check the public resource URL and proxy routing. The ChemSpace challenge must identify its HTTPS metadata on the same origin."
        )
    protected = _metadata(client, resource_metadata_url)
    if protected.get("resource") != resource:
        raise ValueError("The resource advertised in protected metadata must match --url exactly.")
    servers = protected.get("authorization_servers")
    if not isinstance(servers, list) or issuer not in servers:
        raise ValueError("The expected issuer is missing from the protected resource metadata.")
    advertised_scopes = protected.get("scopes_supported", [])
    if not isinstance(advertised_scopes, list) or not all(
        isinstance(s, str) for s in advertised_scopes
    ):
        raise ValueError("Unexpected scopes_supported in protected resource metadata.")
    if missing := set(scopes) - set(advertised_scopes):
        raise ValueError(
            f"Explorer does not advertise the requested scopes: {', '.join(sorted(missing))}"
        )

    for url in build_oauth_authorization_server_metadata_discovery_urls(issuer, resource):
        metadata = _metadata(client, url, allow_missing=True)
        if metadata is not None:
            break
    else:
        raise ValueError("No OAuth or OpenID Connect discovery document was found for --issuer.")
    if metadata.get("issuer") != issuer:
        raise ValueError(
            "The issuer in the authorization server metadata must match --issuer exactly."
        )
    # RFC 8414 §2 defaults an omitted grant list to authorization_code and implicit.
    grants = metadata.get("grant_types_supported", ["authorization_code", "implicit"])
    if (
        not isinstance(grants, list)
        or not all(isinstance(grant, str) for grant in grants)
        or "authorization_code" not in grants
    ):
        raise ValueError(
            "The issuer must include authorization_code in grant_types_supported when provided."
        )
    for key, required in (
        ("response_types_supported", "code"),
        ("code_challenge_methods_supported", "S256"),
    ):
        values = metadata.get(key)
        if not isinstance(values, list) or required not in values:
            raise ValueError(f"The issuer metadata must advertise {required} in {key}.")
    for field in ("authorization_endpoint", "token_endpoint"):
        endpoint = metadata.get(field)
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError(f"The issuer metadata must include {field}.")
        # OAuth endpoints may carry a query string; never request them in a discovery check.
        if "#" in endpoint:
            raise ValueError(
                f"The advertised {field} must be an HTTPS endpoint without a fragment."
            )
        _https_origin(endpoint.split("?", 1)[0])
    return {
        "ready": True,
        "check": "oauth_discovery",
        "resource": resource,
        "resource_metadata_url": resource_metadata_url,
        "issuer": issuer,
        "issuer_metadata_url": url,
        "scopes_supported": advertised_scopes,
        "pkce_method": "S256",
    }


def check_connection(resource, issuer, scopes):
    """Verify discovery over TLS without sending an access token or opening a run."""
    try:
        import httpx

        with httpx.Client(
            verify=ssl.create_default_context(), trust_env=False, timeout=8, follow_redirects=False
        ) as client:
            return _inspect(client, resource, issuer, scopes)
    except ImportError:
        raise ValueError(
            "Install the package with its [mcp] extra to check OAuth discovery."
        ) from None
    except httpx.HTTPError as exc:
        raise ValueError(
            f"Could not reach the configured HTTPS service. Check the hostname, proxy routes and trusted CA ({type(exc).__name__})."
        ) from None
