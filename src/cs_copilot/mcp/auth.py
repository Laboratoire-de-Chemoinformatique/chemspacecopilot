"""Authentication helpers for remote MCP transports."""

from __future__ import annotations

import asyncio
import hmac
import json
import math
import re
import ssl
import time
from dataclasses import dataclass, field
from typing import Annotated, Sequence
from urllib.parse import quote_plus, urlsplit

DEFAULT_AUTH_TOKEN_ENV = "CS_COPILOT_MCP_AUTH_TOKEN"
DEFAULT_AUTH_CLIENT_ID = "cs_copilot-mcp-client"
_SCOPE_TOKEN = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")
_INTROSPECTION_TIMEOUT = 5.0
_MAX_INTROSPECTION_BYTES = 64 * 1024


def is_pinned_https_url(value: str) -> bool:
    """Validate a fixed HTTPS endpoint without credentials, queries or fragments."""
    # In particular, reject backslashes and whitespace before a URL library
    # can normalize them. Pin the exact issuer/resource spelling for claims.
    if not isinstance(value, str) or not value.isascii() or not value.isprintable():
        return False
    if any(ch in value for ch in (" ", "\\", "?", "#")):
        return False
    try:
        url = urlsplit(value)
        return bool(
            url.scheme == "https"
            and url.hostname
            and url.username is None
            and url.password is None
            and re.fullmatch(r"(?:\[[^\[\]]+\]|[a-zA-Z0-9._-]+)(?::[0-9]+)?", url.netloc)
            and url.port != 0
        )
    except ValueError:
        return False


def _printable_value(value: object) -> bool:
    return isinstance(value, str) and value.isprintable() and bool(value.strip())


def _valid_client_id(value: object) -> bool:
    # OAuth client-id is VSCHAR (RFC 6749 Appendix A.1).
    return _printable_value(value) and value.isascii()


@dataclass(frozen=True)
class IntrospectionConfig:
    """Fixed operator configuration for one protected resource and one subject."""

    issuer_url: str
    resource_url: str
    introspection_url: str
    client_id: str
    client_secret: str = field(repr=False)
    subject: str
    required_scopes: Sequence[str]

    def __post_init__(self):
        for name in ("issuer_url", "resource_url", "introspection_url"):
            if not is_pinned_https_url(getattr(self, name)):
                raise ValueError(
                    f"{name} requires an absolute HTTPS URL without userinfo, query or fragment"
                )
        if not _valid_client_id(self.client_id):
            raise ValueError("client_id must be a nonempty printable ASCII string")
        for name in ("client_secret", "subject"):
            if not _printable_value(getattr(self, name)):
                raise ValueError(f"{name} must be a nonempty printable string")
        if not isinstance(self.required_scopes, Sequence) or isinstance(self.required_scopes, str):
            raise ValueError("required_scopes must be a sequence of OAuth scope tokens")
        scopes = tuple(self.required_scopes)
        if not scopes or not all(isinstance(s, str) and _SCOPE_TOKEN.fullmatch(s) for s in scopes):
            raise ValueError("At least one valid OAuth scope token is required")
        object.__setattr__(self, "required_scopes", scopes)


def _json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate introspection response fields")
    return result


def _reject_constant(value):
    raise ValueError("Introspection response contains a non-JSON number")


def _numeric_date(value):
    return type(value) in (int, float) and math.isfinite(value)


class IntrospectionTokenVerifier:
    """RFC 7662 verifier; the SDK enforces required_scopes and issues a 403 if needed."""

    def __init__(self, config: IntrospectionConfig):
        self.config = config
        self._tls = ssl.create_default_context()

    async def _introspect(self, token):
        import httpx

        # RFC 6749 §2.3.1 requires form encoding each credential *before*
        # assembling the Basic header, including literal colons and plus signs.
        auth = httpx.BasicAuth(
            quote_plus(self.config.client_id, safe=""),
            quote_plus(self.config.client_secret, safe=""),
        )
        async with httpx.AsyncClient(
            verify=self._tls,
            trust_env=False,
            follow_redirects=False,
            timeout=_INTROSPECTION_TIMEOUT,
        ) as client:
            async with client.stream(
                "POST",
                self.config.introspection_url,
                auth=auth,
                data={"token": token, "token_type_hint": "access_token"},
                headers={"Accept": "application/json", "Accept-Encoding": "identity"},
            ) as response:
                media_type = (
                    response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
                )
                if (
                    response.status_code != 200
                    or media_type != "application/json"
                    or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                ):
                    return None
                size = response.headers.get("Content-Length")
                if size is not None and not 0 <= int(size) <= _MAX_INTROSPECTION_BYTES:
                    return None
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=8192):
                    if len(data) + len(chunk) > _MAX_INTROSPECTION_BYTES:
                        return None
                    data.extend(chunk)
                return json.loads(
                    data.decode("utf-8"),
                    object_pairs_hook=_json_object,
                    parse_constant=_reject_constant,
                )

    def _access_token(self, token, claims):
        from mcp.server.auth.provider import AccessToken

        if not isinstance(claims, dict) or claims.get("active") is not True:
            return None
        if claims.get("iss") != self.config.issuer_url or claims.get("sub") != self.config.subject:
            return None
        audience = claims.get("aud")
        if isinstance(audience, str):
            audience = [audience]
        if not isinstance(audience, list) or not all(_printable_value(a) for a in audience):
            return None
        if self.config.resource_url not in audience or not _valid_client_id(
            claims.get("client_id")
        ):
            return None
        kind = claims.get("token_type", "Bearer")
        if not isinstance(kind, str) or kind.lower() != "bearer":
            return None
        now, expires = time.time(), claims.get("exp")
        if not _numeric_date(expires) or expires <= now:
            return None
        if "nbf" in claims and (not _numeric_date(claims["nbf"]) or claims["nbf"] > now):
            return None
        scope = claims.get("scope", "")
        if not isinstance(scope, str):
            return None
        granted = scope.split(" ") if scope else []
        if not all(_SCOPE_TOKEN.fullmatch(s) for s in granted):
            return None
        return AccessToken(
            token=token,
            client_id=claims["client_id"],
            scopes=granted,
            expires_at=int(expires),
            resource=self.config.resource_url,
        )

    async def verify_token(self, token: str):
        """Check fresh active status and bound claims. Provider failures deny access."""
        import httpx

        if not _printable_value(token) or not token.isascii() or " " in token:
            return None
        try:
            # Also bound total elapsed time for responses arriving in slow chunks.
            async with asyncio.timeout(_INTROSPECTION_TIMEOUT):
                claims = await self._introspect(token)
            return self._access_token(token, claims)
        except (
            httpx.HTTPError,
            httpx.InvalidURL,
            OSError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            # Exceptions and response bodies may contain tokens or client data.
            return None


@dataclass(frozen=True)
class StaticBearerTokenVerifier:
    """MCP SDK token verifier for a single shared bearer token."""

    expected_token: str
    client_id: str = DEFAULT_AUTH_CLIENT_ID
    scopes: Sequence[str] = field(default_factory=tuple)

    async def verify_token(self, token: str):
        """Return MCP access information when ``token`` matches exactly."""

        if not hmac.compare_digest(token, self.expected_token):
            return None

        from mcp.server.auth.provider import AccessToken

        return AccessToken(
            token=token,
            client_id=self.client_id,
            scopes=list(self.scopes),
        )


def build_auth_settings(
    *,
    issuer_url: str,
    resource_server_url: str,
    required_scopes: Sequence[str] = (),
):
    """Build MCP SDK auth settings for a protected resource server."""

    from mcp.server.auth.settings import AuthSettings

    return AuthSettings(
        issuer_url=issuer_url,
        resource_server_url=resource_server_url,
        required_scopes=list(required_scopes) or None,
    )


def build_introspection_auth_settings(config: IntrospectionConfig):
    """Advertise the same identifiers used for exact issuer and audience comparisons."""
    from mcp.server.auth.settings import AuthSettings
    from pydantic import AnyHttpUrl, TypeAdapter, UrlConstraints

    url_type = AnyHttpUrl
    if hasattr(UrlConstraints, "preserve_empty_path"):
        # Since Pydantic 2.12, preserve an issuer such as https://login.example
        # through SDK metadata serialization without appending a trailing slash.
        url_type = Annotated[AnyHttpUrl, UrlConstraints(preserve_empty_path=True)]
    parse_url = TypeAdapter(url_type).validate_python
    try:
        settings = AuthSettings(
            issuer_url=parse_url(config.issuer_url),
            resource_server_url=parse_url(config.resource_url),
            required_scopes=list(config.required_scopes),
        )
    except ValueError:
        raise ValueError(
            "The SDK could not represent the configured issuer or resource URL"
        ) from None
    if (
        str(settings.issuer_url) != config.issuer_url
        or str(settings.resource_server_url) != config.resource_url
    ):
        raise ValueError(
            "Configure exact issuer and resource URLs that the installed SDK can advertise without normalization"
        )
    return settings
