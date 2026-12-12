"""Entry points for the cs_copilot MCP server.

Run local stdio clients with::

    cscopilot-mcp [--profile PROFILE] [--session-id SID] [--workflow-slug SLUG]

Run a remote HTTP endpoint for ChatGPT / browser-hosted MCP clients with::

    cscopilot-mcp-serve --host 127.0.0.1 --port 8000
    cscopilot-mcp --transport streamable-http --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence
from urllib.parse import quote

from dotenv import load_dotenv

from cs_copilot.explorer import DEFAULT_LOCAL_WORKSPACE

from .auth import DEFAULT_AUTH_CLIENT_ID, DEFAULT_AUTH_TOKEN_ENV
from .lazy import require_mcp
from .profiles import MCPProfileError, profile_names, validate_local_handoffs
from .session import BootstrapConfig, apply_session_id, bootstrap, configure_logging

_TRANSPORTS = ("stdio", "sse", "streamable-http")
_LLM_POLICIES = ("external", "agno-model", "disabled")
_EXPLORER_PROFILES = ("explorer", "explorer-readonly")
_INTROSPECTION_SECRET_ENV = "CS_COPILOT_MCP_INTROSPECTION_SECRET"


def _parse_args(
    argv: Sequence[str] | None,
    *,
    default_transport: str = "stdio",
    prog: str = "cscopilot-mcp",
    explorer_only: bool = False,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Serve ChemSpace Explorer tools and run-scoped artifacts to external MCP clients."
            if explorer_only
            else "cs_copilot MCP server. Exposes cs_copilot toolkits, "
            "prompts, and run-scoped artifacts to external MCP clients over "
            "stdio, SSE, or streamable HTTP."
        ),
    )
    handoffs = parser.add_mutually_exclusive_group()
    handoffs.add_argument(
        "--local-handoffs",
        action="store_true",
        help="Share or open explicit saved selection handles with other local stdio Explorer clients.",
    )
    handoffs.add_argument(
        "--local-handoffs-if-explorer",
        action="store_true",
        help="Enable local stdio handoffs only when the selected profile is an Explorer profile.",
    )
    parser.add_argument(
        "--transport",
        default=default_transport,
        choices=_TRANSPORTS,
        help=(
            "MCP transport to serve. Use stdio for local clients such as Codex "
            "or Claude Code; use streamable-http or sse for ChatGPT remote apps."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for HTTP transports. Use 0.0.0.0 only behind trusted access control.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for HTTP transports.",
    )
    parser.add_argument(
        "--mount-path",
        default="/",
        help="Mount path used when composing SSE message endpoints.",
    )
    parser.add_argument(
        "--sse-path",
        default="/sse",
        help="SSE endpoint path for --transport sse.",
    )
    parser.add_argument(
        "--message-path",
        default="/messages/",
        help="SSE client message endpoint path for --transport sse.",
    )
    parser.add_argument(
        "--streamable-http-path",
        default="/mcp",
        help="HTTP endpoint path for --transport streamable-http.",
    )
    parser.add_argument(
        "--json-response",
        action="store_true",
        help="Use JSON responses instead of SSE streams for streamable HTTP where supported.",
    )
    parser.add_argument(
        "--stateless-http",
        action="store_true",
        help="Create a fresh streamable-HTTP transport per request.",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help=(
            "Host header allowed by MCP DNS-rebinding protection. Supply the "
            "public HTTPS host when serving behind a reverse proxy. Can be "
            "supplied multiple times."
        ),
    )
    parser.add_argument(
        "--allowed-origin",
        action="append",
        default=[],
        help=(
            "Origin header allowed by MCP DNS-rebinding protection. Supply the "
            "browser/client origin, for example https://chatgpt.com. Can be "
            "supplied multiple times."
        ),
    )
    parser.add_argument(
        "--disable-dns-rebinding-protection",
        action="store_true",
        help=(
            "Disable MCP DNS-rebinding protection. Use only behind a trusted "
            "proxy or tunnel that performs equivalent Host/Origin checks."
        ),
    )
    parser.add_argument(
        "--auth-token-env",
        default=None,
        help=(
            "Environment variable containing a bearer token required by HTTP "
            "transports. Leave unset for no built-in bearer auth."
        ),
    )
    parser.add_argument(
        "--auth-token",
        default=None,
        help=(
            "Bearer token required by HTTP transports. Prefer --auth-token-env "
            "so the token is not visible in process listings."
        ),
    )
    parser.add_argument(
        "--auth-client-id",
        default=None,
        help="Client id exposed to the MCP SDK after bearer-token verification.",
    )
    parser.add_argument(
        "--auth-scope",
        action="append",
        default=[],
        help="Required bearer-token scope. Can be supplied multiple times.",
    )
    parser.add_argument(
        "--auth-issuer-url",
        default=None,
        help="Issuer URL advertised in MCP protected-resource metadata.",
    )
    parser.add_argument(
        "--auth-resource-url",
        default=None,
        help="Public MCP resource URL advertised in auth metadata.",
    )
    parser.add_argument(
        "--auth-introspection-url",
        help="Serve one existing read-only run over Streamable HTTP using this HTTPS OAuth introspection endpoint.",
    )
    parser.add_argument(
        "--auth-introspection-client-id",
        help=f"Confidential client id at the introspection endpoint. Set its secret in {_INTROSPECTION_SECRET_ENV}.",
    )
    parser.add_argument(
        "--auth-subject",
        help="Exact issuer subject authorized to read the selected run.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session id used as the storage prefix. Defaults to the SESSION_ID "
        "env var if set, otherwise auto-generated.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Resume an existing v2 workflow run instead of creating a new run.",
    )
    parser.add_argument(
        "--default-workspace",
        metavar="PATH",
        default=DEFAULT_LOCAL_WORKSPACE if explorer_only else None,
        help="Absolute local data directory used by this launcher when CHEMSPACE_WORKSPACE is unset.",
    )
    parser.add_argument(
        "--profile",
        default=os.getenv("CS_COPILOT_MCP_PROFILE") or None,
        choices=profile_names(),
        metavar="{explorer,explorer-readonly}" if explorer_only else None,
        help=(
            "Select the writable or read-only Explorer tool profile."
            if explorer_only
            else "Strict MCP tool allowlist. The standard profile exposes all stable workflow tools; domain profiles expose narrower surfaces."
        ),
    )
    parser.add_argument(
        "--default-profile",
        default="explorer" if explorer_only else "standard",
        choices=profile_names(),
        metavar="{explorer,explorer-readonly}" if explorer_only else None,
        help="Launcher fallback used when neither --profile nor CS_COPILOT_MCP_PROFILE selects a profile.",
    )
    parser.add_argument(
        "--workflow-slug",
        default=None,
        help=(
            "Use mcp-session for standalone Explorer runs."
            if explorer_only
            else "Workflow contract selected for this run. Startup fails when it is "
            "unknown or incompatible with --profile."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error"),
        help="Logger level for the MCP process (logs to stderr).",
    )
    parser.add_argument(
        "--llm-policy",
        default=os.getenv("CS_COPILOT_MCP_LLM_POLICY", "external"),
        choices=_LLM_POLICIES,
        metavar="{external,disabled}" if explorer_only else None,
        help=(
            "Choose external or disabled reasoning for the Explorer client."
            if explorer_only
            else "MCP LLM behavior. 'external' stores pending LLM tasks for the MCP "
            "client to complete; 'agno-model' loads only the configured Agno "
            "model for in-process toolkit LLM calls; 'disabled' rejects "
            "LLM-dependent work."
        ),
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Skip registering MCP tools (useful for prompt/resource debugging).",
    )
    parser.add_argument(
        "--no-chatgpt-compat",
        action="store_true",
        help="Skip the read-only ChatGPT-compatible search/fetch tools.",
    )
    parser.add_argument(
        "--no-prompts",
        action="store_true",
        help="Skip registering MCP prompts.",
    )
    parser.add_argument(
        "--no-resources",
        action="store_true",
        help="Skip exposing session artifacts as MCP resources.",
    )
    parser.add_argument(
        "--enable-agno-team-tool",
        action="store_true",
        help=(
            argparse.SUPPRESS
            if explorer_only
            else "Register the private agno_team_run delegation tool (standard "
            "profile, --llm-policy agno-model). Use only for trusted clients; "
            "default MCP mode keeps Agno reasoning disabled."
        ),
    )
    args = parser.parse_args(argv)
    if args.profile is None:
        args.profile = args.default_profile
    args.introspection = _introspection_config(parser, args)
    # An existing non-OAuth launcher may inherit its run and static bearer options.
    if args.run_id is None:
        args.run_id = os.getenv("CS_COPILOT_RUN_ID") or None
    if args.auth_token_env is None:
        args.auth_token_env = DEFAULT_AUTH_TOKEN_ENV
    if args.auth_client_id is None:
        args.auth_client_id = DEFAULT_AUTH_CLIENT_ID
    if args.local_handoffs or args.local_handoffs_if_explorer:
        try:
            args.local_handoffs = validate_local_handoffs(
                args.profile, args.transport, if_explorer=args.local_handoffs_if_explorer
            )
        except MCPProfileError as exc:
            parser.error(str(exc))
    if args.local_handoffs and args.default_workspace is None:
        from cs_copilot.storage.client import LOCAL_STORAGE_ROOT

        # Keep the full server's established workspace when opting an existing
        # run into handoffs, with an unambiguous absolute path in the grant.
        args.default_workspace = str(LOCAL_STORAGE_ROOT.absolute())
    if args.default_workspace is not None:
        workspace = Path(os.getenv("CHEMSPACE_WORKSPACE") or args.default_workspace).expanduser()
        if not workspace.is_absolute():
            parser.error(
                "CHEMSPACE_WORKSPACE or --default-workspace must name an absolute directory"
            )
        args.default_workspace = str(workspace)
    if explorer_only:
        if os.getenv("USE_S3", "").strip().lower() in {"true", "1", "yes", "on"}:
            parser.error(
                "The standalone server uses local storage. Set USE_S3=false for a local workspace, "
                "or use the full cscopilot-mcp installation for S3."
            )
        if args.profile not in _EXPLORER_PROFILES:
            parser.error(
                "The standalone server supports only explorer and explorer-readonly profiles."
            )
        if args.enable_agno_team_tool or args.llm_policy not in {"external", "disabled"}:
            parser.error(
                "The standalone server supports external or disabled LLM policy and cannot run an Agno team."
            )
        if args.workflow_slug not in (None, "mcp-session"):
            parser.error(
                "The standalone server supports only mcp-session runs. Use cscopilot-mcp for catalog workflows."
            )
        # The ad hoc session is implicit and has no catalog entry to load.
        args.workflow_slug = None
    if args.enable_agno_team_tool:
        if args.llm_policy != "agno-model":
            parser.error("--enable-agno-team-tool requires --llm-policy agno-model")
        if args.profile != "standard":
            parser.error("--enable-agno-team-tool is only available with --profile standard")
    return args


def _introspection_config(parser: argparse.ArgumentParser, args: argparse.Namespace):
    secret = os.getenv(_INTROSPECTION_SECRET_ENV)
    if args.auth_introspection_url is None:
        if (
            args.auth_introspection_client_id is not None
            or args.auth_subject is not None
            or (secret and args.transport != "stdio")
        ):
            parser.error(
                "OAuth introspection credentials and --auth-subject require --auth-introspection-url"
            )
        return None
    if (
        args.auth_token is not None
        or args.auth_token_env is not None
        or args.auth_client_id is not None
        or os.getenv(DEFAULT_AUTH_TOKEN_ENV)
    ):
        parser.error(
            f"OAuth introspection cannot be combined with static bearer authentication. "
            f"Unset {DEFAULT_AUTH_TOKEN_ENV} and remove --auth-token, --auth-token-env or --auth-client-id."
        )
    if args.transport != "streamable-http" or args.profile != "explorer-readonly":
        parser.error(
            "OAuth introspection requires --transport streamable-http and --profile explorer-readonly"
        )
    if args.disable_dns_rebinding_protection:
        parser.error("OAuth introspection requires enabled DNS-rebinding protection")
    if args.llm_policy not in {"external", "disabled"} or args.enable_agno_team_tool:
        parser.error("OAuth introspection cannot enable an in-process model or Agno team")
    if not args.session_id or not args.run_id:
        parser.error(
            "OAuth introspection requires explicit --session-id and --run-id for an existing run"
        )
    if not all(
        (
            args.auth_issuer_url,
            args.auth_resource_url,
            args.auth_introspection_client_id,
            args.auth_subject,
            args.auth_scope,
            secret,
        )
    ):
        parser.error(
            "OAuth introspection requires --auth-issuer-url, --auth-resource-url, "
            f"--auth-introspection-client-id, --auth-subject, --auth-scope and {_INTROSPECTION_SECRET_ENV}"
        )
    from cs_copilot.storage.layout import validate_identifier

    from .auth import IntrospectionConfig, build_introspection_auth_settings

    try:
        for key in ("session_id", "run_id"):
            value = getattr(args, key)
            if validate_identifier(value, field=key) != value:
                raise ValueError(f"{key} cannot contain surrounding whitespace")
        config = IntrospectionConfig(
            issuer_url=args.auth_issuer_url,
            resource_url=args.auth_resource_url,
            introspection_url=args.auth_introspection_url,
            client_id=args.auth_introspection_client_id,
            client_secret=secret,
            subject=args.auth_subject,
            required_scopes=tuple(args.auth_scope),
        )
        build_introspection_auth_settings(config)
    except ValueError as exc:
        parser.error(str(exc))
    return config


def main(
    argv: Sequence[str] | None = None,
    *,
    default_transport: str = "stdio",
    prog: str = "cscopilot-mcp",
    explorer_only: bool = False,
) -> None:
    """Run the MCP server. Blocks until the client disconnects."""

    load_dotenv()
    require_mcp()
    args = _parse_args(
        argv, default_transport=default_transport, prog=prog, explorer_only=explorer_only
    )
    if args.default_workspace is not None:
        os.environ["CHEMSPACE_WORKSPACE"] = args.default_workspace

    config = BootstrapConfig(
        session_id=args.session_id,
        run_id=args.run_id,
        # On resume, require the existing run to belong to the supported session type.
        workflow_slug="mcp-session" if explorer_only and args.run_id else args.workflow_slug,
        profile=args.profile,
        log_level=args.log_level,
        llm_policy=args.llm_policy,
    )
    configure_logging(config.log_level)
    apply_session_id(config.session_id)
    ctx = bootstrap(config)
    if args.introspection is not None:
        layout = ctx.run_context.layout
        if (layout.session_id, layout.run_id) != (config.session_id, config.run_id):
            raise ValueError(
                "OAuth introspection requires the exact session and run selected at startup"
            )

    auth_token = None
    if args.transport != "stdio" and args.introspection is None:
        auth_token = args.auth_token or os.getenv(args.auth_token_env)

    # Import build_server only after bootstrap so storage / context vars are
    # set up before any toolkit / FastMCP module is touched.
    from .server import build_server

    server = build_server(
        ctx,
        profile=args.profile,
        workflow_slug=args.workflow_slug,
        include_tools=not args.no_tools,
        include_chatgpt_compat=not args.no_chatgpt_compat,
        include_prompts=not (explorer_only or args.introspection or args.no_prompts),
        include_resources=not args.no_resources,
        local_handoffs=args.local_handoffs,
        enable_agno_team_tool=args.enable_agno_team_tool,
        host=args.host,
        port=args.port,
        mount_path=args.mount_path,
        sse_path=args.sse_path,
        message_path=args.message_path,
        streamable_http_path=args.streamable_http_path,
        json_response=args.json_response,
        stateless_http=args.stateless_http,
        log_level=args.log_level,
        auth_token=auth_token,
        auth_introspection=args.introspection,
        auth_token_client_id=args.auth_client_id,
        auth_token_scopes=args.auth_scope,
        auth_issuer_url=args.auth_issuer_url,
        auth_resource_url=args.auth_resource_url or _default_auth_resource_url(args),
        allowed_hosts=args.allowed_host,
        allowed_origins=args.allowed_origin,
        disable_dns_rebinding_protection=args.disable_dns_rebinding_protection,
    )

    if args.transport == "sse":
        server.run("sse", mount_path=args.mount_path)
    else:
        server.run(args.transport)


def _default_auth_resource_url(args: argparse.Namespace) -> str | None:
    if args.transport == "stdio":
        return None
    path = args.sse_path if args.transport == "sse" else args.streamable_http_path
    host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    quoted_path = quote(path if path.startswith("/") else f"/{path}", safe="/")
    return f"http://{host}:{args.port}{quoted_path}"


def serve_main(argv: Sequence[str] | None = None) -> None:
    """Entry point for ``cscopilot-mcp-serve`` remote HTTP serving."""

    main(argv, default_transport="streamable-http", prog="cscopilot-mcp-serve")


if __name__ == "__main__":
    main()
