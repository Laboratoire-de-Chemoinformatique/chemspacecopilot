"""FastMCP server wiring for cs_copilot.

This is the only module that imports ``mcp.server.fastmcp``.  Profile
selection filters the deterministic MCP surface; the external MCP client
remains the reasoning layer.
"""

from __future__ import annotations

import logging
from typing import Any, Callable
from urllib.parse import quote

from .context import MCPAgentContext
from .lazy import require_mcp

logger = logging.getLogger(__name__)

_LOCAL_ALLOWED_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")
_LOCAL_ALLOWED_ORIGINS = ("http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*")

SERVER_INSTRUCTIONS = (
    "cs_copilot MCP: external MCP client is the reasoning layer/supervisor. "
    "Do not invoke the Agno team unless agno_team_run is enabled. Start mcp_bootstrap; "
    "use cs_copilot_mcp_workflow (cs_copilot_workflow is legacy). Fetch workflow/skills; "
    "workflow_start_run; start each task before tools. Run "
    "chembl_prepare_retrieval / chemspace_plan_analysis before writes; ask questions, "
    "never infer targets/datasets. Use run resources, session_*, llm_* for "
    "needs_external_llm, chembl_retrieval_judge. Review write actions."
)

EXPLORER_INSTRUCTIONS = {
    "explorer": (
        "Explore the active run using explorer_import_dataset then explorer_open_map. "
        "Pass each input as {text: UTF-8 content} or {artifact_ref: current-run URI}. "
        "Use explorer_inspect_view to retrieve source records and page with cursor and limit. "
        "Save, reopen, compare or export selections using the canonical references in data."
    ),
    "explorer-readonly": (
        "Inspect the active run with explorer_inspect_view, explorer_get_selection and "
        "explorer_compare_selections. Use the current run's canonical map or selection "
        "references. Page through original records with cursor and limit."
    ),
}


def build_server(
    ctx: MCPAgentContext,
    *,
    profile: str = "standard",
    workflow_slug: str | None = None,
    include_tools: bool = True,
    include_chatgpt_compat: bool = True,
    include_prompts: bool = True,
    include_resources: bool = True,
    enable_agno_team_tool: bool = False,
    host: str = "127.0.0.1",
    port: int = 8000,
    mount_path: str = "/",
    sse_path: str = "/sse",
    message_path: str = "/messages/",
    streamable_http_path: str = "/mcp",
    json_response: bool = False,
    stateless_http: bool = False,
    log_level: str = "INFO",
    auth_token: str | None = None,
    auth_token_client_id: str = "cs_copilot-mcp-client",
    auth_token_scopes: list[str] | None = None,
    auth_issuer_url: str | None = None,
    auth_resource_url: str | None = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
    disable_dns_rebinding_protection: bool = False,
) -> Any:
    """Create a FastMCP server restricted to one validated profile."""

    from .profiles import get_profile, validate_workflow_profile

    selected_profile = get_profile(profile)
    if workflow_slug:
        validate_workflow_profile(selected_profile, workflow_slug)
    require_mcp()

    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.prompts.base import Prompt
    from mcp.server.lowlevel.helper_types import ReadResourceContents
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import Resource as MCPResource
    from mcp.types import ToolAnnotations

    from . import resources as _resources

    def run_scope() -> str | None:
        if selected_profile.name in EXPLORER_INSTRUCTIONS:
            return ctx.run_context.layout.run_id
        return None

    class _CsCopilotFastMCP(FastMCP):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._cs_include_resources = include_resources
            self._cs_profile = selected_profile.name

        async def list_resources(self) -> list[MCPResource]:  # type: ignore[override]
            registered = await super().list_resources()
            if not self._cs_include_resources:
                return registered
            return registered + [
                MCPResource(
                    uri=entry.uri,  # type: ignore[arg-type]
                    name=entry.name,
                    description=f"cs_copilot run artifact ({entry.mime_type}).",
                    mimeType=entry.mime_type,
                )
                for entry in _resources.list_entries(run_scope())
            ]

        async def read_resource(self, uri: Any):  # type: ignore[override]
            uri_str = str(uri)
            if not self._cs_include_resources or not uri_str.startswith(_resources.URI_PREFIX):
                return await super().read_resource(uri)
            allowed_run = run_scope()
            if allowed_run is not None and not uri_str.startswith(
                f"{_resources.URI_PREFIX}{allowed_run}/"
            ):
                raise ValueError("Explorer resources must belong to the active run")
            mime = _resources.resource_mime(uri_str)
            if _resources.is_text_resource(uri_str) or mime == "application/json":
                return [ReadResourceContents(content=_resources.read_text(uri_str), mime_type=mime)]
            return [ReadResourceContents(content=_resources.read_blob(uri_str), mime_type=mime)]

    auth_settings = None
    token_verifier = None
    if auth_token:
        from .auth import StaticBearerTokenVerifier, build_auth_settings

        protected_endpoint = auth_resource_url or _endpoint_url(
            host=host,
            port=port,
            path=streamable_http_path,
        )
        auth_settings = build_auth_settings(
            issuer_url=auth_issuer_url or protected_endpoint,
            resource_server_url=protected_endpoint,
            required_scopes=auth_token_scopes or (),
        )
        token_verifier = StaticBearerTokenVerifier(
            expected_token=auth_token,
            client_id=auth_token_client_id,
            scopes=tuple(auth_token_scopes or ()),
        )

    server = _CsCopilotFastMCP(
        name="cs_copilot",
        instructions=EXPLORER_INSTRUCTIONS.get(selected_profile.name, SERVER_INSTRUCTIONS),
        host=host,
        port=port,
        mount_path=mount_path,
        sse_path=sse_path,
        message_path=message_path,
        streamable_http_path=streamable_http_path,
        json_response=json_response,
        stateless_http=stateless_http,
        log_level=log_level.upper(),
        auth=auth_settings,
        token_verifier=token_verifier,
        transport_security=_transport_security_settings(
            TransportSecuritySettings,
            host=host,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
            disable_dns_rebinding_protection=disable_dns_rebinding_protection,
        ),
    )

    if include_resources:
        from cs_copilot.examples.explorer import inspect_reference

        example_uri = "cscopilot://examples/explorer-v1"

        @server.resource(example_uri, mime_type="application/json")
        def explorer_reference_map() -> dict:
            """Read the bundled illustrative Explorer map and its synthetic source rows."""
            return inspect_reference()

        @server.resource(example_uri + "/nodes/{node}", mime_type="application/json")
        def explorer_reference_node(node: str) -> dict:
            """Read the original compounds and assay observations for one reference node."""
            return inspect_reference(node)

    if include_tools:
        if include_chatgpt_compat:
            _register_chatgpt_compat_tools(server, ToolAnnotations, run_scope)
        _register_tools(
            server,
            ctx,
            ToolAnnotations,
            profile=selected_profile.name,
            opt_in_groups=("agno",) if enable_agno_team_tool else (),
        )
    if include_prompts:
        _register_prompts(server, Prompt)

    return server


def _register_tools(
    server: Any,
    ctx: MCPAgentContext,
    tool_annotations_cls: Any,
    *,
    profile: str,
    opt_in_groups: tuple[str, ...] = (),
) -> None:
    from .tool_adapter import build_tool
    from .tools_registry import iter_specs

    registered: set[str] = set()
    instances: dict[int, Any] = {}
    for spec in iter_specs(profile=profile, opt_in_groups=opt_in_groups):
        if spec.mcp_name in registered:
            logger.warning("Duplicate MCP tool name skipped: %s", spec.mcp_name)
            continue
        try:
            factory_key = id(spec.toolkit_factory)
            if factory_key not in instances:
                instances[factory_key] = spec.toolkit_factory()
            instance = instances[factory_key]
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skipping MCP tool %s: factory %s raised %s",
                spec.mcp_name,
                spec.toolkit_factory,
                exc,
            )
            continue
        tool_fn = build_tool(spec, instance, ctx)
        server.add_tool(
            tool_fn,
            name=spec.mcp_name,
            description=spec.summary or tool_fn.__doc__,
            annotations=_tool_annotations(
                tool_annotations_cls,
                read_only=spec.read_only,
                destructive=spec.destructive,
                idempotent=spec.idempotent,
                open_world=spec.open_world,
            ),
            structured_output=True,
        )
        registered.add(spec.mcp_name)
    logger.info("Registered %d MCP tools for profile %s", len(registered), profile)


def _dedupe(values: tuple[str, ...] | list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _transport_security_settings(
    TransportSecuritySettings: Any,
    *,
    host: str,
    allowed_hosts: list[str] | None,
    allowed_origins: list[str] | None,
    disable_dns_rebinding_protection: bool,
) -> Any | None:
    if disable_dns_rebinding_protection:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)

    if not allowed_hosts and not allowed_origins:
        return None

    host_defaults = _LOCAL_ALLOWED_HOSTS if host in {"127.0.0.1", "localhost", "::1"} else ()
    origin_defaults = _LOCAL_ALLOWED_ORIGINS if host in {"127.0.0.1", "localhost", "::1"} else ()
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_dedupe((*host_defaults, *(allowed_hosts or ()))),
        allowed_origins=_dedupe((*origin_defaults, *(allowed_origins or ()))),
    )


def _tool_annotations(
    tool_annotations_cls: Any,
    *,
    read_only: bool,
    destructive: bool = False,
    idempotent: bool = False,
    open_world: bool = False,
) -> Any:
    return tool_annotations_cls(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        idempotentHint=idempotent,
        openWorldHint=open_world,
    )


def _endpoint_url(*, host: str, port: int, path: str) -> str:
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    quoted_path = quote(path if path.startswith("/") else f"/{path}", safe="/")
    return f"http://{connect_host}:{port}{quoted_path}"


def _register_chatgpt_compat_tools(
    server: Any, tool_annotations_cls: Any, run_scope: Callable[[], str | None]
) -> None:
    from .chatgpt_compat import bind_search_fetch

    search, fetch = bind_search_fetch(run_scope)

    server.add_tool(
        search,
        name="search",
        description=(
            "Search the cs_copilot MCP tool, prompt, skill, workflow, and active "
            "run artifact catalogs. This read-only compatibility tool is "
            "intended for ChatGPT data-only apps, company knowledge, and deep research."
        ),
        annotations=_tool_annotations(
            tool_annotations_cls,
            read_only=True,
            idempotent=True,
        ),
        structured_output=True,
    )
    server.add_tool(
        fetch,
        name="fetch",
        description=(
            "Fetch a cs_copilot MCP search result by id. Returns tool/prompt "
            "documentation or the text content of a run artifact."
        ),
        annotations=_tool_annotations(
            tool_annotations_cls,
            read_only=True,
            idempotent=True,
        ),
        structured_output=True,
    )


def _register_prompts(server: Any, Prompt: Any) -> None:
    from .prompts_registry import iter_specs

    count = 0
    for spec in iter_specs():
        prompt = Prompt.from_function(
            spec.render,
            name=spec.mcp_name,
            description=spec.summary,
        )
        server.add_prompt(prompt)
        count += 1
    logger.info("Registered %d MCP prompts", count)
