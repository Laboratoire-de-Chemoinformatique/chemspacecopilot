"""Run one saved Explorer behind an operator-provided, authenticated HTTPS gateway."""

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--external-url", required=True, help="HTTPS gateway URL ending in /mcp")
    parser.add_argument("--port", default=8765, type=int, help="Loopback port for the gateway")
    parser.add_argument("--allowed-origin", action="append", default=[])
    args = parser.parse_args()
    if not os.environ.get("CS_COPILOT_MCP_AUTH_TOKEN", "").strip():
        parser.error("Set CS_COPILOT_MCP_AUTH_TOKEN to the gateway's private upstream secret.")
    try:
        external = urlsplit(args.external_url)
        if external.port == 0:
            parser.error("HTTPS gateway port must be between 1 and 65535")
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.port <= 65535:
        parser.error("Loopback port must be between 1 and 65535")
    if (
        external.scheme != "https"
        or not external.hostname
        or external.username is not None
        or external.path != "/mcp"
        or external.query
        or external.fragment
    ):
        parser.error("--external-url must be an absolute HTTPS gateway URL ending in /mcp")
    from cs_copilot.storage import validate_identifier

    try:
        session = validate_identifier(args.session_id, field="session_id")
        run = validate_identifier(args.run_id, field="run_id")
        workspace = args.workspace.expanduser().resolve(strict=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not (
        workspace / "sessions" / session / "workflows" / run / "events" / "00000001.jsonl"
    ).is_file():
        parser.error("The selected workspace has no saved ledger for that session and run.")
    env = {
        **os.environ,
        "USE_S3": "false",
        "AGNO_TELEMETRY": "false",
        "CHEMSPACE_WORKSPACE": str(workspace),
        "SESSION_ID": session,
    }
    args_mcp = [
        sys.executable,
        "-m",
        "cs_copilot.mcp",
        "--transport",
        "streamable-http",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--profile",
        "explorer-readonly",
        "--session-id",
        session,
        "--run-id",
        run,
        "--llm-policy",
        "disabled",
        "--no-resources",
        "--no-prompts",
        "--no-chatgpt-compat",
        "--auth-token-env",
        "CS_COPILOT_MCP_AUTH_TOKEN",
        "--auth-resource-url",
        args.external_url,
        "--allowed-host",
        external.netloc,
    ]
    for origin in args.allowed_origin:
        args_mcp.extend(["--allowed-origin", origin])
    os.execve(sys.executable, args_mcp, env)


if __name__ == "__main__":
    main()
