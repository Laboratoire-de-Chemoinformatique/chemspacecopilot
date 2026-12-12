"""Interoperate with the MCP SDK OAuth client/issuer over two loopback TLS origins."""

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")
import httpx
import test_explorer_app
from mcp.shared.exceptions import McpError
from oauth_test_provider import SCOPE, authorized_client, oauth_explorer

pytestmark = pytest.mark.live
saved = test_explorer_app.saved


async def _public_connection_check(tmp_path, url, issuer):
    launcher = Path(
        os.environ.get("CHEMSPACE_TEST_SETUP_CLI", Path(sys.executable).with_name("cscopilot"))
    )
    command = [str(launcher), *(["explorer"] if launcher.stem == "cscopilot" else [])]
    command += ["check-connection", "--url", url, "--issuer", issuer.url, "--scope", SCOPE]
    completed = await asyncio.to_thread(
        subprocess.run,
        command,
        cwd=tmp_path,
        env={**os.environ, "SSL_CERT_FILE": str(issuer.ca_file)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["ready"] is True
    assert (report["resource"], report["issuer"], report["pkce_method"]) == (
        url,
        issuer.url,
        "S256",
    )
    assert not issuer.codes and not issuer.claims


def test_oauth_discovery_pkce_introspection_and_readonly_run(tmp_path, saved):
    from cs_copilot.workflows import RunContext

    other = RunContext.create("mcp-session", session_id=saved["session_id"])
    foreign_manifest = f"cscopilot://runs/{other.layout.run_id}/manifest.json"

    async def check():
        async with (
            oauth_explorer(tmp_path, saved) as (url, issuer),
            httpx.AsyncClient(verify=issuer.ssl_context, trust_env=False) as http,
        ):
            challenge = await http.post(url)
            assert challenge.status_code == 401
            discovery = url.replace("/mcp", "/.well-known/oauth-protected-resource/mcp")
            assert f'resource_metadata="{discovery}"' in challenge.headers["www-authenticate"]
            resource = (await http.get(discovery)).json()
            assert resource["resource"] == url and resource["authorization_servers"] == [issuer.url]
            assert resource["scopes_supported"] == [SCOPE]
            metadata = (
                await http.get(issuer.url + ".well-known/oauth-authorization-server")
            ).json()
            assert metadata["issuer"] == issuer.url
            assert "S256" in metadata["code_challenge_methods_supported"]
            await _public_connection_check(tmp_path, url, issuer)

            async with authorized_client(url, issuer) as client:
                tools = (await client.list_tools()).tools
                assert {t.name for t in tools} == {
                    "explorer_get_selection",
                    "explorer_inspect_view",
                    "explorer_compare_selections",
                    "search",
                    "fetch",
                }
                assert all(t.annotations.readOnlyHint for t in tools)
                assert (
                    await client.call_tool(
                        "explorer_compare_handoffs",
                        {"left_handoff_ref": "example-left", "right_handoff_ref": "example-right"},
                    )
                ).isError
                assert (
                    await client.call_tool(
                        "explorer_export_handoff",
                        {"handoff_ref": "example-link", "continue_analysis": True},
                    )
                ).isError
                response = await client.call_tool(
                    "explorer_get_selection", {"selection_ref": saved["selection_ref"]}
                )
                assert not response.isError
                source = response.structuredContent["data"]
                pictures = await client.call_tool(
                    "explorer_get_selection",
                    {"selection_ref": saved["selection_ref"], "include_depictions": True},
                )
                assert not pictures.isError
                visible = pictures.structuredContent["data"]
                assert visible["membership_sha256"] == source["membership_sha256"]
                assert visible["observations"] == source["observations"]
                [text, *images] = pictures.content
                assert text.type == "text" and len(images) == 2
                for row, rec, image in zip(
                    source["compounds"], visible["depictions"]["records"], images, strict=True
                ):
                    assert image.type == "image" and image.mimeType == "image/png"
                    png = base64.b64decode(image.data, validate=True)
                    assert (
                        png.startswith(b"\x89PNG\r\n\x1a\n")
                        and hashlib.sha256(png).hexdigest() == rec["sha256"]
                    )
                    assert (
                        hashlib.sha256(row["smiles"].encode()).hexdigest()
                        == rec["source_smiles_sha256"]
                    )
                    assert image.data not in text.text and "data" not in rec
                for key in ("selection_ref", "run_id", "session_id", "membership_sha256"):
                    assert source[key] == saved[key]
                response = await client.call_tool(
                    "explorer_inspect_view", {"map_ref": source["map_ref"], "region": ["N7", "N5"]}
                )
                assert not response.isError
                rectangle = response.structuredContent["data"]
                assert (rectangle["region"], rectangle["region_bounds"]) == (
                    ["N4", "N8"],
                    [1, 1, 2, 2],
                )
                for key in ("run_id", "session_id", "map_ref", "compounds", "observations"):
                    assert rectangle[key] == source[key]
                assert [(r["compound_id"], r["batch_id"]) for r in source["compounds"]] == [
                    ("A", "A1"),
                    ("B", "B1"),
                ]
                assert [
                    (r["observation_id"], r["relation"], r["value"], r["unit"])
                    for r in source["observations"]
                ] == [
                    ("r01", "=", "10", "nM"),
                    ("r02", "<", "10", "nM"),
                    ("r03", "=", "20", "nM"),
                ]
                manifests = {str(r.uri) for r in (await client.list_resources()).resources}
                assert f"cscopilot://runs/{saved['run_id']}/manifest.json" in manifests
                assert foreign_manifest not in manifests
                with pytest.raises(McpError):
                    await client.read_resource(foreign_manifest)
                assert (
                    await client.call_tool("explorer_save_selection", {"map_ref": saved["map_ref"]})
                ).isError

            assert not issuer.codes  # The authorization code was exchanged and consumed.
            [token] = issuer.claims
            claims = issuer.claims[token].copy()
            headers = {"Authorization": f"Bearer {token}"}
            assert (
                await http.post(url, headers={"Authorization": "Bearer unknown"})
            ).status_code == 401
            for change, status in [
                ({"exp": int(time.time()) - 1}, 401),
                ({"sub": "another-researcher"}, 401),
                ({"iss": issuer.url + "other-tenant"}, 401),
                ({"aud": url + "/other-resource"}, 401),
                ({"scope": "files.read"}, 403),
            ]:
                issuer.claims[token] = {**claims, **change}
                assert (await http.post(url, headers=headers)).status_code == status
            issuer.claims[token] = claims
            revoke = await http.post(
                metadata["revocation_endpoint"],
                data={
                    "client_id": issuer.client.client_id,
                    "client_secret": issuer.client.client_secret,
                    "token": token,
                    "token_type_hint": "access_token",
                },
            )
            assert revoke.status_code == 200 and not issuer.claims
            assert (await http.post(url, headers=headers)).status_code == 401

    asyncio.run(check())
