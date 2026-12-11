"""Negotiate the Apps extension, then exercise the resource against a real readonly server."""

import asyncio
import json
import os
import shutil
import sys
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

pytestmark = pytest.mark.live
MIME = "text/html;profile=mcp-app"
URI = "ui://chemspace/explorer/v1"
TOOL = "explorer_get_selection"
UI_TOOLS = {TOOL, "explorer_inspect_view"}
APP_CAPABILITY = {"io.modelcontextprotocol/ui": {"mimeTypes": [MIME]}}


@pytest.fixture
def saved(tmp_path, monkeypatch):
    from cs_copilot.explorer.service import import_dataset, open_map, save_selection
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    workspace = tmp_path / "workspace"
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    with S3.scoped_session_prefix("sessions/app-test"):
        run = RunContext.create("mcp-session", session_id="app-test")
        source = files("cs_copilot.examples").joinpath("explorer_v1")
        dataset = import_dataset(
            run,
            *(
                source.joinpath(n).read_bytes()
                for n in ("registry.csv", "assays.csv", "structures.sdf")
            ),
        )
        mapped = open_map(run, dataset["dataset_ref"])
        return save_selection(run, mapped["map_ref"], nodes=["N7"])


@asynccontextmanager
async def connection(saved, extension, *extra):
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "cs_copilot.mcp",
            "--profile",
            "explorer-readonly",
            "--session-id",
            saved["session_id"],
            "--run-id",
            saved["run_id"],
            "--no-prompts",
            "--no-chatgpt-compat",
            "--llm-policy",
            "disabled",
            *extra,
        ],
        env={
            "CHEMSPACE_WORKSPACE": os.environ["CHEMSPACE_WORKSPACE"],
            "USE_S3": "false",
            "AGNO_TELEMETRY": "false",
        },
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        if extension is None:
            await session.initialize()
        else:
            # MCP Python 1.x accepts the negotiated wire capability as an extension field.
            await session.send_request(
                types.ClientRequest(
                    types.InitializeRequest(
                        params=types.InitializeRequestParams(
                            protocolVersion=types.LATEST_PROTOCOL_VERSION,
                            clientInfo=types.Implementation(name="explorer-test-host", version="1"),
                            capabilities=types.ClientCapabilities(extensions=extension),
                        )
                    )
                ),
                types.InitializeResult,
            )
            await session.send_notification(
                types.ClientNotification(types.InitializedNotification())
            )
        yield session


@pytest.mark.parametrize(
    "extension, resource_flag, enabled",
    [
        (APP_CAPABILITY, [], True),
        (None, [], False),
        ({"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html"]}}, [], False),
        (APP_CAPABILITY, ["--no-resources"], False),
    ],
)
def test_app_negotiation_keeps_native_tool_and_result(saved, extension, resource_flag, enabled):
    async def check():
        async with connection(saved, extension, *resource_flag) as session:
            definitions = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert set(definitions) == UI_TOOLS | {"explorer_compare_selections"}
            tagged = {
                name: tool.meta["ui"]["resourceUri"]
                for name, tool in definitions.items()
                if (tool.meta or {}).get("ui")
            }
            assert tagged == (dict.fromkeys(UI_TOOLS, URI) if enabled else {})
            listed = {str(entry.uri): entry for entry in (await session.list_resources()).resources}
            assert (URI in listed) == enabled
            if enabled:
                assert listed[URI].mimeType == MIME
                [asset] = (await session.read_resource(URI)).contents
                assert asset.mimeType == MIME and asset.meta["ui"]["csp"]["connectDomains"] == []
                assert "<!doctype html" in asset.text.lower()
                assert saved["selection_ref"] not in asset.text
            else:
                with pytest.raises(McpError):
                    await session.read_resource(URI)
            result = await session.call_tool(TOOL, {"selection_ref": saved["selection_ref"]})
            assert not result.isError
            assert (
                result.structuredContent["data"]["membership_sha256"] == saved["membership_sha256"]
            )
            assert json.loads(result.content[0].text)["data"]["observations"][1]["relation"] == "<"

    asyncio.run(check())


async def render_app(saved, browser_api, browser_expect):
    async with connection(saved, APP_CAPABILITY) as session:
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        tool = tools[TOOL]
        [asset] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
        args = {"selection_ref": saved["selection_ref"], "cursor": 0, "limit": 1}
        calls = []

        async def call_tool(params):
            assert params["name"] == TOOL
            assert params["arguments"]["selection_ref"] == saved["selection_ref"]
            calls.append(params["arguments"])
            return (await session.call_tool(TOOL, params["arguments"])).model_dump(
                mode="json", by_alias=True, exclude_none=True
            )

        first = await call_tool({"name": TOOL, "arguments": args})
        async with browser_api() as playwright:
            executable = shutil.which("chromium") or playwright.chromium.executable_path
            browser = await playwright.chromium.launch(executable_path=executable)
            try:
                page = await browser.new_page(viewport={"width": 1000, "height": 950})
                external = []
                page.on("request", lambda req: external.append(req.url))
                await page.expose_function("nativeRead", call_tool)
                await page.set_content(
                    (Path(__file__).parent / "explorer_app_host.html").read_text()
                )

                async def open_view(result, arguments, tool_definition=tool):
                    await page.evaluate(
                        "settings => boot(settings)",
                        {
                            "html": asset.text,
                            "tool": tool_definition.model_dump(
                                mode="json", by_alias=True, exclude_none=True
                            ),
                            "args": arguments,
                            "first": result,
                        },
                    )

                await open_view(first, args)
                frame = page.frame_locator("iframe")
                await browser_expect(frame.locator("#assays")).to_contain_text("r01")
                await browser_expect(frame.locator("#counts")).to_contain_text("3")
                await browser_expect(frame.locator("#map")).to_contain_text("N7")
                if "analysis_ref" in saved:
                    await browser_expect(frame.locator("#properties")).to_contain_text("A1")
                    await browser_expect(frame.locator("#provider")).to_contain_text("MedChAImist")
                await frame.locator("#next").click()
                await browser_expect(frame.locator("#assays")).to_contain_text("r02")
                await browser_expect(frame.locator("#assays")).to_contain_text("<")
                if "analysis_ref" in saved:
                    await browser_expect(frame.locator("#properties")).to_contain_text("B1")
                    weight = str(saved["properties"]["records"][1]["mw"])
                    await browser_expect(
                        frame.locator("#properties").get_by_role("cell", name=weight, exact=True)
                    ).to_be_visible()
                    assert calls[-1]["analysis_ref"] == saved["analysis_ref"]
                await frame.locator("#previous").click()
                await browser_expect(frame.locator("#assays")).to_contain_text("r01")
                assert [a["cursor"] for a in calls] == [0, 1, 0]
                assert all(a["limit"] == 1 for a in calls)
                # Show the complete native page in a single screenshot.
                complete = await call_tool({"name": TOOL, "arguments": {**args, "limit": 3}})
                await open_view(complete, {**args, "limit": 3})
                await browser_expect(frame.locator("#assays")).to_contain_text("r03")
                if output := os.getenv("CHEMSPACE_MCP_APP_SCREENSHOT"):
                    # Give the opaque iframe its final viewport before capturing its painted content.
                    await page.set_viewport_size({"width": 1000, "height": 1400})
                    await frame.locator("main").evaluate(
                        "node => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
                    )
                    await frame.locator("main").screenshot(path=output, animations="disabled")
                # A host can deliver rows for a legacy map with no compatible inline geometry.
                del complete["structuredContent"]["data"]["map_summary"]
                await open_view(complete, {**args, "limit": 3})
                await browser_expect(frame.locator("#map")).not_to_contain_text("N7")
                await browser_expect(frame.locator("#assays")).to_contain_text("r03")
                inspected = {"map_ref": saved["map_ref"], "nodes": ["N0"]}
                empty = await session.call_tool("explorer_inspect_view", inspected)
                await open_view(
                    empty.model_dump(mode="json", by_alias=True, exclude_none=True),
                    inspected,
                    tools["explorer_inspect_view"],
                )
                await browser_expect(frame.locator("#assays")).to_contain_text("None")
                await browser_expect(frame.locator("#properties-section")).to_be_hidden()
                await browser_expect(frame.locator("#status")).to_contain_text("Inspected map")
                invalid = {**inspected, "nodes": ["missing-node"]}
                rejected = await session.call_tool("explorer_inspect_view", invalid)
                await open_view(
                    rejected.model_dump(mode="json", by_alias=True, exclude_none=True),
                    invalid,
                    tools["explorer_inspect_view"],
                )
                await browser_expect(frame.locator("#status")).to_contain_text("Unknown")
                await page.evaluate(
                    "notify('ui/notifications/tool-cancelled', {reason:'Cancelled'})"
                )
                await browser_expect(frame.locator("#status")).to_contain_text("cancelled")
                await page.evaluate("send({id:'end',method:'ui/resource-teardown',params:{}})")
                await page.wait_for_function("window.tornDown === true")
                if schema := os.getenv("CHEMSPACE_MCP_APP_SCHEMA"):
                    validate_exchange(await page.evaluate("window.events"), Path(schema))
                assert not external
            finally:
                await browser.close()


def test_local_host_renders_and_pages_the_negotiated_resource(saved, monkeypatch):
    playwright = pytest.importorskip("playwright.async_api")
    if provider := os.getenv("CHEMSPACE_TEST_MEDCHAIMIST"):
        from cs_copilot.explorer.analysis import analyze_properties
        from cs_copilot.storage import S3
        from cs_copilot.workflows import RunContext

        monkeypatch.setenv("CHEMSPACE_MEDCHAIMIST", provider)
        with S3.scoped_session_prefix(f"sessions/{saved['session_id']}"):
            run = RunContext.load(saved["run_id"], session_id=saved["session_id"])
            result = analyze_properties(run, saved["selection_ref"])
        saved = {
            **saved,
            "analysis_ref": result["analysis_ref"],
            "properties": result["properties"],
        }
    asyncio.run(render_app(saved, playwright.async_playwright, playwright.expect))


def validate_exchange(events, schema):
    from jsonschema import Draft202012Validator

    definitions = json.loads(schema.read_text())["$defs"]
    protocols = {
        "ui/initialize": "McpUiInitializeRequest",
        "ui/notifications/initialized": "McpUiInitializedNotification",
        "ui/notifications/size-changed": "McpUiSizeChangedNotification",
        "ui/notifications/tool-input": "McpUiToolInputNotification",
        "ui/notifications/tool-result": "McpUiToolResultNotification",
        "ui/notifications/tool-cancelled": "McpUiToolCancelledNotification",
        "ui/resource-teardown": "McpUiResourceTeardownRequest",
    }
    for event in events:
        message = event["message"]
        if message.get("method") in protocols:
            item = {k: v for k, v in message.items() if k in {"method", "params"}}
            Draft202012Validator(definitions[protocols[item["method"]]]).validate(item)
        elif "protocolVersion" in message.get("result", {}):
            Draft202012Validator(definitions["McpUiInitializeResult"]).validate(message["result"])
