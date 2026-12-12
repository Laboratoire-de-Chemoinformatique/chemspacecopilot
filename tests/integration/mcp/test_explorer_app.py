"""Negotiate the Apps extension, then exercise the resource against a real readonly server."""

import asyncio
import json
import os
import shutil
import sys
from contextlib import asynccontextmanager
from copy import deepcopy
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
COMPARE = "explorer_compare_selections"
SHARED_COMPARE = "explorer_compare_handoffs"
UI_TOOLS = {TOOL, "explorer_inspect_view", COMPARE}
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
async def connection(saved, extension, *extra, profile="explorer-readonly"):
    scope = ["--session-id", saved["session_id"], "--run-id", saved["run_id"]] if saved else []
    executable = os.getenv("CHEMSPACE_TEST_MCP_SERVER")
    server = StdioServerParameters(
        command=executable or sys.executable,
        args=[
            *([] if executable else ["-m", "cs_copilot.mcp"]),
            "--profile",
            profile,
            *scope,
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
        await initialize(session, extension)
        yield session


async def initialize(session, extension):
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
        await session.send_notification(types.ClientNotification(types.InitializedNotification()))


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
            assert set(definitions) == UI_TOOLS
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


@asynccontextmanager
async def browser_host(browser_api, tool, asset, call_tool, *, secure=False):
    async with browser_api() as playwright:
        executable = playwright.chromium.executable_path
        if not Path(executable).is_file():
            executable = shutil.which("chromium") or executable
        browser = await playwright.chromium.launch(executable_path=executable)
        try:
            page = await browser.new_page(viewport={"width": 1000, "height": 950})
            external = []
            await page.expose_function("nativeRead", call_tool)
            html = (Path(__file__).parent / "explorer_app_host.html").read_text()
            # Chromium needs a parent site when replacing the sandboxed srcdoc iframe.
            # Serve both hosts in memory, enabling Web Crypto only for the HTTPS cases.
            scheme = "https" if secure else "http"
            url = f"{scheme}://explorer-host.test/"
            await page.route(url, lambda route: route.fulfill(content_type="text/html", body=html))
            await page.goto(url)
            assert await page.evaluate("window.isSecureContext") is secure
            page.on("request", lambda req: external.append(req.url))

            async def open_view(result, arguments, tool_definition=tool):
                generation = await page.evaluate(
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
                await page.wait_for_function(
                    "g => window.deliveredGeneration === g", arg=generation
                )

            yield page, open_view, external
        finally:
            await browser.close()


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
        async with browser_host(browser_api, tool, asset, call_tool) as (page, open_view, external):
            await open_view(first, args)
            frame = page.frame_locator("iframe")
            await browser_expect(frame.locator("#assays")).to_contain_text("r01")
            await browser_expect(frame.locator("#counts")).to_contain_text("3")
            await browser_expect(frame.locator("#map")).to_contain_text("N7")
            await browser_expect(frame.locator("#region-controls")).to_be_hidden()
            await frame.locator("#next").click()
            await browser_expect(frame.locator("#assays")).to_contain_text("r02")
            await browser_expect(frame.locator("#assays")).to_contain_text("<")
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
            await browser_expect(frame.locator("#status")).to_contain_text("Inspected map")
            invalid = {**inspected, "nodes": ["missing-node"]}
            rejected = await session.call_tool("explorer_inspect_view", invalid)
            await open_view(
                rejected.model_dump(mode="json", by_alias=True, exclude_none=True),
                invalid,
                tools["explorer_inspect_view"],
            )
            await browser_expect(frame.locator("#status")).to_contain_text("Unknown")
            await page.evaluate("notify('ui/notifications/tool-cancelled', {reason:'Cancelled'})")
            await browser_expect(frame.locator("#status")).to_contain_text("cancelled")
            await page.evaluate("send({id:'end',method:'ui/resource-teardown',params:{}})")
            await page.wait_for_function("window.tornDown === true")
            if schema := os.getenv("CHEMSPACE_MCP_APP_SCHEMA"):
                validate_exchange(await page.evaluate("window.events"), Path(schema))
            assert not external


def test_local_host_renders_and_pages_the_negotiated_resource(saved):
    playwright = pytest.importorskip("playwright.async_api")
    asyncio.run(render_app(saved, playwright.async_playwright, playwright.expect))


def test_on_demand_drawings_match_the_displayed_structures_and_scope(saved):
    from cs_copilot.explorer.service import import_dataset, open_map
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    playwright = pytest.importorskip("playwright.async_api")
    expect = playwright.expect
    with S3.scoped_session_prefix("sessions/" + saved["session_id"]):
        run = RunContext.load(saved["run_id"], session_id=saved["session_id"])
        source = import_dataset(
            run,
            (
                "compound_id,batch_id,smiles\nA,01,C[C@H](O)C(=O)O\nA,02,C[C@@H](O)C(=O)O\n"
                + "L,03,"
                + "C" * 129
                + "\nD,04,CCO\nE,05,O\n"
            ).encode(),
            b"observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\nr,A,01,example,IC50,<,10,nM\n",
        )
        multi_batch = open_map(run, source["dataset_ref"])

    async def check():
        async with connection(saved, APP_CAPABILITY) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
            tool = tools[TOOL]
            [asset] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
            calls = []
            mutation = None

            async def fetch(name, args):
                result = await session.call_tool(name, args)
                assert not result.isError
                return result.model_dump(mode="json", by_alias=True, exclude_none=True)

            async def read(params):
                calls.append(params)
                result = await fetch(params["name"], params["arguments"])
                if mutation:
                    mutation(result)
                return result

            args = {"selection_ref": saved["selection_ref"], "limit": 2, "cursor": 0}
            first = await fetch(TOOL, args)
            async with browser_host(
                playwright.async_playwright, tool, asset, read, secure=True
            ) as (page, mount, external):
                await mount(first, args)
                frame = page.frame_locator("iframe")
                structures = frame.get_by_role("table", name="Structure records")
                images = structures.get_by_role("img")
                show = frame.get_by_role("button", name="Show 2D drawings")
                hide = frame.get_by_role("button", name="Hide 2D drawings")
                await expect(show).to_be_enabled()
                assert not calls
                await show.focus()
                await page.keyboard.press("Enter")
                await expect(images).to_have_count(2)
                assert calls == [{"name": TOOL, "arguments": {**args, "include_depictions": True}}]
                for i, (compound, batch, stereo) in enumerate(
                    [("A", "A1", "C[C@H](O)"), ("B", "B1", "C[C@@H](O)")], 1
                ):
                    row = structures.get_by_role("row").nth(i)
                    await expect(row).to_contain_text(stereo)
                    await expect(
                        row.get_by_role("img", name=f"2D structure of {compound}, batch {batch}")
                    ).to_be_visible()
                pixels = await images.evaluate_all("""nodes => nodes.map(c => ({
                    png: c.toDataURL(), ink: c.getContext("2d").getImageData(0,0,c.width,c.height).data.some(
                    (v,i) => i % 4 !== 3 && v < 160)}))""")
                assert all(item["ink"] for item in pixels) and pixels[0]["png"] != pixels[1]["png"]
                await frame.get_by_role("button", name="Next").click()
                await expect(frame.locator("#assays")).to_contain_text("r03")
                await expect(images).to_have_count(0)
                assert calls[-1]["arguments"] == {**args, "cursor": 2, "include_depictions": True}
                await frame.get_by_role("button", name="Previous").click()
                await expect(images).to_have_count(2)
                await hide.click()
                await expect(images).to_have_count(0)
                assert len(calls) == 3

                def strip_images(result):
                    result["content"] = [b for b in result["content"] if b["type"] != "image"]

                def swap_images(result):
                    result["content"][1:] = reversed(result["content"][1:])

                def drop_one_image(result):
                    result["content"].pop()

                def change_source(result):
                    result["structuredContent"]["data"]["compounds"][0]["smiles"] = "CCO"

                for transform, note in [
                    (strip_images, "0 of 2"),
                    (drop_one_image, "0 of 2"),
                    (swap_images, "0 of 2"),
                    (change_source, "differs from the displayed source page"),
                ]:
                    mutation = transform
                    await show.click()
                    await expect(frame.locator("#drawing-status")).to_contain_text(note)
                    await expect(images).to_have_count(0)
                    await expect(structures).to_contain_text("C[C@H](O)")
                    await expect(frame.locator("#assays")).to_contain_text("r02")
                    await hide.click()

                for key, value in [
                    ("source_smiles_sha256", "0" * 64),
                    ("batch_id", "B1"),
                    ("width", 1),
                ]:

                    def change_first_record(result, field=key, replacement=value):
                        result["structuredContent"]["data"]["depictions"]["records"][0][
                            field
                        ] = replacement

                    mutation = change_first_record
                    await show.click()
                    await expect(images).to_have_count(1)
                    await expect(images).to_have_attribute(
                        "aria-label", "2D structure of B, batch B1"
                    )
                    await hide.click()
                mutation = None
                # An original opt-in read can be rendered directly from the text envelope
                # and native PNGs, with no additional tool call by the widget.
                example = {**args, "limit": 3, "include_depictions": True}
                initial_images = await fetch(TOOL, example)
                assert (
                    "data"
                    not in initial_images["structuredContent"]["data"]["depictions"]["records"][0]
                )
                before = len(calls)
                await mount({"content": initial_images["content"]}, example)
                await expect(images).to_have_count(2)
                await expect(frame.locator("#assays")).to_contain_text("r03")
                assert len(calls) == before
                if target := os.getenv("CHEMSPACE_MCP_DRAWINGS_SCREENSHOT"):
                    await frame.locator("main").screenshot(path=target, animations="disabled")
                inspect = "explorer_inspect_view"
                for selector in (
                    {"nodes": ["N7"]},
                    {"compounds": ["A", "B"]},
                    {"region": ["N4", "N8"]},
                ):
                    view_args = {"map_ref": saved["map_ref"], "cursor": 0, "limit": 1, **selector}
                    await mount(await fetch(inspect, view_args), view_args, tools[inspect])
                    await show.click()
                    await expect(images).to_have_count(1)
                    assert calls[-1] == {
                        "name": inspect,
                        "arguments": {**view_args, "include_depictions": True},
                    }
                    await expect(frame.locator("#structures")).to_contain_text("C[C@H](O)")
                batch_args = {"map_ref": multi_batch["map_ref"], "cursor": 0, "limit": 5}
                await mount(await fetch(inspect, batch_args), batch_args, tools[inspect])
                await expect(frame.locator("#structures")).to_contain_text("Rows 1–5 of 5")
                await show.press("Enter")
                await expect(frame.locator("#drawing-status")).to_contain_text(
                    "3 of 4 drawings verified in this preview of 5"
                )
                await expect(images).to_have_count(3)
                await expect(images.nth(0)).to_have_attribute(
                    "aria-label", "2D structure of A, batch 01"
                )
                await expect(images.nth(1)).to_have_attribute(
                    "aria-label", "2D structure of A, batch 02"
                )
                await expect(structures.get_by_role("row").nth(3)).to_contain_text("drawing limit")
                await expect(structures.get_by_role("row").nth(5)).to_contain_text(
                    "Outside drawing preview"
                )
                await expect(frame.locator("#assays")).to_contain_text("<")
                legacy = deepcopy(tool.inputSchema)
                del legacy["properties"]["include_depictions"]
                await mount(first, args, tool.model_copy(update={"inputSchema": legacy}))
                await expect(structures).to_contain_text("C[C@H](O)")
                await expect(frame.locator("#drawing-toggle")).to_be_hidden()
                assert not external

    asyncio.run(check())


def test_inspect_rectangle_pins_map_and_pages_original_evidence(saved):
    playwright = pytest.importorskip("playwright.async_api")
    expect = playwright.expect

    async def check():
        async with connection(saved, APP_CAPABILITY) as session:
            inspect = "explorer_inspect_view"
            tool = next(t for t in (await session.list_tools()).tools if t.name == inspect)
            [asset] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
            base = {"map_ref": saved["map_ref"], "limit": 1}
            calls, corrupt_next, preview_nodes = [], {}, set()

            def limit_preview(result, nodes):
                summary = result["structuredContent"]["data"]["map_summary"]
                cells = [c for c in summary["cells"] if c["node"] in nodes]
                summary.update(
                    cells=cells,
                    cell_preview={
                        "total_cells": 9,
                        "returned_cells": len(cells),
                        "complete": False,
                    },
                )
                return result

            async def fetch(args):
                result = await session.call_tool(inspect, args)
                assert not result.isError
                return result.model_dump(mode="json", by_alias=True, exclude_none=True)

            async def read(params):
                args = params["arguments"]
                assert params["name"] == inspect and args["map_ref"] == saved["map_ref"]
                assert set(args) <= {"map_ref", "region", "cursor", "limit"}
                calls.append(args)
                result = await fetch(args)
                result["structuredContent"]["data"].update(corrupt_next)
                corrupt_next.clear()
                if preview_nodes:
                    limit_preview(result, preview_nodes)
                return result

            first = await fetch(base)
            async with browser_host(playwright.async_playwright, tool, asset, read) as (
                page,
                mount,
                external,
            ):
                await mount(first, base)
                frame = page.frame_locator("iframe")
                first_corner = frame.get_by_label("First corner", exact=True)
                opposite = frame.get_by_label("Opposite corner", exact=True)
                apply = frame.get_by_role("button", name="Inspect region", exact=True)
                clear = frame.get_by_role("button", name="Clear region", exact=True)
                status = frame.locator("#status")
                await expect(first_corner).to_be_visible()
                await expect(apply).to_be_disabled()
                # The other diagonal defines the same inclusive N4–N8 rectangle.
                await frame.get_by_role("button", name="Use N5 as a corner,").focus()
                await page.keyboard.press("Enter")
                await expect(first_corner).to_have_value("N5")
                await opposite.select_option("N7")
                await expect(frame.locator("#map td[data-region=true]")).to_have_count(4)
                await expect(frame.locator("#region-hint")).to_contain_text("Draft · 4 cells")
                await expect(frame.locator("#region-evidence")).to_contain_text("full map")
                assert not calls
                await apply.focus()
                await page.keyboard.press("Enter")
                await expect(status).to_have_text("Inspected region · N4 to N8")
                await expect(frame.locator("#counts dd")).to_have_text(["2", "2", "3"])
                await expect(frame.locator("#assays")).to_contain_text("r01")
                await expect(frame.locator("#structures")).to_contain_text("C[C@H](O)")
                await frame.get_by_role("button", name="Next").click()
                await expect(frame.locator("#assays")).to_contain_text("r02")
                await expect(frame.locator("#assays")).to_contain_text("<")
                await expect(frame.locator("#structures")).to_contain_text("C[C@@H](O)")
                assert calls == [
                    {**base, "region": ["N5", "N7"], "cursor": 0},
                    {**base, "region": ["N4", "N8"], "cursor": 1},
                ]
                # A matching map URI alone is insufficient to replace the visible evidence.
                for change in (
                    {"run_id": "other"},
                    {"session_id": "other"},
                    {"dataset_ref": "other"},
                    {"region": ["N1", "N2"]},
                    {"region_bounds": [0, 0, 0, 0]},
                    {"region_corner_nodes": ["N4", "N6", "N7", "N8"]},
                ):
                    corrupt_next.update(change)
                    await frame.get_by_role("button", name="Next").click()
                    await expect(status).to_contain_text("different map, run or region")
                    await expect(frame.locator("#assays")).to_contain_text("r02")
                await frame.get_by_role("button", name="Next").click()
                await expect(frame.locator("#assays")).to_contain_text("r03")
                await expect(frame.get_by_role("button", name="Next")).to_be_disabled()
                await first_corner.select_option("N0")
                await opposite.select_option("N0")
                await apply.click()
                await expect(status).to_have_text("Inspected region · N0 to N0")
                await expect(frame.locator("#counts dd")).to_have_text(["0", "0", "0"])
                await expect(frame.locator("#assays")).to_contain_text("None")
                await clear.click()
                await expect(status).to_have_text("Inspected map")
                await expect(frame.locator("#counts dd")).to_have_text(["3", "3", "4"])
                await expect(first_corner).to_have_value("")
                assert calls[-1] == {**base, "cursor": 0}
                await first_corner.select_option("N2")
                await clear.click()
                await expect(first_corner).to_have_value("")
                assert calls[-1] == {**base, "cursor": 0}
                # A node-filtered initial call has no control that can widen its scope.
                restricted = {**base, "nodes": ["N7"]}
                await mount(await fetch(restricted), restricted)
                await expect(status).to_have_text("Inspected map")
                await expect(frame.locator("#region-controls")).to_be_hidden()

                # Exercise capped cell previews using the same immutable fixture grid.
                partial = limit_preview(deepcopy(first), {"N5", "N7"})
                await mount(partial, base)
                await expect(frame.locator("#map")).to_contain_text("2 of 9 nodes returned")
                await expect(first_corner.locator("option")).to_have_count(3)
                await first_corner.select_option("N5")
                await opposite.select_option("N7")
                await expect(apply).to_be_enabled()
                # The next preview omits every corner. The separately verified boundary
                # keeps both user-picked nodes available without inventing cell counts.
                preview_nodes.add("N6")
                await apply.click()
                await expect(status).to_have_text("Inspected region · N4 to N8")
                await expect(frame.locator("#assays")).to_contain_text("r01")
                await expect(first_corner).to_have_value("N5")
                await expect(opposite).to_have_value("N7")
                await expect(first_corner).to_contain_text("N5 (region boundary)")
                await expect(
                    frame.get_by_role("table", name="Returned map nodes").get_by_role("row")
                ).to_have_count(2)
                await frame.get_by_role("button", name="Next").click()
                await expect(frame.locator("#assays")).to_contain_text("r02")
                await expect(first_corner).to_have_value("N5")
                await expect(opposite).to_have_value("N7")
                preview_nodes.clear()
                await clear.click()
                await expect(status).to_have_text("Inspected map")
                requested = {**base, "region": ["N5", "N7"]}
                initial = limit_preview(await fetch(requested), {"N0"})
                await mount(initial, requested)
                await expect(status).to_have_text("Inspected region · N4 to N8")
                await expect(first_corner).to_have_value("N5")
                wrong = limit_preview(await fetch({**base, "region": ["N0", "N2"]}), {"N0"})
                await mount(wrong, requested)
                await expect(status).to_contain_text("another region")
                await expect(frame.locator("#records")).to_be_hidden()
                await mount(wrong, None)
                await expect(status).to_contain_text("Waiting for the original map")
                await expect(frame.locator("#records")).to_be_hidden()
                await page.evaluate(
                    "args => notify('ui/notifications/tool-input', {arguments:args})", requested
                )
                await expect(status).to_contain_text("another region")
                await expect(frame.locator("#records")).to_be_hidden()

                if target := os.getenv("CHEMSPACE_MCP_REGION_SCREENSHOT"):
                    complete = {**base, "limit": 100}
                    await mount(await fetch(complete), complete)
                    await expect(status).to_have_text("Inspected map")
                    await first_corner.select_option("N4")
                    await opposite.select_option("N8")
                    await apply.click()
                    await expect(status).to_have_text("Inspected region · N4 to N8")
                    await expect(frame.locator("#assays")).to_contain_text("r03")
                    await frame.locator("main").screenshot(path=target, animations="disabled")
                assert not external

    asyncio.run(check())


def test_oauth_host_renders_and_pages_original_n7_evidence(tmp_path, saved):
    from oauth_test_provider import SCOPE, authorized_client, oauth_explorer

    playwright = pytest.importorskip("playwright.async_api")

    async def check():
        async with (
            oauth_explorer(tmp_path, saved) as (url, issuer),
            authorized_client(url, issuer, initialize=False) as session,
        ):
            await initialize(session, APP_CAPABILITY)
            tool = next(t for t in (await session.list_tools()).tools if t.name == TOOL)
            assert tool.meta["securitySchemes"] == [{"type": "oauth2", "scopes": [SCOPE]}]
            [asset] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
            assert asset.mimeType == MIME
            args = {"selection_ref": saved["selection_ref"], "cursor": 0, "limit": 1}
            cursors = []

            async def read_page(params):
                assert params["name"] == TOOL
                cursor = params["arguments"]["cursor"]
                assert params["arguments"] == {**args, "cursor": cursor}
                result = await session.call_tool(TOOL, params["arguments"])
                assert not result.isError
                data = result.structuredContent["data"]
                assert data["membership_sha256"] == saved["membership_sha256"]
                cursors.append(cursor)
                return result.model_dump(mode="json", by_alias=True, exclude_none=True)

            first = await read_page({"name": TOOL, "arguments": args})
            async with browser_host(playwright.async_playwright, tool, asset, read_page) as (
                page,
                mount,
                external,
            ):
                await mount(first, args)
                frame = page.frame_locator("iframe")
                await playwright.expect(frame.locator("#map")).to_contain_text("N7")
                await playwright.expect(frame.locator("#structures")).to_contain_text("C[C@H](O)")
                await playwright.expect(frame.locator("#assays")).to_contain_text("r01")
                await frame.get_by_role("button", name="Next").click()
                await playwright.expect(frame.locator("#structures")).to_contain_text("C[C@@H](O)")
                await playwright.expect(frame.locator("#assays")).to_contain_text("r02")
                await playwright.expect(frame.locator("#assays")).to_contain_text("<")
                await frame.get_by_role("button", name="Next").click()
                await playwright.expect(frame.locator("#assays")).to_contain_text("r03")
                await playwright.expect(frame.get_by_role("button", name="Next")).to_be_disabled()
                assert cursors == [0, 1, 2]
                assert not external
                # Authorization belongs to the host transport. Only scientific payloads
                # and tool metadata cross the opaque-origin iframe boundary.
                messages = await page.evaluate("JSON.stringify(window.events)")
                assert len(issuer.claims) == 1
                assert not any(token in messages for token in issuer.claims)
                assert all(
                    s not in messages for s in ('"access_token"', '"refresh_token"', "Bearer ")
                )

    asyncio.run(check())


async def render_comparison(saved, mixed, bc, empty, browser_api, expect):
    async with connection(saved, APP_CAPABILITY) as session:
        tool = next(t for t in (await session.list_tools()).tools if t.name == COMPARE)
        [asset] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
        args = {"left_ref": mixed["selection_ref"], "right_ref": saved["selection_ref"]}
        zero_args = dict.fromkeys(args, empty["selection_ref"])

        async def compare(arguments):
            result = await session.call_tool(COMPARE, arguments)
            assert not result.isError
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)

        async def unexpected_call(params):
            pytest.fail(f"Comparison requested another operation: {params}")

        first, zero = await compare(args), await compare(zero_args)
        async with browser_host(browser_api, tool, asset, unexpected_call) as (
            page,
            mount,
            external,
        ):
            frame = page.frame_locator("iframe")
            await mount(first, args)
            left = frame.get_by_role("figure", name="Left selection map")
            right = frame.get_by_role("figure", name="Right selection map")
            await expect(frame.locator("#comparison")).to_be_visible()
            await expect(frame.locator("#records")).to_be_hidden()
            await expect(left.locator("figcaption")).to_have_text("Left selection · Compounds A, C")
            await expect(right.locator("figcaption")).to_have_text("Right selection · Node N7")
            await expect(frame.locator(".scale b")).to_have_text(["0", "2"])
            # N6..N8 are the top row of this grid. The same count has the same shade on both sides.
            await expect(left.locator("button").first).to_have_attribute("data-node", "N6")

            async def shade(layer, node):
                return await layer.locator(f'[data-node="{node}"]').evaluate(
                    "n => getComputedStyle(n).backgroundColor"
                )

            assert await shade(left, "N0") == await shade(right, "N3")
            assert await shade(left, "N3") == await shade(left, "N7")
            assert await shade(left, "N7") != await shade(right, "N7")
            await expect(frame.locator("#node-reading")).to_have_text(
                "Left 1 · Right 2 · In both 1"
            )
            await left.get_by_role("button", name="Left selection, N3, 1 distinct compound").focus()
            await page.keyboard.press("Enter")
            await expect(frame.locator("#comparison-node")).to_have_value("N3")
            await expect(right.locator('[data-node="N3"]')).to_have_attribute(
                "aria-pressed", "true"
            )
            await expect(frame.locator("#node-reading")).to_have_text(
                "Left 1 · Right 0 · In both 0"
            )
            await frame.locator("#comparison-node").select_option("N7")
            table = frame.get_by_role("table", name="Selection membership")
            await expect(table.get_by_role("row").nth(1).locator("td")).to_have_text(
                ["Distinct source compounds", "1", "1", "1"]
            )
            await expect(table.get_by_role("row").nth(3).locator("td")).to_have_text(
                ["Assay observations", "1", "2", "1"]
            )
            await frame.get_by_text("Exact counts by node", exact=True).click()
            exact = frame.get_by_role("table", name="Distinct compounds per node")
            await expect(exact.get_by_role("row").filter(has_text="N7").locator("td")).to_have_text(
                ["N7", "1", "2", "1", "2", "1", "2"]
            )
            await frame.get_by_text("Comparison sources", exact=True).click()
            await expect(frame.locator("#comparison-refs")).to_contain_text(
                mixed["membership_sha256"]
            )
            await expect(frame.locator("#comparison-refs")).to_contain_text(saved["selection_ref"])
            await frame.get_by_text("Comparison sources", exact=True).click()
            # Check a narrow host and the plain JSON mirror of the same real empty selection.
            await page.set_viewport_size({"width": 370, "height": 760})
            await mount({"content": zero["content"]}, zero_args)
            await expect(frame.locator(".scale b")).to_have_text(["0"])
            await expect(frame.locator("#node-reading")).to_have_text(
                "Left 0 · Right 0 · In both 0"
            )
            assert await frame.locator("body").evaluate("n => n.scrollWidth <= window.innerWidth")
            assert (await left.bounding_box())["y"] < (await right.bounding_box())["y"]

            # A capped sparse grid can have an unreturned scale maximum and unlisted positions.
            sparse = deepcopy(first)
            grid = sparse["structuredContent"]["data"]["comparison_map"]
            c = next(c for c in grid["cells"] if c["node"] == "N7")
            grid.update(
                cells=[{**c, "x": 2, "y": 18}],
                grid_shape=[20, 10],
                scale_max=12,
                x={"label": "Grid column", "ticks": [str(i + 1) for i in range(10)]},
                y={"label": "Grid row", "ticks": [str(i + 1) for i in range(20)]},
                cell_preview={"returned_cells": 1, "total_cells": 200, "complete": False},
            )
            await mount(sparse, args)
            await expect(frame.locator("#comparison-map")).to_contain_text(
                "1 of 200 nodes returned"
            )
            await expect(frame.locator(".scale b")).to_have_text(["0", "12"])
            await expect(left.locator("i")).to_have_count(1)
            await expect(right.locator("i")).to_have_count(1)
            assert await left.locator("i").evaluate("n => [n.style.left,n.style.bottom]") == [
                "25%",
                "92.5%",
            ]
            await frame.get_by_text("Exact counts by node", exact=True).click()
            await expect(exact.get_by_role("row")).to_have_count(2)
            await expect(exact.get_by_role("row").last.locator("td")).to_have_text(
                ["N7", "3", "19", "1", "2", "1", "2"]
            )
            del sparse["structuredContent"]["data"]["comparison_map"]
            await mount(sparse, args)
            await expect(frame.locator("#comparison-map")).to_contain_text("unavailable")
            await expect(table).to_be_visible()
            await mount(first, zero_args)
            await expect(frame.locator("#status")).to_contain_text("different saved selections")
            await expect(frame.locator("#comparison")).to_be_hidden()

            # The installed-client example compares saved node N7 with compounds B and C.
            await page.set_viewport_size({"width": 1000, "height": 1200})
            example_args = {"left_ref": saved["selection_ref"], "right_ref": bc["selection_ref"]}
            example = await compare(example_args)
            await mount(example, example_args)
            await expect(left.locator("figcaption")).to_have_text("Left selection · Node N7")
            await expect(right.locator("figcaption")).to_have_text(
                "Right selection · Compounds B, C"
            )
            await expect(frame.locator("#node-reading")).to_have_text(
                "Left 2 · Right 1 · In both 1"
            )
            await frame.get_by_text("Exact counts by node", exact=True).click()
            await expect(exact.get_by_role("row").filter(has_text="N3").locator("td")).to_have_text(
                ["N3", "0", "1", "0", "1", "0", "1"]
            )
            await expect(table.get_by_role("row").last.locator("td")).to_have_text(
                ["Assay observations", "2", "1", "1"]
            )
            assert example["structuredContent"]["data"]["observations"]["both"]["preview"] == [
                "r03"
            ]
            if output := os.getenv("CHEMSPACE_MCP_COMPARISON_SCREENSHOT"):
                await frame.locator("main").screenshot(path=output, animations="disabled")
            assert not external
            events = await page.evaluate("window.events")
            assert all(
                e["message"].get("method") not in ("tools/call", "resources/read")
                for e in events
                if e["from"] == "view"
            )


def test_negotiated_comparison_aligns_two_selections_on_a_common_scale(saved):
    from cs_copilot.explorer.service import save_selection
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    playwright = pytest.importorskip("playwright.async_api")
    with S3.scoped_session_prefix("sessions/" + saved["session_id"]):
        run = RunContext.load(saved["run_id"], session_id=saved["session_id"])
        mixed = save_selection(run, saved["map_ref"], compounds=["A", "C"])
        bc = save_selection(run, saved["map_ref"], compounds=["B", "C"])
        empty = save_selection(run, saved["map_ref"], nodes=[])
    asyncio.run(
        render_comparison(saved, mixed, bc, empty, playwright.async_playwright, playwright.expect)
    )


async def render_child_lineage(saved, browser_api, expect):
    async def call(session, name, **args):
        result = await session.call_tool(name, args)
        assert result.structuredContent["status"] == "success", result.structuredContent.get(
            "error"
        )
        return result

    async with connection(saved, None, "--local-handoffs", profile="explorer") as writer:
        grant = await call(
            writer,
            "explorer_share_selection",
            selection_ref=saved["selection_ref"],
            include_exports=True,
        )
        handle = grant.structuredContent["data"]["handoff_ref"]
        original = await call(writer, TOOL, selection_ref=saved["selection_ref"])
        assert "derived_from" not in original.structuredContent["data"]

    async with connection(None, None, "--local-handoffs", profile="explorer") as recipient:
        copied = (
            await call(
                recipient, "explorer_export_handoff", handoff_ref=handle, continue_analysis=True
            )
        ).structuredContent["data"]
        mapped = (
            await call(recipient, "explorer_open_map", dataset_ref=copied["dataset_ref"])
        ).structuredContent["data"]
        child = (
            await call(
                recipient, "explorer_save_selection", map_ref=mapped["map_ref"], compounds=["B"]
            )
        ).structuredContent["data"]
        shared_child = (
            await call(recipient, "explorer_share_selection", selection_ref=child["selection_ref"])
        ).structuredContent["data"]["handoff_ref"]

    inspect = "explorer_inspect_view"
    async with connection(child, APP_CAPABILITY, "--local-handoffs") as reader:
        tools = {t.name: t for t in (await reader.list_tools()).tools}
        [asset] = (await reader.read_resource(tools[TOOL].meta["ui"]["resourceUri"])).contents
        for view_ref in (mapped["view_ref"], child["view_ref"]):
            [offline] = (await reader.read_resource(view_ref)).contents
            assert offline.mimeType == "text/html"
            assert (
                saved["selection_ref"] in offline.text
                and copied["continuation_ref"] in offline.text
            )
            assert (
                "2 distinct compounds · 2 structure records · 3 assay observations" in offline.text
            )
            assert handle not in offline.text
        args = {"map_ref": mapped["map_ref"], "limit": 2}
        first = await call(reader, inspect, **args)
        source = first.structuredContent["data"]["derived_from"]
        assert (
            source["selection_ref"] == saved["selection_ref"]
            and source["membership_sha256"] == saved["membership_sha256"]
        )
        calls, replace_evidence = [], False

        async def read_page(params):
            assert params["name"] == inspect
            assert params["arguments"] == {**args, "cursor": 2}
            calls.append(params["arguments"])
            result = await call(reader, inspect, **params["arguments"])
            raw = result.model_dump(mode="json", by_alias=True, exclude_none=True)
            if replace_evidence:
                raw["structuredContent"]["data"]["derived_from"]["membership_sha256"] = "0" * 64
            return raw

        async with browser_host(browser_api, tools[inspect], asset, read_page) as (
            page,
            mount,
            external,
        ):
            frame = page.frame_locator("iframe")
            await mount(first.model_dump(mode="json", by_alias=True, exclude_none=True), args)
            await expect(frame.get_by_role("heading", name="Child compound map")).to_be_visible()
            await expect(frame.locator("#map")).to_contain_text("RDKit descriptor grid")
            await expect(frame.locator("#map")).not_to_contain_text("Illustrative reference map")
            await expect(frame.locator("#parent-counts")).to_contain_text(
                "2 distinct compounds · 2 structure records · 3 assay observations"
            )
            await expect(frame.locator("#assays")).to_contain_text("r02")
            await expect(frame.locator("#assays")).to_contain_text("<")
            await expect(frame.locator("#lineage summary")).to_contain_text(saved["session_id"])
            await frame.locator("#lineage summary").focus()
            await page.keyboard.press("Enter")
            await expect(frame.locator("#lineage dl")).to_contain_text(saved["selection_ref"])
            await expect(frame.locator("#lineage dl")).to_contain_text(copied["continuation_ref"])
            assert handle not in await frame.locator("main").inner_html()
            assert not await frame.locator("#lineage a").count()
            replace_evidence = True
            await frame.locator("#next").click()
            await expect(frame.locator("#status")).to_contain_text(
                "different child or parent selection evidence"
            )
            await expect(frame.locator("#assays")).to_contain_text("r02")
            replace_evidence = False
            await frame.locator("#next").click()
            await expect(frame.locator("#assays")).to_contain_text("r03")
            assert len(calls) == 2

            # A saved child subset on this map has different counts from the original copy.
            selection_args = {"selection_ref": child["selection_ref"]}
            selected = await call(reader, TOOL, **selection_args)
            raw = selected.model_dump(mode="json", by_alias=True, exclude_none=True)
            await mount({"content": raw["content"]}, selection_args, tools[TOOL])
            await expect(frame.locator("#counts dd")).to_have_text(["1", "1", "1"])
            await expect(frame.locator("#assays")).to_contain_text("r03")
            await expect(frame.locator("#assays")).not_to_contain_text("r02")
            await expect(frame.locator("#parent-counts")).to_contain_text("3 assay observations")
            if output := os.getenv("CHEMSPACE_MCP_CHILD_LINEAGE_SCREENSHOT"):
                await frame.locator("main").screenshot(path=output, animations="disabled")

            # An invalid parent reference must never display a bearer or turn into a link.
            raw["structuredContent"]["data"]["derived_from"]["selection_ref"] = handle
            await mount(raw, selection_args, tools[TOOL])
            await expect(frame.locator("#parent-counts")).to_contain_text("unavailable")
            assert handle not in await frame.locator("main").inner_html()
            await expect(frame.locator("#assays")).to_contain_text("r03")

            opened_args = {"handoff_ref": shared_child}
            restricted = await call(reader, "explorer_open_handoff", **opened_args)
            data = restricted.structuredContent["data"]
            assert "derived_from" not in data and "continuation_ref" not in data
            await mount(
                restricted.model_dump(mode="json", by_alias=True, exclude_none=True),
                opened_args,
                tools["explorer_open_handoff"],
            )
            await expect(frame.locator("#assays")).to_contain_text("r03")
            await expect(frame.locator("#lineage")).to_be_hidden()
            assert saved["selection_ref"] not in await frame.locator("main").inner_html()
            # A non-derived source selection remains recognizable to old hosts.
            await mount(
                original.model_dump(mode="json", by_alias=True, exclude_none=True),
                {"selection_ref": saved["selection_ref"]},
                tools[TOOL],
            )
            await expect(frame.locator("#lineage")).to_be_hidden()
            await expect(frame.get_by_role("heading", name="Compound map")).to_be_visible()
            assert not external


def test_fresh_browser_distinguishes_parent_selection_and_child_map(saved):
    playwright = pytest.importorskip("playwright.async_api")
    asyncio.run(render_child_lineage(saved, playwright.async_playwright, playwright.expect))


async def render_shared_comparison(saved, right, empty, browser_api, expect):
    async with connection(saved, None, "--local-handoffs", profile="explorer") as writer:

        async def share(selection):
            result = await writer.call_tool(
                "explorer_share_selection", {"selection_ref": selection["selection_ref"]}
            )
            assert result.structuredContent["status"] == "success"
            return result.structuredContent["data"]["handoff_ref"]

        left_handle, right_handle, empty_handle = (
            await share(saved),
            await share(right),
            await share(empty),
        )
    args = {"left_handoff_ref": left_handle, "right_handoff_ref": right_handle}
    zero_args = dict.fromkeys(args, empty_handle)

    # Both fresh clients receive the same scientific result. Only the Apps host requests a widget.
    async with connection(None, None, "--local-handoffs") as plain:
        definition = next(t for t in (await plain.list_tools()).tools if t.name == SHARED_COMPARE)
        assert "ui" not in (definition.meta or {})
        native = await plain.call_tool(SHARED_COMPARE, args)
        assert not native.isError
        assert json.loads(native.content[0].text) == native.structuredContent

    async with connection(None, APP_CAPABILITY, "--local-handoffs") as reader:
        tool = next(t for t in (await reader.list_tools()).tools if t.name == SHARED_COMPARE)
        assert tool.meta["ui"]["resourceUri"] == URI
        [asset] = (await reader.read_resource(URI)).contents

        async def compare(arguments):
            result = await reader.call_tool(SHARED_COMPARE, arguments)
            assert result.structuredContent["status"] == "success"
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)

        first, zero = await compare(args), await compare(zero_args)
        data = first["structuredContent"]["data"]
        assert data == native.structuredContent["data"]
        assert (
            data["left_ref"] == saved["selection_ref"]
            and data["right_ref"] == right["selection_ref"]
        )
        assert (
            not {"map_summary", "comparison_map", "left_handoff_ref", "right_handoff_ref"}
            & data.keys()
        )
        assert all(h not in json.dumps(first) for h in args.values())

        async def unexpected_call(params):
            pytest.fail("Shared comparison requested another operation")

        async with browser_host(browser_api, tool, asset, unexpected_call) as (
            page,
            mount,
            external,
        ):
            frame = page.frame_locator("iframe")
            await mount(first, args)
            chart = frame.get_by_role("table", name="Distinct selected compounds by node")
            membership = frame.get_by_role("table", name="Selection membership")
            await expect(chart.get_by_role("columnheader")).to_have_text(
                ["Node", "Left only", "In both", "Right only"]
            )
            await expect(chart.get_by_role("rowheader")).to_have_text(["N3", "N7"])
            await expect(
                chart.get_by_role("row").filter(has_text="N7").get_by_role("cell")
            ).to_have_text(["1", "1", "0"])
            await expect(
                chart.get_by_role("row").filter(has_text="N3").get_by_role("cell")
            ).to_have_text(["0", "0", "1"])
            await expect(frame.locator("#comparison-map")).to_contain_text("Common scale 0–2")
            assert await chart.locator("tbody tr").last.locator("i").evaluate_all(
                "bars => bars.map(b => b.style.width)"
            ) == ["50%", "50%", "0%"]
            await expect(membership.get_by_role("row").last.locator("td")).to_have_text(
                ["Assay observations", "2", "1", "1"]
            )
            await expect(frame.locator("#shared-evidence li")).to_have_text(["B", "B · B1", "r03"])
            await expect(frame.get_by_role("heading", name="Map occupancy")).to_have_count(0)
            await expect(frame.locator("#comparison-nodes")).to_be_hidden()
            await expect(frame.locator("#records")).to_be_hidden()
            await expect(frame.get_by_role("link")).to_have_count(0)
            rendered = await frame.locator("main").inner_html()
            assert all(h not in rendered for h in args.values())
            assert "Reference population" not in rendered
            if output := os.getenv("CHEMSPACE_MCP_SHARED_COMPARISON_SCREENSHOT"):
                await frame.locator("main").screenshot(path=output, animations="disabled")
            await page.keyboard.press("Tab")
            await expect(frame.locator(".overlap-chart")).to_be_focused()
            await frame.get_by_text("Selection checksums", exact=True).click()
            await expect(frame.locator("#comparison-refs")).to_contain_text(
                saved["membership_sha256"]
            )
            await expect(frame.locator("#comparison-refs")).to_contain_text(
                data["right_selection_sha256"]
            )

            # A narrower grant pair on this same map cannot reveal N3 or its original C record.
            same_args = dict.fromkeys(args, left_handle)
            same = await compare(same_args)
            await mount(same, same_args)
            await expect(chart.get_by_role("rowheader")).to_have_text(["N7"])
            await expect(chart.get_by_role("row").last.get_by_role("cell")).to_have_text(
                ["0", "2", "0"]
            )
            narrow = await frame.locator("main").inner_html()
            assert all(label not in narrow for label in ("N3", "r04", "CCO", left_handle))
            assert all(
                label not in json.dumps(same) for label in ('"N3"', '"r04"', '"CCO"', left_handle)
            )

            await page.set_viewport_size({"width": 360, "height": 760})
            # Support hosts that forward just MCP's ordinary text envelope.
            await mount({"content": first["content"]}, args)
            await expect(chart.get_by_role("rowheader")).to_have_text(["N3", "N7"])
            assert await frame.locator("body").evaluate("n => n.scrollWidth <= window.innerWidth")

            # If the node preview is capped or invalid, keep the original membership evidence.
            partial = deepcopy(first)
            partial["structuredContent"]["data"]["selection_nodes"].update(
                complete=False, total_nodes=257, returned_nodes=2, scale_max=30
            )
            await mount(partial, args)
            await expect(frame.locator("#comparison-map")).to_contain_text(
                "2 of 257 occupied nodes"
            )
            damaged = partial["structuredContent"]["data"]
            damaged["selection_nodes"]["nodes"][0]["union_compounds"] = 999
            # A shared view never switches to a full map even if the envelope contains extra fields.
            damaged["comparison_map"] = {"method": "private-source-sentinel"}
            await mount(partial, args)
            await expect(frame.locator("#comparison-map")).to_contain_text("unavailable")
            await expect(frame.locator("#shared-evidence li")).to_have_text(["B", "B · B1", "r03"])
            await expect(frame.locator("main")).not_to_contain_text("private-source-sentinel")

            await mount(zero, zero_args)
            await expect(frame.locator("#comparison-map")).to_contain_text(
                "Neither selection occupies a node"
            )
            await expect(frame.locator("#shared-evidence dd")).to_have_text(["None shared"] * 3)
            # Even a provider error containing the input cannot put a bearer on screen.
            await mount({"isError": True, "content": [{"type": "text", "text": left_handle}]}, args)
            await expect(frame.locator("#status")).to_have_text(
                "The shared comparison is unavailable."
            )
            assert left_handle not in await frame.locator("main").inner_html()
            assert not external
            methods = await page.evaluate(
                "events.filter(e => e.from === 'view').map(e => e.message.method)"
            )
            assert "tools/call" not in methods and "resources/read" not in methods


def test_fresh_host_compares_only_the_two_shared_selections(saved):
    from cs_copilot.explorer.service import save_selection
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    playwright = pytest.importorskip("playwright.async_api")
    with S3.scoped_session_prefix("sessions/" + saved["session_id"]):
        run = RunContext.load(saved["run_id"], session_id=saved["session_id"])
        right = save_selection(run, saved["map_ref"], compounds=["B", "C"])
        empty = save_selection(run, saved["map_ref"], nodes=[])
    asyncio.run(
        render_shared_comparison(
            saved, right, empty, playwright.async_playwright, playwright.expect
        )
    )


async def render_shared_selection(saved, browser_api, expect):
    async with connection(saved, None, "--local-handoffs", profile="explorer") as writer:
        result = await writer.call_tool(
            "explorer_share_selection", {"selection_ref": saved["selection_ref"]}
        )
        assert result.structuredContent["status"] == "success", result.content
        handle = result.structuredContent["data"]["handoff_ref"]

    # A fresh reader starts in its own run; all pages must use the shared handle.
    async with connection(None, APP_CAPABILITY, "--local-handoffs") as reader:
        tool = next(
            t for t in (await reader.list_tools()).tools if t.name == "explorer_open_handoff"
        )
        [asset] = (await reader.read_resource(tool.meta["ui"]["resourceUri"])).contents
        args = {"handoff_ref": handle, "limit": 1, "cursor": 0}
        calls, depiction_calls = [], []
        changed_field = None

        async def read_page(params):
            assert params["name"] == tool.name
            arguments = params["arguments"]
            expected = {**args, "cursor": arguments["cursor"]}
            if "include_depictions" in arguments:
                expected["include_depictions"] = True
                depiction_calls.append(arguments)
            assert arguments == expected
            calls.append(arguments["cursor"])
            result = await reader.call_tool(tool.name, arguments)
            assert result.structuredContent["status"] == "success", result.content
            raw = result.model_dump(mode="json", by_alias=True, exclude_none=True)
            if changed_field:
                raw["structuredContent"]["data"][changed_field] = "changed"
            return raw

        first = await read_page({"name": tool.name, "arguments": args})
        data = first["structuredContent"]["data"]
        assert data["membership_sha256"] == saved["membership_sha256"]
        assert data["run_id"] == saved["run_id"] and data["session_id"] == saved["session_id"]
        assert "map_summary" not in data
        async with browser_host(browser_api, tool, asset, read_page, secure=True) as (
            page,
            mount,
            external,
        ):
            await mount(first, args)
            frame = page.frame_locator("iframe")
            await expect(frame.get_by_role("heading", name="Selected nodes")).to_be_visible()
            await expect(frame.locator("#region-controls")).to_be_hidden()
            nodes = frame.get_by_role("table", name="Selected compounds per node")
            await expect(nodes.get_by_role("rowheader")).to_have_text(["N7"])
            await expect(nodes.get_by_role("cell")).to_have_text(["2"])
            await expect(frame.locator("#structures")).to_contain_text("C[C@H](O)C(=O)O")
            await expect(frame.locator("#assays")).to_contain_text("r01")
            await frame.get_by_text("Source references").click()
            await expect(frame.locator("#references")).to_contain_text(saved["selection_ref"])
            await expect(frame.locator("#references")).to_contain_text(data["selection_sha256"])
            assert not await frame.locator("a").count()
            await frame.locator("#next").click()
            await expect(frame.locator("#structures")).to_contain_text("C[C@@H](O)C(=O)O")
            await expect(frame.locator("#assays")).to_contain_text("r02")
            await expect(frame.locator("#assays")).to_contain_text("<")
            await frame.locator("#next").click()
            await expect(frame.locator("#assays")).to_contain_text("r03")
            await expect(frame.locator("#next")).to_be_disabled()
            await frame.locator("#previous").click()
            await expect(frame.locator("#assays")).to_contain_text("r02")
            assert calls == [0, 1, 2, 1]
            show = frame.get_by_role("button", name="Show 2D drawings")
            hide = frame.get_by_role("button", name="Hide 2D drawings")
            await show.click()
            await expect(
                frame.get_by_role("img", name="2D structure of B, batch B1")
            ).to_be_visible()
            assert depiction_calls == [{**args, "cursor": 1, "include_depictions": True}]
            await hide.click()
            changed_field = "selection_sha256"
            await show.click()
            await expect(frame.locator("#drawing-status")).to_contain_text(
                "differs from the displayed source page"
            )
            await expect(frame.get_by_role("img")).to_have_count(0)
            await expect(frame.locator("#assays")).to_contain_text("r02")
            await hide.click()

            for changed_field in (
                "handoff_ref",
                "selection_sha256",
                "membership_sha256",
                "session_id",
                "run_id",
                "dataset_ref",
                "map_ref",
                "selection_ref",
            ):
                await frame.locator("#next").click()
                message = (
                    "another map or selection"
                    if changed_field == "handoff_ref"
                    else "source identity"
                )
                await expect(frame.locator("#status")).to_contain_text(message)
                await expect(frame.locator("#assays")).to_contain_text("r02")
                await expect(frame.locator("#assays")).not_to_contain_text("r03")
            # Limited or unavailable node geometry still supports the same source tables.
            data["selection_nodes"]["complete"] = False
            await mount(first, args)
            await expect(frame.locator("#map")).to_contain_text("Partial list")
            await expect(frame.locator("#assays")).to_contain_text("r01")
            del data["selection_nodes"]
            await mount(first, args)
            await expect(frame.locator("#map")).to_contain_text("unavailable")
            await expect(frame.locator("#assays")).to_contain_text("r01")
            methods = await page.evaluate(
                "events.filter(e => e.from === 'view').map(e => e.message.method)"
            )
            assert "tools/call" in methods and "resources/read" not in methods
            assert not external


def test_fresh_host_displays_and_pages_only_the_shared_selection(saved):
    playwright = pytest.importorskip("playwright.async_api")
    asyncio.run(render_shared_selection(saved, playwright.async_playwright, playwright.expect))


async def render_import_preview(browser_api, expect):
    source = files("cs_copilot.examples").joinpath("explorer_v1")
    registry = (
        source.joinpath("registry.csv")
        .read_text()
        .replace("compound_id,batch_id,smiles", "Registry ID,Lot <batch>,Structure")
    )
    registry = (
        "\n".join(
            row + (",Source tag" if index == 0 else ",bench")
            for index, row in enumerate(registry.splitlines())
        )
        + "\n"
    )
    assays = (
        source.joinpath("assays.csv")
        .read_text()
        .replace("endpoint,relation,value,unit", "endpoint,Qualifier,Reading,Unit")
    )
    assays = assays.replace("r05,D,D1,DEMO-1,", "r05,D,D1," + "a" * 600 + ",")
    assays += "r06,C,C1,DEMO-1,IC50,=,0.10,µM\n"
    mapping = {
        "registry": {
            "compound_id": "Registry ID",
            "batch_id": "Lot <batch>",
            "smiles": "Structure",
        },
        "assays": {"relation": "Qualifier", "value": "Reading", "unit": "Unit"},
    }
    args = {
        "registry_csv": {"text": registry},
        "assays_csv": {"text": assays},
        "column_mapping": mapping,
    }
    tool_name = "explorer_preview_import"
    async with connection(None, APP_CAPABILITY, profile="explorer") as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}
        tool = tools[tool_name]
        [widget] = (await session.read_resource(tool.meta["ui"]["resourceUri"])).contents
        published_before = {
            str(r.uri)
            for r in (await session.list_resources()).resources
            if "/artifacts/" in str(r.uri)
        }

        async def preview(arguments):
            result = await session.call_tool(tool_name, arguments)
            assert result.structuredContent["status"] == "success", result.content
            assert json.loads(result.content[0].text)["data"] == result.structuredContent["data"]
            return result.model_dump(mode="json", by_alias=True, exclude_none=True)

        ready = await preview(args)
        assert ready["structuredContent"]["data"]["ready"] is True
        invalid_args = {
            **args,
            "column_mapping": {
                **mapping,
                "registry": {**mapping["registry"], "smiles": "Unknown column"},
            },
        }
        blocked = await preview(invalid_args)
        assert blocked["structuredContent"]["data"]["ready"] is False
        calls = []

        def observe_call(params):
            calls.append(params)
            return {
                "isError": True,
                "content": [{"type": "text", "text": "Unexpected widget call"}],
            }

        async with browser_host(browser_api, tool, widget, observe_call) as (page, mount, external):
            await mount(ready, args)
            frame = page.frame_locator("iframe")
            await expect(frame.locator("#status")).to_contain_text("Ready to import")
            registry_table = frame.get_by_role("table", name="Registry column mapping")
            await expect(
                registry_table.get_by_role("row").filter(has_text="Lot <batch>")
            ).to_contain_text("batch_id")
            await expect(
                frame.get_by_role("table", name="Assays column mapping")
                .get_by_role("row")
                .filter(has_text="Reading")
            ).to_contain_text("value")
            await expect(frame.locator("#preview-counts dd")).to_have_text(["4", "4", "6"])
            await expect(frame.locator("#preview-exclusions")).to_contain_text("1 structure record")
            await expect(frame.locator("#preview-structures")).to_contain_text("C[C@@H](O)C(=O)O")
            await expect(frame.locator("#preview-assays")).to_contain_text("Showing 5 of 6")
            await expect(frame.locator("#preview-mapping")).to_contain_text("Source tag")
            await expect(frame.locator("#preview-structures")).to_contain_text(
                "Additional source columns are retained"
            )
            await expect(frame.locator("#preview-assays")).to_contain_text(
                "Omitted from sample (600 characters)"
            )
            assay_table = frame.get_by_role("table", name="Sample assay observations")
            await expect(
                assay_table.get_by_role("row").filter(has_text="r02").get_by_role("cell")
            ).to_have_text(["r02", "A", "A1", "DEMO-1", "IC50", "<", "10", "nM"])
            await expect(
                assay_table.get_by_role("row").filter(has_text="r04").get_by_role("cell")
            ).to_have_text(["r04", "C", "C1", "DEMO-1", "IC50", "=", "0.05", "µM"])
            await expect(frame.locator("#records")).to_be_hidden()
            assert not await frame.get_by_role("button").count()
            # A host retaining only the JSON text fallback must show the same approved mapping.
            await mount({"content": ready["content"]}, args)
            await expect(frame.locator("#preview-assays")).to_contain_text("Showing 5 of 6")
            await mount(blocked, invalid_args)
            await expect(frame.locator("#status")).to_contain_text("Needs review")
            await expect(frame.locator("#preview-issues")).to_contain_text("Unknown column")
            await expect(frame.locator("#preview-mapping")).to_contain_text(
                "Unknown column (missing)"
            )
            await expect(frame.locator("#preview-counts dd")).to_have_text(["Unavailable"] * 3)
            await expect(frame.locator("#preview-assays")).to_contain_text("Sample unavailable")
            await expect(frame.locator("#preview-proof")).to_be_hidden()
            assert not await frame.get_by_role("button").count()

            # A wide source maps late columns and an oversized required header exactly.
            # Their presence is authoritative even when their labels are omitted from the widget.
            long_alias = "S" * 170
            extras = [f"Other {i}" for i in range(96)]
            lines = registry.splitlines()
            wide_registry = (
                "\n".join(
                    [
                        ",".join([*extras, lines[0].replace("Structure", long_alias)]),
                        *[",".join(["x"] * len(extras) + [line]) for line in lines[1:]],
                    ]
                )
                + "\n"
            )
            wide_mapping = {**mapping, "registry": {**mapping["registry"], "smiles": long_alias}}
            wide_args = {
                **args,
                "registry_csv": {"text": wide_registry},
                "column_mapping": wide_mapping,
            }
            wide = await preview(wide_args)
            assert wide["structuredContent"]["data"]["ready"] is True
            await mount(wide, wide_args)
            await expect(frame.locator("#preview-mapping")).to_contain_text(
                "Showing 32 of 100 source headers"
            )
            await expect(frame.locator("#preview-mapping")).to_contain_text(
                "68 omitted from this preview"
            )
            await expect(frame.locator("#preview-mapping")).to_contain_text("1 name exceeds")
            await expect(
                registry_table.get_by_role("row").filter(has_text="smiles")
            ).to_contain_text("Source header present (170 characters, name omitted)")
            await expect(
                registry_table.get_by_role("row").filter(has_text="compound_id")
            ).to_contain_text("Registry ID")
            await expect(frame.locator("main")).not_to_contain_text(long_alias)
            wide_args["column_mapping"]["registry"]["smiles"] = "T" * 171
            await mount(await preview(wide_args), wide_args)
            await expect(frame.locator("#status")).to_contain_text("Needs review")
            await expect(
                registry_table.get_by_role("row").filter(has_text="smiles")
            ).to_contain_text("Source header missing (171 characters, name omitted)")
            methods = await page.evaluate(
                "events.filter(e => e.from === 'view').map(e => e.message.method)"
            )
            assert "resources/read" not in methods and "tools/call" not in methods
            assert not calls and not external
        published_after = {
            str(r.uri)
            for r in (await session.list_resources()).resources
            if "/artifacts/" in str(r.uri)
        }
        assert published_after == published_before

    async with connection(None, None, profile="explorer") as plain:
        definition = next(t for t in (await plain.list_tools()).tools if t.name == tool_name)
        assert "ui" not in (definition.meta or {})
        result = await plain.call_tool(tool_name, args)
        assert result.structuredContent["data"] == ready["structuredContent"]["data"]
        assert json.loads(result.content[0].text)["data"] == result.structuredContent["data"]


def test_negotiated_import_preview_maps_headers_and_retains_raw_measurements(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "workspace"))
    playwright = pytest.importorskip("playwright.async_api")
    asyncio.run(render_import_preview(playwright.async_playwright, playwright.expect))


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
