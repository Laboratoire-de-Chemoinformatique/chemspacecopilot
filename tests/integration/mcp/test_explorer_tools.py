"""Two independent stdio clients exchange the same durable Explorer references."""

import asyncio
import base64
import hashlib
import json
import os
import struct
import sys
from contextlib import asynccontextmanager
from importlib.resources import files

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError

pytestmark = pytest.mark.live


@asynccontextmanager
async def _client(
    directory,
    profile,
    run_id=None,
    *,
    compatibility=False,
    handoffs=False,
    session_id="explorer-test",
):
    args = [
        "-m",
        "cs_copilot.mcp",
        "--profile",
        profile,
        "--session-id",
        session_id,
    ]
    if handoffs:
        args.append("--local-handoffs")
    if not compatibility:
        args.append("--no-chatgpt-compat")
    if run_id is not None:
        args += ["--run-id", run_id]
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=directory,
        env={**os.environ, "USE_S3": "false", "AGNO_TELEMETRY": "false"},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def _call(client, operation, *, success=True, **args):
    response = await client.call_tool(f"explorer_{operation}", args)
    assert not response.isError, response.content
    if operation in {"inspect_view", "get_selection", "open_handoff"} and not args.get(
        "include_depictions"
    ):
        assert [block.type for block in response.content] == ["text"]
    envelope = response.structuredContent
    assert envelope["status"] == ("success" if success else "error"), envelope
    return envelope


async def _pictured_page(client, operation, **args):
    result = await client.call_tool("explorer_" + operation, {**args, "include_depictions": True})
    assert not result.isError
    text, *images = result.content
    assert text.type == "text" and json.loads(text.text) == result.structuredContent
    page = result.structuredContent["data"]
    depictions = page["depictions"]
    assert depictions["renderer"]["name"] == "RDKit" and depictions["renderer"]["version"]
    assert depictions["page_structure_count"] == len(page["compounds"])
    records = depictions["records"]
    assert len(records) == min(4, len(page["compounds"]))
    for compound, record in zip(page["compounds"][:4], records, strict=True):
        assert "data" not in record
        assert (record["compound_id"], record["batch_id"]) == (
            compound["compound_id"],
            compound["batch_id"],
        )
        assert (
            record["source_smiles_sha256"]
            == hashlib.sha256(compound["smiles"].encode()).hexdigest()
        )
    available = [record for record in records if "unavailable" not in record]
    for record, image in zip(available, images, strict=True):
        assert image.type == "image" and record["mime_type"] == image.mimeType == "image/png"
        png = base64.b64decode(image.data, validate=True)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack(">II", png[16:24]) == (record["width"], record["height"]) == (320, 220)
        assert record["sha256"] == hashlib.sha256(png).hexdigest()
    return page


async def _exercise(tmp_path):
    source = files("cs_copilot.examples").joinpath("explorer_v1")
    inputs = {
        name.replace(".", "_"): {"text": source.joinpath(name).read_text()}
        for name in ("registry.csv", "assays.csv", "structures.sdf")
    }
    async with _client(tmp_path, "explorer") as writer:
        tools = {tool.name: tool for tool in (await writer.list_tools()).tools}
        inventory = {name: tool.annotations for name, tool in tools.items()}
        assert set(inventory) == {
            "explorer_preview_import",
            "explorer_import_dataset",
            "explorer_open_map",
            "explorer_inspect_view",
            "explorer_save_selection",
            "explorer_get_selection",
            "explorer_compare_selections",
            "explorer_export_selection",
        }
        readonly = {name for name, ann in inventory.items() if ann.readOnlyHint}
        assert readonly == {
            "explorer_preview_import",
            "explorer_get_selection",
            "explorer_inspect_view",
            "explorer_compare_selections",
        }
        for name in ("explorer_inspect_view", "explorer_save_selection"):
            schema = tools[name].inputSchema
            assert "region" not in schema["required"]
            rectangle = next(
                s for s in schema["properties"]["region"]["anyOf"] if s["type"] == "array"
            )
            assert rectangle["minItems"] == rectangle["maxItems"] == 2
            assert rectangle["items"]["type"] == "string"
        for name in ("explorer_inspect_view", "explorer_get_selection"):
            option = tools[name].inputSchema["properties"]["include_depictions"]
            assert option["type"] == "boolean" and option["default"] is False
            assert tools[name].outputSchema["type"] == "object"

        # A transport attachment can refer only to immutable bytes in this run.
        invalid = {**inputs, "registry_csv": {"artifact_ref": str(tmp_path / "unregistered.csv")}}
        await _call(writer, "import_dataset", success=False, **invalid)
        imported = await _call(writer, "import_dataset", **inputs)
        dataset = imported["data"]
        assert dataset["dataset_ref"].rsplit("/", 1)[1] in imported["artifact_ids"]
        [item] = (await writer.read_resource(dataset["dataset_ref"])).contents
        source_refs = json.loads(item.text)["source_refs"]
        referenced = {
            name.replace(".", "_"): {"artifact_ref": ref} for name, ref in source_refs.items()
        }
        reused = await _call(writer, "import_dataset", **referenced)
        assert reused["data"]["dataset_ref"] == dataset["dataset_ref"]

        mapped = (await _call(writer, "open_map", dataset_ref=dataset["dataset_ref"]))["data"]
        region = (
            await _call(writer, "inspect_view", map_ref=mapped["map_ref"], nodes=["N7"], limit=1)
        )["data"]
        assert region["next_cursor"] == 1
        region = (
            await _call(writer, "inspect_view", map_ref=mapped["map_ref"], nodes=["N7"], cursor=1)
        )["data"]
        assert [row["observation_id"] for row in region["observations"]] == ["r02", "r03"]
        save_n7 = {
            "map_ref": mapped["map_ref"],
            "nodes": ["N7"],
            "name": "pair",
            "idempotency_key": "save-pair",
        }
        saved = (await _call(writer, "save_selection", **save_n7))["data"]
        newer = (
            await _call(
                writer, "save_selection", map_ref=mapped["map_ref"], nodes=["N3"], name="other"
            )
        )["data"]
        cached = await _call(writer, "save_selection", **save_n7)
        assert cached["data"] == saved and cached["metrics"]["cached"]
        manifest_uri = f"cscopilot://runs/{dataset['run_id']}/manifest.json"
        [manifest] = (await writer.read_resource(manifest_uri)).contents
        working_set = json.loads(manifest.text)["working_set"]
        assert working_set["current"]["selection"] == newer["selection_ref"]
        assert working_set["aliases"]["pair"] == [saved["selection_ref"]]
        # N7 and N5 are the upper-left and lower-right corners, respectively.
        args = {"map_ref": mapped["map_ref"], "region": ["N7", "N5"]}
        rectangle = (await _call(writer, "save_selection", **args))["data"]
        assert rectangle["region"] == ["N4", "N8"]
        assert rectangle["membership_sha256"] == saved["membership_sha256"]
        assert [r["observation_id"] for r in rectangle["observations"]] == ["r01", "r02", "r03"]
        await _call(writer, "save_selection", **args, nodes=["N7"], success=False)
        assert (await writer.call_tool("explorer_inspect_view", {**args, "region": ["N7"]})).isError
        exported = (await _call(writer, "export_selection", selection_ref=saved["selection_ref"]))[
            "data"
        ]
        [csv] = (await writer.read_resource(exported["csv_ref"])).contents
        assert hashlib.sha256(csv.text.encode()).hexdigest() in exported["output_sha256"].values()

    async with _client(tmp_path, "explorer-readonly", dataset["run_id"]) as reader:
        assert {tool.name for tool in (await reader.list_tools()).tools} == readonly - {
            "explorer_preview_import"
        }
        inspected = (
            await _call(reader, "inspect_view", map_ref=mapped["map_ref"], region=["N8", "N4"])
        )["data"]
        assert inspected["region"] == rectangle["region"]
        assert inspected["compounds"] == rectangle["compounds"]
        assert inspected["observations"] == rectangle["observations"]
        reopened = (await _call(reader, "get_selection", selection_ref=rectangle["selection_ref"]))[
            "data"
        ]
        assert reopened["region"] == inspected["region"]
        selection = (await _call(reader, "get_selection", selection_ref=saved["selection_ref"]))[
            "data"
        ]
        assert selection["membership_sha256"] == saved["membership_sha256"]
        assert [r["observation_id"] for r in selection["observations"]] == ["r01", "r02", "r03"]
        assert "depictions" not in selection and "depictions" not in inspected
        pictures = await _pictured_page(
            reader, "get_selection", selection_ref=saved["selection_ref"]
        )
        assert pictures["membership_sha256"] == selection["membership_sha256"]
        assert pictures["observations"] == selection["observations"]
        assert len({r["sha256"] for r in pictures["depictions"]["records"]}) == 2  # opposite stereo
        page = await _pictured_page(
            reader,
            "inspect_view",
            map_ref=mapped["map_ref"],
            region=["N4", "N8"],
            cursor=1,
            limit=1,
        )
        assert page["depictions"]["records"] == pictures["depictions"]["records"][1:2]
        no_structures = await _pictured_page(
            reader, "get_selection", selection_ref=saved["selection_ref"], cursor=2
        )
        assert not no_structures["depictions"]["records"] and no_structures["observations"]
        await _call(
            reader, "get_selection", selection_ref="unknown", include_depictions=True, success=False
        )
        comparison = (
            await _call(
                reader,
                "compare_selections",
                left_ref=saved["selection_ref"],
                right_ref=saved["selection_ref"],
            )
        )["data"]
        assert comparison["observations"]["both"]["count"] == 3
        assert (
            await reader.call_tool(
                "explorer_export_selection", {"selection_ref": saved["selection_ref"]}
            )
        ).isError

    async with _client(tmp_path, "explorer", compatibility=True) as other_run:
        await _call(other_run, "get_selection", success=False, selection_ref=saved["selection_ref"])
        await _call(other_run, "import_dataset", success=False, **referenced)
        assert saved["selection_ref"] not in {
            str(item.uri) for item in (await other_run.list_resources()).resources
        }
        with pytest.raises(McpError):
            await other_run.read_resource(saved["selection_ref"])
        catalog = await other_run.call_tool("fetch", {"id": "catalog:runs"})
        assert not catalog.isError and dataset["run_id"] not in catalog.structuredContent["text"]
        foreign = saved["selection_ref"].removeprefix("cscopilot://runs/")
        assert (await other_run.call_tool("fetch", {"id": "resource:" + foreign})).isError


def test_import_select_export_and_resume_readonly_in_independent_clients(tmp_path):
    asyncio.run(_exercise(tmp_path))


def test_image_blocks_skip_unavailable_rows_and_stop_after_four_records(tmp_path):
    async def check():
        async with _client(tmp_path, "explorer") as client:
            registry = (
                "compound_id,batch_id,smiles\nA,1,CO\nB,1,"
                + "C" * 129
                + "\nC,1,CO\nD,1,CCO\nE,1,CN\n"
            )
            assays = "observation_id,compound_id,batch_id,assay_id,endpoint,relation,value,unit\n"
            dataset = await _call(
                client,
                "import_dataset",
                registry_csv={"text": registry},
                assays_csv={"text": assays},
            )
            mapped = await _call(client, "open_map", dataset_ref=dataset["data"]["dataset_ref"])
            page = await _pictured_page(client, "inspect_view", map_ref=mapped["data"]["map_ref"])
            images = page["depictions"]
            assert images["page_structure_count"] == 5
            first, too_large, same_structure, different = images["records"]
            assert [r["compound_id"] for r in images["records"]] == ["A", "B", "C", "D"]
            assert too_large["unavailable"] and "sha256" not in too_large
            assert first["sha256"] == same_structure["sha256"] != different["sha256"]

    asyncio.run(check())


@pytest.fixture
def handoff_source(tmp_path, monkeypatch):
    from cs_copilot.explorer import service
    from cs_copilot.mcp.profiles import _supports_local_handoffs
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    if not _supports_local_handoffs():
        pytest.skip("Local selection handoffs require directory-relative no-follow file access")
    workspace = tmp_path / "shared"
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(workspace))
    monkeypatch.setenv("USE_S3", "false")
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    secret_record = "selected-record-private-to-this-page"
    with S3.scoped_session_prefix("sessions/author"):
        source = RunContext.create("mcp-session", session_state={}, session_id="author")
        dataset = service.import_dataset(
            source,
            fixture.joinpath("registry.csv").read_bytes(),
            fixture.joinpath("assays.csv").read_bytes().replace(b"r01", secret_record.encode()),
            fixture.joinpath("structures.sdf").read_bytes(),
        )
        mapped = service.open_map(source, dataset["dataset_ref"])
        saved = service.save_selection(source, mapped["map_ref"], compounds=["A"])
        source.complete()
    return workspace, source, saved, secret_record


def test_local_handoffs_cross_only_the_selected_records_and_keep_audits_private(
    tmp_path, handoff_source
):
    from cs_copilot.storage import S3
    from cs_copilot.workflows import RunContext

    workspace, source, saved, secret_record = handoff_source
    source_artifacts = set(source.run.artifacts)
    source_working_set = source.run.working_set

    async def exercise():
        ref = saved["selection_ref"]
        async with _client(
            tmp_path, "explorer", source.layout.run_id, session_id="author", handoffs=True
        ) as writer:
            tools = {t.name: t for t in (await writer.list_tools()).tools}
            share_tool = tools["explorer_share_selection"]
            assert share_tool.annotations.idempotentHint and not share_tool.annotations.readOnlyHint
            assert set(share_tool.inputSchema["properties"]) == {"selection_ref", "include_exports"}
            assert share_tool.inputSchema["properties"]["include_exports"]["default"] is False
            share = (await _call(writer, "share_selection", selection_ref=ref))["data"]
            repeated = (await _call(writer, "share_selection", selection_ref=ref))["data"]
            assert repeated == share
        handle = share["handoff_ref"]
        async with _client(
            tmp_path, "explorer-readonly", session_id="recipient", handoffs=True, compatibility=True
        ) as reader:
            tools = {t.name: t for t in (await reader.list_tools()).tools}
            assert "explorer_share_selection" not in tools
            assert "explorer_export_handoff" not in tools
            compare = tools["explorer_compare_handoffs"]
            assert compare.annotations.readOnlyHint and compare.annotations.idempotentHint
            assert not compare.annotations.openWorldHint and not compare.annotations.destructiveHint
            refs = {"left_handoff_ref": handle, "right_handoff_ref": handle}
            assert (
                set(compare.inputSchema["required"])
                == set(compare.inputSchema["properties"])
                == set(refs)
            )
            assert all(
                field.get("writeOnly") for field in compare.inputSchema["properties"].values()
            )
            same = await _call(reader, "compare_handoffs", **refs)
            assert not same["artifact_ids"] and same["data"]["source_compounds"]["both"][
                "preview"
            ] == ["A"]
            assert "comparison_map" not in same["data"]
            token = handle.rsplit("/", 1)[-1]
            # Missing/invalid fields can otherwise expose raw values in schema validation messages.
            for invalid in ({"left_handoff_ref": handle}, {**refs, "right_handoff_ref": [handle]}):
                error = await reader.call_tool("explorer_compare_handoffs", invalid)
                assert error.isError
                assert not any(
                    fragment in error.model_dump_json() for fragment in (token[:12], token[-12:])
                )
            denied = await _call(
                reader,
                "compare_handoffs",
                **{**refs, "right_handoff_ref": "missing"},
                success=False,
            )
            assert token not in json.dumps(denied) and token not in json.dumps(same)
            assert (
                await reader.call_tool("explorer_export_handoff", {"handoff_ref": handle})
            ).isError
            opened = tools["explorer_open_handoff"]
            assert opened.annotations.readOnlyHint and not opened.annotations.openWorldHint
            assert set(opened.inputSchema["properties"]) == {
                "handoff_ref",
                "cursor",
                "limit",
                "include_depictions",
            }
            page = (await _call(reader, "open_handoff", handoff_ref=handle))["data"]
            assert (
                page["selection_ref"] == ref
                and page["membership_sha256"] == saved["membership_sha256"]
            )
            assert secret_record in {row["observation_id"] for row in page["observations"]}
            assert {c["compound_id"] for c in page["compounds"]} == {"A"}
            assert "map_summary" not in page
            pictured = await _pictured_page(reader, "open_handoff", handoff_ref=handle)
            assert pictured["compounds"] == page["compounds"] and "depictions" not in page
            assert pictured["membership_sha256"] == page["membership_sha256"]
            results = (await reader.call_tool("search", {"query": handle})).structuredContent[
                "results"
            ]
            assert all(
                handle not in str(item) and source.layout.run_id not in str(item)
                for item in results
            )
            assert (await reader.call_tool("fetch", {"id": handle})).isError
            with pytest.raises(McpError):
                await reader.read_resource(ref)
            with pytest.raises(McpError):
                await reader.read_resource(handle)
            await _call(reader, "get_selection", success=False, selection_ref=ref)
            await _call(reader, "open_handoff", success=False, handoff_ref="missing")
        return handle

    handle = asyncio.run(exercise())
    with S3.scoped_session_prefix("sessions/author"):
        after = RunContext.load(source.layout.run_id, session_id="author").run
    assert after.status.value == "completed" and set(after.artifacts) == source_artifacts
    assert after.working_set == source_working_set
    # Event resources (also available via search/fetch) may retain outcome and
    # timing, but never the bearer or the covered source measurements.
    recipient = workspace / "sessions" / "recipient"
    events = list(recipient.rglob("*.jsonl"))
    assert events
    for path in recipient.rglob("*"):
        if path.is_file():
            body = path.read_bytes()
            assert handle.removeprefix("cscopilot://handoffs/").encode() not in body
            assert secret_record.encode() not in body
            assert b"iVBORw0KGgo" not in body


def test_export_handoff_delivers_selected_bytes_to_an_independent_run(tmp_path, handoff_source):
    workspace, source, saved, selected_observation = handoff_source
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    sdf = fixture.joinpath("structures.sdf").read_bytes()
    assays = (
        fixture.joinpath("assays.csv").read_bytes().replace(b"r01", selected_observation.encode())
    )
    expected = {
        "sdf": sdf.split(b"$$$$\n", 1)[0] + b"$$$$\n",
        "csv": b"".join(assays.splitlines(keepends=True)[:3]),
    }

    async def transfer():
        async with _client(
            tmp_path, "explorer", source.layout.run_id, session_id="author", handoffs=True
        ) as sender:
            ref = saved["selection_ref"]
            plain = (await _call(sender, "share_selection", selection_ref=ref))["data"][
                "handoff_ref"
            ]
            grant = (
                await _call(sender, "share_selection", selection_ref=ref, include_exports=True)
            )["data"]
            allowed = grant["handoff_ref"]
            assert allowed != plain and grant["include_exports"]
            reissued = (
                await _call(sender, "share_selection", selection_ref=ref, include_exports=False)
            )["data"]
            assert reissued["handoff_ref"] == plain and not reissued["include_exports"]
        async with _client(
            tmp_path, "explorer", session_id="exporter", handoffs=True, compatibility=True
        ) as receiver:
            tools = {tool.name: tool for tool in (await receiver.list_tools()).tools}
            tool = tools["explorer_export_handoff"]
            assert tool.annotations.idempotentHint and not tool.annotations.readOnlyHint
            assert not tool.annotations.destructiveHint and not tool.annotations.openWorldHint
            assert set(tool.inputSchema["properties"]) == {"handoff_ref", "continue_analysis"}
            option = tool.inputSchema["properties"]["continue_analysis"]
            assert option["type"] == "boolean" and option["default"] is False
            await _call(receiver, "export_handoff", handoff_ref=plain, success=False)
            await _call(
                receiver, "export_handoff", handoff_ref=plain, continue_analysis=True, success=False
            )
            malformed = await receiver.call_tool(
                "explorer_export_handoff", {"handoff_ref": allowed, "continue_analysis": [allowed]}
            )
            assert (
                malformed.isError and allowed.rsplit("/", 1)[-1] not in malformed.model_dump_json()
            )
            resources = {str(r.uri) for r in (await receiver.list_resources()).resources}
            assert not any("/artifacts/" in uri for uri in resources)
            [manifest_uri] = [uri for uri in resources if uri.endswith("/manifest.json")]
            run_id = manifest_uri.removeprefix("cscopilot://runs/").split("/", 1)[0]
            # Two independent stdio servers race to publish the same first export.
            async with _client(
                tmp_path, "explorer", run_id, session_id="exporter", handoffs=True
            ) as peer:
                first, second = await asyncio.gather(
                    _call(receiver, "export_handoff", handoff_ref=allowed),
                    _call(peer, "export_handoff", handoff_ref=allowed),
                )
            result = first["data"]
            assert result == second["data"]
            assert result["session_id"] == "exporter" and result["run_id"] != source.layout.run_id
            assert result["membership_sha256"] == saved["membership_sha256"]
            prefix = f"cscopilot://runs/{result['run_id']}/"
            refs = {result[key] for key in ("sdf_ref", "csv_ref", "manifest_ref", "provenance_ref")}
            assert all(ref.startswith(prefix + "artifacts/") for ref in refs)
            assert {ref.rsplit("/", 1)[-1] for ref in refs} == set(first["artifact_ids"]) | set(
                second["artifact_ids"]
            )
            registered = {str(r.uri) for r in (await receiver.list_resources()).resources}
            assert refs <= registered and not any(source.layout.run_id in uri for uri in registered)
            for kind, expected_bytes in expected.items():
                [item] = (await receiver.read_resource(result[kind + "_ref"])).contents
                actual = (
                    item.text.encode()
                    if hasattr(item, "text")
                    else base64.b64decode(item.blob, validate=True)
                )
                assert actual == expected_bytes
                assert hashlib.sha256(actual).hexdigest() == result["output_sha256"][kind]
            [manifest] = (await receiver.read_resource(prefix + "manifest.json")).contents
            records = json.loads(manifest.text)["artifacts"]
            assert all(r["producer_tool"] == "explorer_export_handoff" for r in records)
            spans = {first["trace"]["span_id"], second["trace"]["span_id"]}
            assert len(spans) == 2 and all(
                r["provenance"]["invocation_span_id"] in spans for r in records
            )
            assert (await _call(receiver, "export_handoff", handoff_ref=allowed))["data"] == result
            assert "dataset_ref" not in result and "continuation_ref" not in result
            arguments = {"handoff_ref": allowed, "continue_analysis": True}
            child = (await _call(receiver, "export_handoff", **arguments))["data"]
            assert all(child[key] == value for key, value in result.items())
            assert child["dataset_ref"].startswith(prefix) and child["continuation_ref"].startswith(
                prefix
            )
            [active] = (await receiver.read_resource(prefix + "manifest.json")).contents
            assert json.loads(active.text)["working_set"]["current"] == {
                "dataset": child["dataset_ref"]
            }
            mapped = (await _call(receiver, "open_map", dataset_ref=child["dataset_ref"]))["data"]
            selected = (
                await _call(receiver, "save_selection", map_ref=mapped["map_ref"], compounds=["A"])
            )["data"]
            async with _client(
                tmp_path, "explorer", run_id, session_id="exporter", handoffs=True
            ) as reconnected:
                replay = await _call(reconnected, "export_handoff", **arguments)
                assert replay["metrics"]["cached"] and replay["data"] == child
                [recovered] = (await reconnected.read_resource(prefix + "manifest.json")).contents
                state = json.loads(recovered.text)
                assert state["working_set"]["current"]["selection"] == selected["selection_ref"]
                records = state["artifacts"]
            # A successful export must never satisfy a subsequent retry from an in-memory cache.
            record = source.run.artifacts[saved["selection_ref"].rsplit("/", 1)[-1]]
            original = (
                workspace
                / "sessions"
                / "author"
                / source.layout.artifact_rel_path(record.relative_path)
            )
            original.write_bytes(b"corrupt source selection")
            await _call(receiver, "export_handoff", handoff_ref=allowed, success=False)
            await _call(receiver, "export_handoff", **arguments, success=False)
            [after] = (await receiver.read_resource(prefix + "manifest.json")).contents
            assert json.loads(after.text)["artifacts"] == records
            with pytest.raises(McpError):
                await receiver.read_resource(saved["selection_ref"])
            source_id = "resource:" + saved["selection_ref"].removeprefix("cscopilot://runs/")
            assert (await receiver.call_tool("fetch", {"id": source_id})).isError
            return plain, allowed

    handles = asyncio.run(transfer())
    recipient = workspace / "sessions" / "exporter"
    for path in recipient.rglob("*"):
        if path.is_file():
            body = path.read_bytes()
            assert all(
                handle.removeprefix("cscopilot://handoffs/").encode() not in body
                for handle in handles
            )
            if path.suffix == ".jsonl":
                assert selected_observation.encode() not in body
