"""Preview user attachments and guard the eventual import over real MCP stdio."""

import asyncio
import hashlib
import json
from importlib.resources import files

import pytest
from test_explorer_tools import _call, _client

pytestmark = pytest.mark.live


async def _manifest(client):
    [uri] = [
        r.uri
        for r in (await client.list_resources()).resources
        if str(r.uri).endswith("/manifest.json")
    ]
    [resource] = (await client.read_resource(uri)).contents
    return json.loads(resource.text)


def test_preview_and_verify_original_bytes_without_writing_on_preview_or_mismatch(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "storage"))
    fixture = files("cs_copilot.examples").joinpath("explorer_v1")
    private_header = "registry-confidential-column"
    private_row = "private-user-measurement"
    registry = "\ufeff" + fixture.joinpath("registry.csv").read_bytes().decode().replace(
        "smiles", private_header
    ).replace("\n", "\r\n")
    assays = fixture.joinpath("assays.csv").read_bytes().decode().replace("r01", private_row)
    inputs = {
        "registry_csv": {"text": registry},
        "assays_csv": {"text": assays},
        "structures_sdf": {"text": fixture.joinpath("structures.sdf").read_bytes().decode()},
    }
    mapping = {"registry": {"smiles": private_header}}

    async def run():
        async with _client(tmp_path, "explorer") as client:
            before = await _manifest(client)
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            preview = tools["explorer_preview_import"]
            assert preview.annotations.readOnlyHint and not preview.annotations.openWorldHint
            fields = preview.inputSchema["properties"]
            assert set(fields) == {
                "registry_csv",
                "assays_csv",
                "structures_sdf",
                "example",
                "column_mapping",
            }
            assert (
                "expected_preview_sha256"
                in tools["explorer_import_dataset"].inputSchema["properties"]
            )
            invalid_schema = await client.call_tool(
                "explorer_preview_import", {**inputs, "column_mapping": {"other": {}}}
            )
            assert invalid_schema.isError
            invalid = (await _call(client, "preview_import", **inputs))["data"]
            assert not invalid["ready"] and invalid["issues"] and invalid["preview_sha256"] is None
            duplicated = {**inputs, "assays_csv": {"text": assays.replace("r02", private_row)}}
            invalid_row = (
                await _call(client, "preview_import", **duplicated, column_mapping=mapping)
            )["data"]
            assert not invalid_row["ready"] and any(
                private_row in issue for issue in invalid_row["issues"]
            )
            rejected = await _call(
                client, "import_dataset", success=False, **duplicated, column_mapping=mapping
            )
            assert "explorer_preview_import" in rejected["error"]["message"]
            standard = (await _call(client, "preview_import", example="explorer-v1"))["data"]
            assert standard["ready"]
            await _call(client, "preview_import", success=False, example="explorer-v1", **inputs)
            envelope = await _call(client, "preview_import", **inputs, column_mapping=mapping)
            data = envelope["data"]
            assert data["ready"] and not envelope["artifact_ids"]
            assert private_header in data["headers"]["registry"]
            assert data["effective_mapping"]["registry"]["smiles"] == private_header
            assert private_row in {r["observation_id"] for r in data["sample"]["observations"]}
            assert all(len(records) <= 5 for records in data["sample"].values())
            assert data["preview_sha256"] != standard["preview_sha256"]
            digest = data["preview_sha256"]
            changed = {**inputs, "registry_csv": {"text": registry.replace("\r\n", "\n")}}
            await _call(
                client,
                "import_dataset",
                success=False,
                **changed,
                column_mapping=mapping,
                expected_preview_sha256=digest,
            )
            malformed = await client.call_tool(
                "explorer_import_dataset",
                {**inputs, "column_mapping": mapping, "expected_preview_sha256": "invalid"},
            )
            assert malformed.isError
            after = await _manifest(client)
            assert before["artifacts"] == after["artifacts"] == []
            assert before["working_set"] == after["working_set"]
            imported = (
                await _call(
                    client,
                    "import_dataset",
                    **inputs,
                    column_mapping=mapping,
                    expected_preview_sha256=digest,
                    idempotency_key="verified-import",
                )
            )["data"]
            changed_guard = await _call(
                client,
                "import_dataset",
                success=False,
                **inputs,
                column_mapping=mapping,
                expected_preview_sha256="0" * 64,
                idempotency_key="verified-import",
            )
            assert "idempotency" in changed_guard["error"]["message"]
            [record] = (await client.read_resource(imported["dataset_ref"])).contents
            doc = json.loads(record.text)
            assert (
                doc["source_sha256"]["registry.csv"]
                == hashlib.sha256(registry.encode()).hexdigest()
            )
            refs = {
                name.replace(".", "_"): {"artifact_ref": ref}
                for name, ref in doc["source_refs"].items()
            }
            verified = await _call(client, "preview_import", **refs, column_mapping=mapping)
            assert verified["data"]["preview_sha256"] == digest and not verified["artifact_ids"]

    asyncio.run(run())
    events = list((tmp_path / "storage").rglob("*.jsonl"))
    assert events
    for event in events:
        audit = event.read_text()
        assert private_row not in audit and private_header not in audit
