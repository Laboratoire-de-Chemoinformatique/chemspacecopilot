"""Create a run-backed example from a fresh MCP client and replay its import."""

import asyncio
import hashlib
import json
from importlib.resources import files

import pytest
from test_explorer_tools import _call, _client

from cs_copilot.execution.idempotency import _request_digest
from cs_copilot.mcp.facades.explorer import TextAttachment

pytestmark = pytest.mark.live


async def _exercise(tmp_path):
    source = files("cs_copilot.examples").joinpath("explorer_v1")
    names = ("registry.csv", "assays.csv", "structures.sdf")
    inputs = {
        name.replace(".", "_"): {"text": source.joinpath(name).read_text("utf-8")} for name in names
    }
    async with _client(tmp_path, "explorer") as client:
        for invalid in (
            {},
            {"registry_csv": inputs["registry_csv"]},
            {"example": "explorer-v1", "structures_sdf": inputs["structures_sdf"]},
        ):
            await _call(client, "import_dataset", success=False, **invalid)
        unknown = await client.call_tool("explorer_import_dataset", {"example": "missing"})
        assert unknown.isError
        options = {"example": "explorer-v1", "idempotency_key": "bundled-example"}
        imported = (await _call(client, "import_dataset", **options))["data"]
        attached = await _call(client, "import_dataset", **inputs, idempotency_key="attached")
        assert attached["data"]["dataset_ref"] == imported["dataset_ref"]
        assert attached["data"]["snapshot_sha256"] == imported["snapshot_sha256"]
        [resource] = (await client.read_resource(imported["dataset_ref"])).contents
        dataset = json.loads(resource.text)
        assert dataset["source_sha256"] == {
            name: hashlib.sha256(source.joinpath(name).read_bytes()).hexdigest() for name in names
        }
        mapped = (await _call(client, "open_map", dataset_ref=imported["dataset_ref"]))["data"]
        saved = (
            await _call(
                client,
                "save_selection",
                map_ref=mapped["map_ref"],
                nodes=["N7"],
                name="Stereo pair",
            )
        )["data"]
        assert saved["counts"] == {
            "source_compounds": 2,
            "structure_records": 2,
            "assay_observations": 3,
        }
        assert [
            (r["observation_id"], r["relation"], r["value"], r["unit"])
            for r in saved["observations"]
        ] == [("r01", "=", "10", "nM"), ("r02", "<", "10", "nM"), ("r03", "=", "20", "nM")]
    async with _client(tmp_path, "explorer", imported["run_id"]) as client:
        replay = await _call(client, "import_dataset", **options)
        assert replay["metrics"]["cached"] and replay["data"] == imported
        replay = await _call(
            client,
            "import_dataset",
            **inputs,
            example=None,
            column_mapping=None,
            expected_preview_sha256=None,
            idempotency_key="attached",
        )
        assert replay["metrics"]["cached"] and replay["data"] == attached["data"]

    # The attachment-only receipt used these exact arguments before the example field existed.
    original = _request_digest({key: TextAttachment(**item) for key, item in inputs.items()}, {})
    bundled = _request_digest({"example": "explorer-v1", **dict.fromkeys(inputs)}, {})
    stored = {
        json.loads(line)["payload"].get("operation_receipt", {}).get("request_digest")
        for path in tmp_path.rglob("*.jsonl")
        for line in path.read_text("utf-8").splitlines()
    }
    assert {original, bundled} <= stored


def test_bundled_example_matches_source_files_and_legacy_receipts(tmp_path):
    asyncio.run(_exercise(tmp_path))
