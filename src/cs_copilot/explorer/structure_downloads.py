"""Publish local files from a verified Explorer page without redrawing or replacing files."""

import base64
import hashlib
import io
import json
import os
import tempfile
from contextlib import ExitStack
from itertools import chain
from pathlib import Path


def publish_new_files(files):
    """Stage complete private files and link them without overwriting an existing path."""
    staged = []
    with ExitStack() as cleanup:
        for key, path, contents in files:
            destination = Path(path).expanduser().absolute()
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
                source = Path(temp.name)
                cleanup.callback(source.unlink, missing_ok=True)
                temp.write(contents)
            staged.append((key, source, destination))
        linked = []
        try:
            for _, source, destination in staged:
                os.link(source, destination)
                linked.append((source, destination))
        except OSError:
            for source, destination in reversed(linked):
                if destination.exists() and destination.samefile(source):
                    destination.unlink()
            raise
    return {key: str(destination) for key, _, destination in staged}


def _verified_png(record, native_images):
    from PIL import Image

    from .depiction import HEIGHT, MAX_PNG_BYTES, WIDTH

    if native_images is None:
        data = record.get("data")
        if not isinstance(data, str) or len(data) > 4 * ((MAX_PNG_BYTES + 2) // 3):
            raise ValueError("Missing or oversized encoded structure drawing")
        png = base64.b64decode(data, validate=True)
    else:
        png = next(native_images, None)

    if not isinstance(png, bytes) or not png or len(png) > MAX_PNG_BYTES:
        raise ValueError("Missing or oversized structure PNG")
    if record.get("mime_type") != "image/png" or hashlib.sha256(png).hexdigest() != record.get(
        "sha256"
    ):
        raise ValueError("Structure PNG MIME type or checksum differs from the depiction")
    if (record.get("width"), record.get("height")) != (WIDTH, HEIGHT):
        raise ValueError("Unexpected structure drawing dimensions")
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.size != (WIDTH, HEIGHT):
            raise ValueError("Structure PNG dimensions differ from the depiction")
        image.verify()
    return png


def save_structure_page(
    page, directory, *, images=None, additional_files=(), cursor=None, limit=None
):
    """Save this authorized page, accepting encoded service records or native image bytes."""
    from .depiction import MAX_RECORDS
    from .structure_report import render_structure_report

    directory = Path(directory)
    compounds = page.get("compounds")
    depiction = page.get("depictions")
    if not isinstance(compounds, list) or not isinstance(depiction, dict):
        raise ValueError("The authorized page must include compounds and requested depictions")
    records = depiction.get("records")
    if (
        depiction.get("page_structure_count") != len(compounds)
        or not isinstance(records, list)
        or len(records) != min(len(compounds), MAX_RECORDS)
    ):
        raise ValueError("Structure depiction records disagree with the authorized page")
    native_images = iter(images) if images is not None else None
    metadata = []
    pngs = {}
    for position, (row, record) in enumerate(
        zip(compounds[:MAX_RECORDS], records, strict=True), start=1
    ):
        identity = {
            "compound_id": row["compound_id"],
            "batch_id": row["batch_id"],
            "source_smiles_sha256": hashlib.sha256(row["smiles"].encode("utf-8")).hexdigest(),
        }
        if not isinstance(record, dict) or any(record.get(k) != v for k, v in identity.items()):
            raise ValueError("A drawing disagrees with its compound, batch or source SMILES")
        if "unavailable" in record:
            reason = record["unavailable"]
            if (
                not isinstance(reason, str)
                or not reason
                or any(k in record for k in ("data", "sha256", "mime_type"))
            ):
                raise ValueError("Invalid unavailable structure drawing")
            metadata.append({**identity, "unavailable": reason})
            continue
        filename = f"structure-{position:02d}.png"
        pngs[filename] = _verified_png(record, native_images)
        details = {key: record[key] for key in ("mime_type", "sha256", "width", "height")}
        metadata.append({**identity, **details, "filename": filename})
    if native_images is not None and next(native_images, ...) is not ...:
        raise ValueError("More native images than successful structure drawing records")

    summary = {
        "page_structure_count": len(compounds),
        "omitted_structure_count": len(compounds) - len(records),
        "records": metadata,
    }
    renderer = depiction.get("renderer")
    if renderer is not None:
        if not isinstance(renderer, dict) or not all(
            isinstance(renderer.get(key), str) and renderer[key] for key in ("name", "version")
        ):
            raise ValueError("Invalid structure drawing renderer metadata")
        summary["renderer"] = {key: renderer[key] for key in ("name", "version")}
    result = {**page, "depictions": summary}
    index = {
        "schema_version": 1,
        **{
            key: page[key]
            for key in (
                "run_id",
                "session_id",
                "dataset_ref",
                "map_ref",
                "selection_ref",
                "membership_sha256",
                "next_cursor",
            )
            if key in page
        },
        **summary,
    }
    if cursor is not None:
        index["cursor"] = cursor
    if limit is not None:
        index["limit"] = limit
    outputs = [(name, directory / name, png) for name, png in pngs.items()]
    outputs.extend(
        [
            (
                "structures_index",
                directory / "index.json",
                (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            ),
            (
                "structures_html",
                directory / "index.html",
                render_structure_report(result, metadata, pngs),
            ),
        ]
    )
    result["downloaded"] = publish_new_files(chain(additional_files, outputs))
    return result
