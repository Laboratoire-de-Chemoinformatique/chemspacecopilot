"""Public NCI and ChEMBL snapshots projected on one shared, frozen GTM."""

import csv
import hashlib
import io
import json
import math
from functools import lru_cache
from importlib.resources import files

LIBRARIES = {"chembl": "ChEMBL37", "nci": "NCI"}
EXAMPLES = {"gtm-v1": "both", "gtm-chembl-v1": "chembl", "gtm-nci-v1": "nci"}


def _read(name: str) -> bytes:
    return files("cs_copilot.examples").joinpath("gtm_v1", name).read_bytes()


def fit_info() -> dict:
    return json.loads(_read("fit.json"))


def _subset(data, batch):
    rows = csv.reader(io.StringIO(data.decode("utf-8")))
    header = next(rows)
    column = header.index("batch_id")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(row for row in rows if row[column] == batch)
    return stream.getvalue().encode()


def gtm_inputs(library="both") -> tuple[bytes, bytes]:
    info = fit_info()
    inputs = {name: _read(name) for name in ("registry.csv", "assays.csv")}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    if hashes != info["source_sha256"]:
        raise ValueError("GTM example sources differ from the fitted snapshot")
    if library != "both":
        inputs = {k: _subset(v, LIBRARIES[library]) for k, v in inputs.items()}
    return inputs["registry.csv"], inputs["assays.csv"]


@lru_cache(maxsize=1)
def example_snapshots():
    from cs_copilot.explorer.service import _dataset_snapshot

    snapshots = {}
    for library in EXAMPLES.values():
        registry, assays = gtm_inputs(library)
        hashes = {
            "registry.csv": hashlib.sha256(registry).hexdigest(),
            "assays.csv": hashlib.sha256(assays).hexdigest(),
        }
        snapshots[_dataset_snapshot(hashes, None)] = library
    if snapshots.get(fit_info()["snapshot_sha256"]) != "both":
        raise ValueError("GTM example snapshot checksum mismatch")
    return snapshots


def _bundle():
    info = fit_info()
    raw = _read("projection.json")
    if hashlib.sha256(raw).hexdigest() != info["projection_sha256"]:
        raise ValueError("GTM example projection checksum mismatch")
    bundle = json.loads(raw)
    doc, layers = bundle["projection"], bundle["layers"]
    if (
        doc["dataset_ref"] != "cscopilot://examples/gtm-v1"
        or doc["model_ref"] != ("sha256:" + info["model_sha256"])
        or doc["source_snapshot_sha256"] != info["snapshot_sha256"]
    ):
        raise ValueError("Unexpected GTM example identity")
    if set(layers) != set(LIBRARIES.values()):
        raise ValueError("Unexpected GTM libraries")
    for node, *parts in zip(doc["nodes"], *layers.values(), strict=True):
        if any(x < 0 for x in parts) or not math.isclose(sum(parts), node["density"], abs_tol=1e-9):
            raise ValueError("GTM library densities disagree with the joint projection")
    return doc, layers


def example_projection(dataset, dataset_ref):
    from cs_copilot.explorer.projection import validate_projection

    library = example_snapshots().get(dataset["snapshot_sha256"])
    if library is None:
        raise ValueError("Dataset does not match a fitted example snapshot")
    doc, layers = _bundle()
    doc["dataset_ref"] = dataset_ref
    if library != "both":
        batch = LIBRARIES[library]
        doc["source_snapshot_sha256"] = dataset["snapshot_sha256"]
        doc["assignments"] = [r for r in doc["assignments"] if r["batch_id"] == batch]
        for node in doc["nodes"]:
            node["density"] = layers[batch][node["node_id"] - 1]
    validate_projection(
        doc, dataset, dataset_ref=dataset_ref, model_sha256=fit_info()["model_sha256"]
    )
    return doc


def library_densities(snapshot):
    library = example_snapshots()[snapshot]
    _, layers = _bundle()
    return {k: v for k, v in layers.items() if library == "both" or k == LIBRARIES[library]}
