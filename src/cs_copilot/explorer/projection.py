"""Verified, data-only exchange between fitted GTM projection and the CPU Explorer."""

from __future__ import annotations

import hashlib
import math

from cs_copilot.storage import S3
from cs_copilot.workflows import ArtifactRecord, RunContext

from .artifacts import ExplorerStore
from .registry import prepare_import
from .service import _dataset_snapshot, _document, _json, _mapping_provenance

KIND = "explorer_gtm_projection"
PRODUCER = "gtm_project_explorer_dataset"
MAX_GRID_SIDE = 128
MAX_PROJECTION_BYTES = 64 * 1024 * 1024


def _automatic_record(run, ref, kind, producer, *, accepted=True):
    store = ExplorerStore(run)
    info = store.describe(ref)  # Validates the canonical URI and the owning run.
    record = run.run.artifacts[ref.rsplit("/", 1)[1]]
    if (
        info["kind"] != kind
        or record.trust.value != "internal"
        or record.producer_tool != producer
        or record.provenance.get("registration") != "automatic"
        or not record.provenance.get("invocation_span_id")
    ):
        raise ValueError(f"Expected a registered internal {kind} from {producer}")
    if accepted and not any(
        event.event_type == "tool_progress"
        and event.payload.get("stage") == "result_accepted"
        and event.payload.get("span_id") == record.provenance["invocation_span_id"]
        and event.payload.get("tool_name") == producer
        for event in run.events
    ):
        raise ValueError(f"The {producer} result has not been accepted by this run")
    return record


def trusted_model_record(run: RunContext, model_ref: str) -> ArtifactRecord:
    """Verify the registered model bytes by streaming. Never load or execute the model."""
    record = _automatic_record(run, model_ref, "gtm_model_path", "gtm_save_model_and_data")
    if not record.relative_path.lower().endswith(".pkl.gz"):
        raise ValueError("Expected a registered GTM model ending in .pkl.gz")
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"):
        return run.verify_artifact(record.artifact_id)


def verified_dataset(run: RunContext, dataset_ref: str) -> dict:
    """Reconcile the Explorer snapshot and parsed identities with the original registered bytes."""
    store = ExplorerStore(run)
    dataset = _document(store, dataset_ref, "explorer_dataset")
    refs = dataset.get("source_refs")
    names = ["registry.csv", "assays.csv"]
    if isinstance(refs, dict) and "structures.sdf" in refs:
        names.append("structures.sdf")
    if not isinstance(refs, dict) or set(refs) != set(names):
        raise ValueError("Unexpected original dataset source files")
    if store.describe(dataset_ref)["parents"] != [refs[name] for name in names]:
        raise ValueError("Original dataset files differ from the registered parents")
    originals = {}
    for name in names:
        if store.describe(refs[name])["kind"] != "explorer_source":
            raise ValueError("Expected an original Explorer source file")
        originals[name] = store.read(refs[name])
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in originals.items()}
    mapping = dataset.get("column_mapping")
    snapshot = _dataset_snapshot(hashes, mapping)
    if dataset.get("source_sha256") != hashes or dataset.get("snapshot_sha256") != snapshot:
        raise ValueError("Original dataset checksums disagree with the snapshot")
    records, preview = prepare_import(
        originals["registry.csv"],
        originals["assays.csv"],
        originals.get("structures.sdf"),
        column_mapping=mapping,
    )
    provenance = _mapping_provenance(preview)
    if any(dataset.get(key) != provenance.get(key) for key in ("column_mapping", "preview_sha256")):
        raise ValueError(
            "The stored column mapping or preview digest differs from the source interpretation"
        )
    if any(dataset.get(name) != rows for name, rows in records.items()):
        raise ValueError("Dataset rows disagree with the original source records")
    return dataset


def _fields(record, names, label):
    if not isinstance(record, dict) or set(record) != set(names.split()):
        raise ValueError(f"Unexpected {label} fields")


def _validate_method(method):
    _fields(
        method,
        "name descriptor_type descriptor_column chemographykit_version assignment_rule origin x y descriptor_profile",
        "projection method",
    )
    required = {
        "name": "fitted-gtm/v1",
        "descriptor_type": "morgan",
        "descriptor_column": "morgan_fingerprint",
        "assignment_rule": "max_responsibility_lowest_node_id",
        "origin": "lower-left",
        "x": "GTM grid x",
        "y": "GTM grid y",
    }
    if any(method[key] != value for key, value in required.items()):
        raise ValueError("Unsupported fitted GTM method or assignment convention")
    profile = method["descriptor_profile"]
    expected = {
        "schema_version": 1,
        "descriptor_type": "morgan",
        "descriptor_column": "morgan_fingerprint",
        "fingerprint": "Morgan count",
        "radius": 2,
        "n_features": 1024,
        "standardization": "chemspace-standardize/v1",
        "remove_stereochemistry": True,
    }
    _fields(profile, " ".join([*expected, "rdkit_version"]), "descriptor profile")
    if any(
        type(profile[key]) is not type(value) or profile[key] != value
        for key, value in expected.items()
    ):
        raise ValueError("Unsupported descriptor profile")
    for version in (method["chemographykit_version"], profile["rdkit_version"]):
        if not isinstance(version, str) or not version.strip() or len(version) > 128:
            raise ValueError("A fitted projection requires the recorded package versions")


def validate_projection(doc, dataset, *, dataset_ref: str, model_sha256: str) -> None:
    """Validate the v1 geometry, density and complete partition of original compound/batch records."""
    _fields(
        doc,
        "schema_version dataset_ref source_snapshot_sha256 model_ref model_sha256 method nodes assignments exclusions",
        "projection",
    )
    if type(doc["schema_version"]) is not int or doc["schema_version"] != 1:
        raise ValueError("Unsupported fitted projection schema")
    if (doc["dataset_ref"], doc["source_snapshot_sha256"], doc["model_sha256"]) != (
        dataset_ref,
        dataset["snapshot_sha256"],
        model_sha256,
    ):
        raise ValueError(
            "Projection does not match the original dataset snapshot or model checksum"
        )
    _validate_method(doc["method"])
    nodes = doc["nodes"]
    if not isinstance(nodes, list) or not 0 < len(nodes) <= MAX_GRID_SIDE**2:
        raise ValueError(f"Expected a fitted node grid up to {MAX_GRID_SIDE} by {MAX_GRID_SIDE}")
    side = math.isqrt(len(nodes))
    if side**2 != len(nodes):
        raise ValueError("Expected a complete square fitted node grid")
    if not isinstance(doc["assignments"], list) or not isinstance(doc["exclusions"], list):
        raise ValueError("Expected assignment and exclusion lists")
    count = len(doc["assignments"])
    ids = set()
    densities = []
    for node in nodes:
        _fields(node, "node_id x y density", "node")
        i, x, y, density = (node[k] for k in ("node_id", "x", "y", "density"))
        if (
            any(type(v) is not int for v in (i, x, y))
            or not 1 <= x <= side
            or not 1 <= y <= side
            or i != (x - 1) * side + y
            or i in ids
        ):
            raise ValueError("Duplicate or incorrect native fitted node coordinates")
        if type(density) not in (int, float) or not 0 <= density <= count * (1 + 1e-5) + 1e-7:
            raise ValueError("Fitted node density must be finite and within the assignment count")
        ids.add(i)
        densities.append(density)
    if not math.isclose(math.fsum(densities), count, rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("Summed node density disagrees with the assigned source records")
    invalid = {(r["compound_id"], r["batch_id"]): r["reason"] for r in dataset["exclusions"]}
    remaining = {(r["compound_id"], r["batch_id"]) for r in dataset["compounds"]}
    for name, extra in (("assignments", "node_id"), ("exclusions", "reason")):
        for item in doc[name]:
            _fields(item, "compound_id batch_id " + extra, "source mapping")
            compound, batch = item["compound_id"], item["batch_id"]
            if not isinstance(compound, str) or not isinstance(batch, str):
                raise ValueError("Expected original compound and batch identifiers")
            key = (compound, batch)
            if key not in remaining:
                raise ValueError("Duplicate or unknown source compound and batch in projection")
            remaining.remove(key)
            if name == "assignments":
                if key in invalid or type(item["node_id"]) is not int or item["node_id"] not in ids:
                    raise ValueError("Invalid assigned source structure or fitted node")
            else:
                reason = item["reason"]
                if not isinstance(reason, str) or not reason.strip() or len(reason) > 256:
                    raise ValueError("Expected a bounded projection exclusion reason")
                if key in invalid and reason != invalid[key]:
                    raise ValueError("Fitted source exclusion disagrees with the original dataset")
    if remaining:
        raise ValueError("Fitted projection omitted original compound and batch records")


def publish_projection(run: RunContext, dataset_ref: str, model_ref: str, doc: dict) -> str:
    """Publish from the native fitted projection tool under its active registration."""
    store = ExplorerStore(run)
    store.require_producer(PRODUCER)
    dataset = verified_dataset(run, dataset_ref)
    model = trusted_model_record(run, model_ref)
    validate_projection(doc, dataset, dataset_ref=dataset_ref, model_sha256=model.sha256)
    if doc["model_ref"] != model_ref:
        raise ValueError("Fitted model reference does not match its registered parent")
    payload = _json(doc)
    if len(payload) > MAX_PROJECTION_BYTES:
        raise ValueError("A fitted projection must be at most 64 MiB")
    ref = store.put(KIND, payload, mime_type="application/json", parents=(dataset_ref, model_ref))
    _automatic_record(run, ref, KIND, PRODUCER, accepted=False)
    return ref


def read_projection(run: RunContext, ref: str, dataset_ref: str, dataset: dict) -> dict:
    """Verify a native projection's ledger, model bytes and immutable parent references."""
    record = _automatic_record(run, ref, KIND, PRODUCER)
    if record.size_bytes > MAX_PROJECTION_BYTES:
        raise ValueError("A fitted projection must be at most 64 MiB")
    store = ExplorerStore(run)
    doc = _document(store, ref, KIND)
    parents = record.provenance.get("parents", [])
    if len(parents) != 2 or parents != [dataset_ref, doc.get("model_ref")]:
        raise ValueError("Fitted projection parents disagree with the dataset or model")
    model = trusted_model_record(run, parents[1])
    validate_projection(doc, dataset, dataset_ref=dataset_ref, model_sha256=model.sha256)
    return doc


def map_geometry(doc: dict, projection_ref: str) -> tuple:
    """Expand only the validated square grid, using native coordinates and node IDs."""
    side = math.isqrt(len(doc["nodes"]))
    grid = [[""] * side for _ in range(side)]
    density = {}
    for node in doc["nodes"]:
        label = f"N{node['node_id']}"
        grid[node["y"] - 1][node["x"] - 1] = label
        density[label] = node["density"]
    points = [
        {"compound_id": a["compound_id"], "batch_id": a["batch_id"], "node": f"N{a['node_id']}"}
        for a in doc["assignments"]
    ]
    evidence = {
        "projection_ref": projection_ref,
        "model_ref": doc["model_ref"],
        "model_sha256": doc["model_sha256"],
        "node_density": density,
        "projection_exclusions": doc["exclusions"],
    }
    return grid, doc["method"], points, evidence
