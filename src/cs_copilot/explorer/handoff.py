"""Private bearer references to one verified selection in a local Explorer workspace."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from cs_copilot.storage import S3, is_s3_enabled, validate_identifier
from cs_copilot.storage.client import _open_existing_directory_tree, local_storage_root
from cs_copilot.workflows import ArtifactIntegrityError, RunContext, WorkflowRuntimeError

from .artifacts import ExplorerStore
from .comparison import compare_shared_memberships
from .project_pins import (
    _check_state_parent,
    _private,
    _selection_target,
    _verify_selection_graph,
    verified_selection,
)
from .service import (
    _MAX_INLINE_MAP_CELLS,
    _load_map_inputs,
    _publish,
    _read_selection,
    _verified_selection_rows,
    _with_page_depictions,
    read_selection_export,
)

_PREFIX = "cscopilot://handoffs/"
_TOKEN = re.compile(r"[a-f0-9]{64}")
_PAGE_FIELDS = (
    "session_id",
    "run_id",
    "dataset_ref",
    "map_ref",
    "selection_ref",
    "view_ref",
    "figure_ref",
    "model_ref",
    "projection_ref",
    "membership_sha256",
    "counts",
    "compounds",
    "observations",
    "measurement_evidence",
    "next_cursor",
)


def _workspace():
    root = local_storage_root()
    if (
        is_s3_enabled()
        or not root.is_absolute()
        or ".." in root.parts
        or root.anchor.startswith(("//", "\\\\"))
    ):
        raise ValueError(
            "Selection handoffs require an explicitly configured absolute local workspace"
        )
    # Reject linked ancestors before using a path with the SQLite filesystem API.
    os.close(_open_existing_directory_tree(root))
    _check_state_parent(
        root / ".chemspace-handoffs",
        storage="private selection handoff storage",
        guidance="Create the source run in a private local workspace you own and configure both clients to use it.",
    )
    return root


@contextmanager
def _database(root, *, create):
    directory = root / ".chemspace-handoffs"
    path = directory / "selections.sqlite3"
    try:
        if create:
            directory.mkdir(mode=0o700, exist_ok=True)
        _private(directory.lstat(), directory=True)
        flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            _private(os.fstat(fd), directory=False)
        finally:
            os.close(fd)
    except FileNotFoundError:
        raise ValueError("Unknown selection handoff in this workspace") from None
    for suffix in ("-journal", "-wal", "-shm"):
        try:
            info = Path(str(path) + suffix).lstat()
        except FileNotFoundError:
            continue
        _private(info, directory=False)
    mode = "rw" if create else "ro"
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=15)) as db:
            if create:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS selections_v1 "
                    "(target TEXT PRIMARY KEY, nonce BLOB NOT NULL, token TEXT NOT NULL UNIQUE)"
                )
            yield db
            if create:
                db.commit()
    except sqlite3.Error as exc:
        raise ValueError("Could not access the private selection handoff store") from exc


def _token(target, nonce):
    # The random nonce makes the URI unguessable. Its digest also binds the exact
    # target, so replacing a database row cannot redirect an existing URI.
    if not isinstance(nonce, bytes) or len(nonce) != 32:
        raise ValueError("Invalid selection handoff record")
    return hashlib.sha256(nonce + target.encode("utf-8")).hexdigest()


def _load_bound_run(run):
    bound = RunContext.load(run.layout.run_id, session_id=run.layout.session_id)
    if run.run is None or bound.run.trace_id != run.run.trace_id:
        raise ValueError("The configured workspace differs from the active run")
    return bound


def share_selection(run: RunContext, selection_ref: str, *, include_exports: bool = False) -> dict:
    """Issue the same unguessable reference on retries for this immutable selection."""
    if type(include_exports) is not bool:
        raise ValueError("include_exports must be a boolean")
    root = _workspace()
    with S3.scoped_session_prefix(f"sessions/{run.layout.session_id}"), S3.secure_local_reads():
        source = _load_bound_run(run)
        target, page = verified_selection(source, selection_ref)
    # A copied grant database cannot redirect an existing handle into another workspace.
    grant = {"workspace": str(root), **target}
    # Omitting the default preserves the original serialized grant and URI on retries.
    if include_exports:
        grant["include_exports"] = True
    record = json.dumps(grant, sort_keys=True)
    with _database(root, create=True) as db:
        row = db.execute(
            "SELECT nonce, token FROM selections_v1 WHERE target=?", (record,)
        ).fetchone()
        if row is None:
            nonce = secrets.token_bytes(32)
            token = _token(record, nonce)
            db.execute(
                "INSERT INTO selections_v1(target, nonce, token) VALUES(?, ?, ?)",
                (record, nonce, token),
            )
        else:
            nonce, token = row
            if _token(record, nonce) != token:
                raise ValueError("Invalid selection handoff record")
    return {
        **target,
        "handoff_ref": _PREFIX + token,
        "counts": page["counts"],
        "include_exports": include_exports,
    }


def _handoff_token(handoff_ref):
    if not isinstance(handoff_ref, str) or not handoff_ref.startswith(_PREFIX):
        raise ValueError("Expected a local selection handoff URI")
    token = handoff_ref[len(_PREFIX) :]
    if not _TOKEN.fullmatch(token):
        raise ValueError("Invalid selection handoff URI")
    return token


def _handoff_target(root, db, token):
    row = db.execute("SELECT target, nonce FROM selections_v1 WHERE token=?", (token,)).fetchone()
    if row is None:
        raise ValueError("Unknown selection handoff in this workspace")
    record, nonce = row
    if _token(record, nonce) != token:
        raise ValueError("Invalid selection handoff record")
    target = json.loads(record)
    if target.pop("workspace") != str(root):
        raise ValueError("Selection handoff belongs to a different workspace")
    include_exports = target.pop("include_exports", False)
    if type(include_exports) is not bool:
        raise ValueError("Invalid selection handoff scope")
    for field in ("session_id", "run_id"):
        if validate_identifier(target[field], field=field) != target[field]:
            raise ValueError("Invalid selection handoff record")
    return target, include_exports


def _handoff_targets(*handoff_refs):
    """Read the exact grants from one workspace and one read-only SQLite snapshot."""
    tokens = [_handoff_token(ref) for ref in handoff_refs]
    root = _workspace()
    with _database(root, create=False) as db:
        db.execute("BEGIN")
        targets = {token: _handoff_target(root, db, token) for token in dict.fromkeys(tokens)}
    return [targets[token] for token in tokens]


@contextmanager
def _scoped_handoff_source(handoff_ref, *, require_exports=False):
    """Read the exact bound source under its context-local, read-only storage session."""
    [(target, include_exports)] = _handoff_targets(handoff_ref)
    if require_exports and not include_exports:
        raise PermissionError(
            "This handoff is read-only. Ask the source client to share the selection with include_exports=true."
        )
    session, run_id = target["session_id"], target["run_id"]
    with S3.scoped_session_prefix(f"sessions/{session}"), S3.secure_local_reads():
        # scoped_session_prefix already matches the source: load does not touch the fallback.
        run = RunContext.load(run_id, session_id=session)
        yield run, target, include_exports


@contextmanager
def _verified_handoff(handoff_ref, *, cursor, limit, require_exports=False):
    with _scoped_handoff_source(handoff_ref, require_exports=require_exports) as (
        run,
        target,
        include_exports,
    ):
        actual, page = verified_selection(run, target["selection_ref"], cursor=cursor, limit=limit)
        if actual != target:
            raise ValueError(
                "The saved handoff no longer matches its pinned selection and membership"
            )
        yield run, actual, page, include_exports


def open_handoff(
    handoff_ref: str, *, cursor: int = 0, limit: int = 100, include_depictions: bool = False
) -> dict:
    """Read one page of the shared selection without rebinding the active client's run."""
    with _verified_handoff(handoff_ref, cursor=cursor, limit=limit) as (
        source_run,
        actual,
        page,
        include_exports,
    ):
        result = {key: page[key] for key in _PAGE_FIELDS if key in page}
        result = _with_page_depictions(source_run, result, include_depictions=include_depictions)
    if summary := page.get("map_summary"):
        result["selection_nodes"] = {
            "nodes": [
                {"node": cell["node"], "compound_count": cell["selected_compounds"]}
                for cell in summary["cells"]
                if cell["selected_compounds"]
            ],
            "complete": summary.get("cell_preview", {}).get("complete", True),
        }
    return {
        **result,
        "selection_sha256": actual["selection_sha256"],
        "handoff_ref": handoff_ref,
        "include_exports": include_exports,
    }


def _compare_targets(run, left, right):
    store = ExplorerStore(run)
    selections = {}
    for target in (left, right):
        ref = target["selection_ref"]
        if ref not in selections:
            selections[ref] = _read_selection(store, ref)
        pinned = _selection_target(
            run, ref, store.describe(ref)["sha256"], selections[ref]["membership_sha256"]
        )
        if pinned != target:
            raise ValueError("Shared selection differs from its pinned selection and membership")

    a, b = selections[left["selection_ref"]], selections[right["selection_ref"]]
    map_ref = a["map_ref"]
    if map_ref != b["map_ref"]:
        raise _DifferentSource
    map_doc, dataset, _ = _load_map_inputs(store, map_ref, verify_sources=True)
    for selection in selections.values():
        _verified_selection_rows(selection, map_doc, dataset)

    # Verify the remaining graph (including the two saved views) once. The
    # dataset loader and fitted projection reader already checked these bytes.
    checked = {*selections, map_ref, map_doc["dataset_ref"], *dataset["source_refs"].values()}
    if "projection_ref" in map_doc:
        checked.update((map_doc["projection_ref"], map_doc["model_ref"]))
    _verify_selection_graph(run, selections, verified=checked)

    result = compare_shared_memberships(
        map_doc, a["membership"], b["membership"], _MAX_INLINE_MAP_CELLS
    )
    return {
        "session_id": run.layout.session_id,
        "run_id": run.layout.run_id,
        "map_ref": map_ref,
        "dataset_ref": map_doc["dataset_ref"],
        "left_ref": left["selection_ref"],
        "right_ref": right["selection_ref"],
        "left_selection_sha256": left["selection_sha256"],
        "right_selection_sha256": right["selection_sha256"],
        "left_membership_sha256": left["membership_sha256"],
        "right_membership_sha256": right["membership_sha256"],
        **result,
    }


class _DifferentSource(ValueError):
    def __init__(self):
        super().__init__("Shared selections must belong to the same source session, run and map")


def compare_local_handoffs(left_handoff_ref: str, right_handoff_ref: str) -> dict:
    """Compare grants on one immutable map without exposing records outside their union."""
    (left, _), (right, _) = _handoff_targets(left_handoff_ref, right_handoff_ref)
    if (left["session_id"], left["run_id"]) != (right["session_id"], right["run_id"]):
        raise _DifferentSource
    session = left["session_id"]
    with S3.scoped_session_prefix(f"sessions/{session}"), S3.secure_local_reads():
        try:
            run = RunContext.load(left["run_id"], session_id=session)
            return _compare_targets(run, left, right)
        except _DifferentSource:
            raise
        except ArtifactIntegrityError:
            raise ArtifactIntegrityError(
                "Shared source artifact failed checksum verification"
            ) from None
        except (OSError, ValueError, KeyError, TypeError, WorkflowRuntimeError):
            # Source errors can include paths, raw cell values or out-of-grant IDs.
            raise ValueError(
                "Could not verify the pinned shared selections and their source"
            ) from None


def verify_continuation_source(handoff_ref: str, expected_source: dict) -> None:
    """Revalidate permission, immutable source and membership before replaying a continuation."""
    from .continuation import _verified_inputs

    with _scoped_handoff_source(handoff_ref, require_exports=True) as (run, target, _):
        if target != expected_source:
            raise ValueError("Continuation source differs from the authorized selection")
        _verified_inputs(run, target["selection_ref"], expected=target)


def export_handoff(
    recipient_run: RunContext, handoff_ref: str, *, continue_analysis: bool = False
) -> dict:
    """Publish only granted selection files and a local provenance record in the recipient run."""
    if type(continue_analysis) is not bool:
        raise ValueError("continue_analysis must be a boolean")
    if continue_analysis:
        from .continuation import _continue_export

        return _continue_export(recipient_run, handoff_ref)
    with _verified_handoff(handoff_ref, cursor=0, limit=1, require_exports=True) as (
        source_run,
        source,
        page,
        _,
    ):
        if (source_run.layout.session_id, source_run.layout.run_id) == (
            recipient_run.layout.session_id,
            recipient_run.layout.run_id,
        ):
            raise ValueError(
                "Use export_selection in the source run. A handoff export requires a separate recipient run."
            )
        files = read_selection_export(source_run, source["selection_ref"])
        counts = page["counts"]
    return _publish_handoff_export(recipient_run, source, counts, files)


def _publish_handoff_export(recipient_run, source, counts, files):
    # Cross-run references are recorded as evidence inside the receipt. The ledger's
    # artifact parent links can then stay entirely within the authorized recipient run.
    with (
        S3.scoped_session_prefix(f"sessions/{recipient_run.layout.session_id}"),
        S3.secure_local_reads(),
    ):
        _load_bound_run(recipient_run)
    store = ExplorerStore(recipient_run)
    provenance = _publish(store, "explorer_handoff_provenance", {"source": source})
    csv_ref = store.put(
        "explorer_assay_export", files["csv"], mime_type="text/csv", parents=(provenance,)
    )
    sdf_ref = store.put(
        "explorer_structure_export",
        files["sdf"],
        mime_type="chemical/x-mdl-sdfile",
        parents=(provenance,),
    )
    manifest = {
        "session_id": recipient_run.layout.session_id,
        "run_id": recipient_run.layout.run_id,
        "source": source,
        "membership_sha256": source["membership_sha256"],
        "provenance_ref": provenance,
        "counts": counts,
        "csv_ref": csv_ref,
        "sdf_ref": sdf_ref,
        "output_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in files.items()},
    }
    manifest_ref = _publish(
        store, "explorer_handoff_export", manifest, provenance, csv_ref, sdf_ref
    )
    return {**manifest, "manifest_ref": manifest_ref}
