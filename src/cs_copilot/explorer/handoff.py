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
from cs_copilot.workflows import RunContext

from .artifacts import ExplorerStore
from .project_pins import _check_state_parent, _private, verified_selection
from .service import _publish, _with_page_depictions, read_selection_export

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


@contextmanager
def _verified_handoff(handoff_ref, *, cursor, limit, require_exports=False):
    """Read the exact bound source under its context-local, read-only storage session."""
    if not isinstance(handoff_ref, str) or not handoff_ref.startswith(_PREFIX):
        raise ValueError("Expected a local selection handoff URI")
    token = handoff_ref[len(_PREFIX) :]
    if not _TOKEN.fullmatch(token):
        raise ValueError("Invalid selection handoff URI")
    root = _workspace()
    with _database(root, create=False) as db:
        row = db.execute(
            "SELECT target, nonce FROM selections_v1 WHERE token=?", (token,)
        ).fetchone()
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
    if require_exports and not include_exports:
        raise PermissionError(
            "This handoff is read-only. Ask the source client to share the selection with include_exports=true."
        )
    session = validate_identifier(target["session_id"], field="session_id")
    run_id = validate_identifier(target["run_id"], field="run_id")
    with S3.scoped_session_prefix(f"sessions/{session}"), S3.secure_local_reads():
        # scoped_session_prefix already matches the source: load does not touch the fallback.
        run = RunContext.load(run_id, session_id=session)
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


def export_handoff(recipient_run: RunContext, handoff_ref: str) -> dict:
    """Publish only granted selection files and a local provenance record in the recipient run."""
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
