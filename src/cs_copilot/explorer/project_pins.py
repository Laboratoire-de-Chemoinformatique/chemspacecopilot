"""Explicit bookmarks for an OS user's local, durable Explorer selections."""

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

_SOURCE_LOCK = threading.RLock()


def add_project_commands(actions, scope_options):
    project = actions.add_parser("project", help="Manage your private project selection pins.")
    operations = project.add_subparsers(dest="pin_action", required=True)
    for action, help_text in (
        ("pin", "Bookmark an existing local selection."),
        ("list", "List the active pins in one project."),
        ("resolve", "Verify a pin and reopen its saved selection."),
        ("unpin", "Remove the project's bookmark."),
    ):
        op = operations.add_parser(action, help=help_text)
        op.add_argument("--project", required=True, help="Exact project name (case-sensitive).")
        if action != "list":
            op.add_argument("name", help="Exact name of the pin.")
        if action == "pin":
            op.add_argument("--selection", required=True, help="Saved selection artifact URI.")
            scope_options(op)
        elif action == "resolve":
            op.add_argument("--cursor", type=int, default=0)
            op.add_argument("--limit", type=int, default=100)
        elif action == "unpin":
            op.add_argument("--if-revision", type=int, help="Remove only this version of the pin.")


def _location():
    if os.name == "nt":
        # A SID survives renaming an account, and distinguishes identically named
        # domain and local accounts. whoami is shipped with Windows.
        command = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "whoami.exe")
        try:
            identity = subprocess.check_output([str(command), "/user", "/fo", "csv", "/nh"])
        except subprocess.SubprocessError as exc:
            raise RuntimeError("Could not determine the signed-in Windows user's SID") from exc
        match = re.search(rb'"(S-1-[0-9-]+)"\s*$', identity, flags=re.IGNORECASE)
        if not match:
            raise RuntimeError("Could not determine the signed-in Windows user's SID")
        owner = "sid:" + match.group(1).decode("ascii").upper()
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    else:
        owner = f"uid:{os.geteuid()}"
        default = (
            Path.home() / "Library/Application Support"
            if sys.platform == "darwin"
            else Path.home() / ".local/state"
        )
        base = Path(os.getenv("XDG_STATE_HOME") or default).expanduser()
    if not base.is_absolute():
        raise ValueError("The local user state directory must be absolute")
    return owner, base.resolve() / "chemspace-copilot-project-pins"


def _label(value, field):
    if (
        not isinstance(value, str)
        or not (0 < len(value) <= 128)
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError(
            f"{field} must contain 1–128 printable characters without outer whitespace"
        )
    return value


def _private(info, *, directory):
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not kind(info.st_mode)
        or (not directory and info.st_nlink != 1)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Private pin storage must use an ordinary directory and file")
    if os.name != "nt" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise PermissionError(
            "Private pin storage must be owned by you, with directory mode 0700 and file mode 0600"
        )


def _check_state_parent(directory, *, storage="private project pin storage", guidance=""):
    # SQLite opens its database and sidecar files by name. An untrusted account
    # must not be able to replace an ancestor between the metadata check and
    # that open. A sticky system directory (such as /tmp) protects owned entries.
    if os.name != "nt":
        for path in directory.resolve().parents:
            info = path.stat()
            writable = info.st_mode & 0o022
            if info.st_uid not in {0, os.geteuid()} or (
                writable and not info.st_mode & stat.S_ISVTX
            ):
                raise PermissionError(
                    f"{path} is an untrusted parent directory for {storage}. {guidance}".rstrip()
                )


class _PinLedger:
    """An append-only SQLite ledger. Short transactions serialize concurrent local clients."""

    def __init__(self):
        self.owner, self.directory = _location()

    @contextmanager
    def transaction(self, *, create=False):
        path = self.directory / "pins.sqlite3"
        if not create and not os.path.lexists(self.directory):
            yield None
            return
        if create:
            self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        _private(self.directory.lstat(), directory=True)
        _check_state_parent(self.directory)
        if not create and not os.path.lexists(path):
            yield None
            return
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | (os.O_CREAT if create else 0)
        if path.is_symlink():
            raise ValueError("Private pin storage cannot use a symbolic link")
        fd = os.open(path, flags, 0o600)
        try:
            _private(os.fstat(fd), directory=False)
        finally:
            os.close(fd)
        try:
            db = sqlite3.connect(path, timeout=15, isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN IMMEDIATE")
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    db.execute(
                        "CREATE TABLE events (revision INTEGER PRIMARY KEY, owner TEXT NOT NULL, "
                        "project TEXT NOT NULL, name TEXT NOT NULL, target TEXT)"
                    )
                    db.execute("CREATE INDEX names ON events(owner, project, name, revision)")
                    db.execute("PRAGMA user_version = 1")
                elif version != 1:
                    raise ValueError(f"Unsupported project pin ledger version {version}")
                yield db
                db.commit()
            finally:
                db.close()
        except sqlite3.Error as exc:
            raise ValueError(f"Cannot read or update the local project pin ledger: {exc}") from exc

    def _active(self, db, project, name):
        if db is None:
            return None
        row = db.execute(
            "SELECT revision, target FROM events WHERE owner=? AND project=? AND name=? "
            "ORDER BY revision DESC LIMIT 1",
            (self.owner, project, name),
        ).fetchone()
        if row is not None and row["target"] is not None:
            return dict(
                owner=self.owner,
                project=project,
                name=name,
                revision=row["revision"],
                **json.loads(row["target"]),
            )
        return None

    def get(self, project, name):
        with self.transaction() as db:
            pin = self._active(db, project, name)
        if pin is None:
            raise ValueError(f"No active pin {name!r} in project {project!r}")
        return pin

    def list(self, project):
        with self.transaction() as db:
            names = (
                []
                if db is None
                else db.execute(
                    "SELECT name FROM events WHERE owner=? AND project=? GROUP BY name ORDER BY name",
                    (self.owner, project),
                )
            )
            pins = [pin for row in names if (pin := self._active(db, project, row["name"]))]
        return {"owner": self.owner, "project": project, "pins": pins}

    def put(self, project, name, target):
        with self.transaction(create=True) as db:
            prior = self._active(db, project, name)
            if prior is not None:
                if all(prior[key] == value for key, value in target.items()):
                    return prior
                raise ValueError(
                    f"Pin {name!r} already names another selection in {project!r}; unpin its current revision first"
                )
            rev = db.execute(
                "INSERT INTO events(owner, project, name, target) VALUES(?,?,?,?)",
                (self.owner, project, name, json.dumps(target)),
            ).lastrowid
            return dict(owner=self.owner, project=project, name=name, revision=rev, **target)

    def remove(self, project, name, expected):
        with self.transaction() as db:
            active = self._active(db, project, name)
            if active is None:
                raise ValueError(f"No active pin {name!r} in project {project!r}")
            if expected is not None and expected != active["revision"]:
                raise ValueError(f"Pin revision changed (current revision {active['revision']})")
            rev = db.execute(
                "INSERT INTO events(owner, project, name) VALUES(?,?,?)",
                (self.owner, project, name),
            ).lastrowid
        return {
            "owner": self.owner,
            "project": project,
            "name": name,
            "removed_revision": active["revision"],
            "revision": rev,
        }


def _verify_selection_graph(run, roots, *, verified=()):
    """Walk each registered parent once, reusing byte checks made during this read."""
    from cs_copilot.workflows.working_set import artifact_id_for_ref

    pending, visited = list(roots), set()
    while pending:
        ref = pending.pop()
        if ref in visited:
            continue
        visited.add(ref)
        artifact_id = artifact_id_for_ref(ref, run.layout.run_id)
        record = (
            run.run.artifacts[artifact_id] if ref in verified else run.verify_artifact(artifact_id)
        )
        pending.extend(record.provenance.get("parents", ()))


def _selection_target(run, selection, sha256, membership_sha256):
    return {
        "session_id": run.layout.session_id,
        "run_id": run.layout.run_id,
        "selection_ref": selection,
        "selection_sha256": sha256,
        "membership_sha256": membership_sha256,
    }


def verified_selection(run, selection, *, cursor=0, limit=1):
    """Verify the immutable selection and its registered source graph before returning a page."""
    from cs_copilot.explorer.artifacts import ExplorerStore
    from cs_copilot.explorer.service import get_selection

    store = ExplorerStore(run)
    info = store.describe(selection)
    if info["kind"] != "explorer_selection":
        raise ValueError("Expected a saved Explorer selection")
    _verify_selection_graph(run, [selection])
    opened = get_selection(run, selection, cursor=cursor, limit=limit)
    target = _selection_target(run, selection, info["sha256"], opened["membership_sha256"])
    return target, opened


def _open_target(workspace, session, run_id, selection, *, cursor=0, limit=1):
    from cs_copilot.explorer.cli import _workspace_scope

    if not workspace.is_absolute() or workspace.anchor.startswith(("//", "\\\\")):
        raise ValueError("A project pin requires an absolute local workspace path")
    with _SOURCE_LOCK, _workspace_scope(workspace, local=True):
        from cs_copilot.storage import S3
        from cs_copilot.workflows import RunContext

        with S3.scoped_session_prefix(f"sessions/{session}"):
            run = RunContext.load(run_id, session_id=session)
            if run.layout.session_id != session or run.layout.run_id != run_id:
                raise ValueError("Pin source run or session differs from its stored identity")
            target, opened = verified_selection(run, selection, cursor=cursor, limit=limit)
            return {"workspace": str(workspace), **target}, opened


def execute_project(args, workspace=None):
    from cs_copilot.explorer.cli import _run_from_refs
    from cs_copilot.storage import validate_identifier

    ledger = _PinLedger()
    project = _label(args.project, "project")
    action = args.pin_action
    if action != "pin" and any(
        hasattr(args, field) for field in ("workspace", "run_id", "session_id")
    ):
        raise ValueError(f"Project {action} uses the workspace, run and session stored on the pin")
    if action == "list":
        return ledger.list(project)
    name = _label(args.name, "pin name")
    if action == "pin":
        session = validate_identifier(
            getattr(args, "session_id", None) or os.getenv("SESSION_ID") or "explorer",
            field="session_id",
        )
        target, _ = _open_target(workspace, session, _run_from_refs(args), args.selection)
        return ledger.put(project, name, target)
    if action == "unpin":
        return ledger.remove(project, name, args.if_revision)
    pin = ledger.get(project, name)
    target, opened = _open_target(
        Path(pin["workspace"]),
        pin["session_id"],
        pin["run_id"],
        pin["selection_ref"],
        cursor=args.cursor,
        limit=args.limit,
    )
    if any(pin[k] != v for k, v in target.items()):
        raise ValueError("Pinned selection no longer matches its verified identity or digest")
    if ledger.get(project, name)["revision"] != pin["revision"]:
        raise ValueError("Pin changed while resolving; retry to read its current revision")
    return {**pin, "selection": opened}
