"""Publish an owner's completed-selection continuation in its original local session."""

import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

from cs_copilot.storage import S3, is_s3_enabled, validate_identifier
from cs_copilot.storage.client import _open_existing_directory_tree
from cs_copilot.workflows import RunContext

from .continuation import import_continuation, read_completed_selection
from .project_pins import _check_state_parent


@contextmanager
def _lock_directory(directory):
    # A directory lock has no stale lockfile to clean up after process termination.
    fd = _open_existing_directory_tree(directory)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _publish_child(root, workflows, session, child_id, constraints):
    """Expose the run only after its immutable first event binds the exact source."""
    with _lock_directory(workflows):
        child = workflows / child_id
        if os.path.lexists(child):
            return
        with tempfile.TemporaryDirectory(prefix=".continue-", dir=workflows) as staging:
            # The storage prefix ends in the real session ID, so the run-created
            # event and its snapshots have their final identities before publication.
            staged_prefix = Path(staging).relative_to(root) / session
            with S3.scoped_session_prefix(staged_prefix.as_posix()):
                RunContext.create(
                    "mcp-session", session_id=session, run_id=child_id, constraints=constraints
                )
            staged_child = root / staged_prefix / "workflows" / child_id
            staged_child.rename(child)


def continue_selection(root, source_id, session, selection_ref, child_id):
    """Create or retry an explicitly named child without granting access to the source."""
    if is_s3_enabled():
        raise ValueError("Owner continuation requires local storage (USE_S3=false)")
    if ".." in root.parts or root.anchor.startswith(("//", "\\\\")):
        raise ValueError("Use an absolute local workspace without parent traversal")
    child_id = validate_identifier(child_id, field="child_run_id")
    if child_id == source_id:
        raise ValueError("Choose a --child-run-id different from the completed source run")
    workflows = root / "sessions" / session / "workflows"
    os.close(_open_existing_directory_tree(workflows / source_id))
    owner = root.stat()
    if owner.st_uid != os.geteuid() or owner.st_mode & 0o022:
        raise PermissionError(
            "The continuation workspace must be owned by you and writable only by you"
        )
    _check_state_parent(workflows / source_id / "events", storage="owner continuation")
    with S3.secure_local_reads():
        parent = RunContext.load(source_id, session_id=session)
        prepared = read_completed_selection(parent, selection_ref)
    constraints = {"explorer_continuation": prepared.source}
    _publish_child(root, workflows, session, child_id, constraints)
    target = workflows / child_id
    _check_state_parent(target / "events", storage="owner continuation")
    with _lock_directory(target):
        with S3.secure_local_reads():
            child = RunContext.load(child_id, session_id=session)
        if child.run.workflow_slug != "mcp-session" or child.run.constraints != constraints:
            raise ValueError(
                "This child run ID already belongs to different work; choose a fresh --child-run-id"
            )
        # Imported children update these two replaceable workflow snapshots.
        # An ordinary file with another link may also be part of the completed parent.
        for path in (target / "manifest.json", target / "artifacts" / "index.json"):
            if path.parent != target and os.path.lexists(path.parent):
                os.close(_open_existing_directory_tree(path.parent))
            if os.path.lexists(path):
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Child workflow snapshots must be ordinary, unlinked files")
        return import_continuation(child, prepared)
