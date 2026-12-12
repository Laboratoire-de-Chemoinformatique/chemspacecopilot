"""Content-addressed Explorer artifacts in an explicitly chosen workflow run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from cs_copilot.execution.tracing import current_tool_span_id
from cs_copilot.storage import S3, is_s3_enabled, open_local_run_artifact, validate_identifier
from cs_copilot.workflows import (
    ArtifactIntegrityError,
    ArtifactRecord,
    RunContext,
    WorkflowRuntimeError,
)
from cs_copilot.workflows.runtime import _is_pending_tool_span, _require_mutable_run


@dataclass(frozen=True)
class _Registration:
    tool_name: str
    task_id: str | None
    span_id: str


_REGISTRATION: ContextVar[_Registration | None] = ContextVar("explorer_registration", default=None)


def explorer_artifact_id(kind: str, mime_type: str, digest: str, parents: tuple[str, ...]) -> str:
    """Identify immutable Explorer bytes with their registered type and ordered parent links."""
    identity = json.dumps([1, kind, mime_type, digest, parents], separators=(",", ":"))
    return "explorer-" + hashlib.sha256(identity.encode()).hexdigest()


@contextmanager
def explorer_registration(
    *, tool_name: str, task_id: str | None, span_id: str | None
) -> Iterator[None]:
    """Bind the kernel's actual invocation for the ledger's producer and task checks."""
    if span_id != current_tool_span_id():
        raise ValueError("Explorer registration does not match the active execution span")
    registration = _Registration(tool_name, task_id, span_id) if span_id else None
    token = _REGISTRATION.set(registration)
    try:
        yield
    finally:
        _REGISTRATION.reset(token)


class ExplorerStore:
    """Use an already authorized RunContext as the complete scope for reads and writes."""

    def __init__(self, run: RunContext):
        self.run = run
        self._prefix = f"sessions/{run.layout.session_id}"
        self._uri_prefix = f"cscopilot://runs/{run.layout.run_id}/artifacts/"

    @staticmethod
    def require_producer(tool_name: str) -> None:
        """Require the current tool's active registration before publishing restricted artifacts."""
        active = _REGISTRATION.get()
        if (
            active is None
            or active.tool_name != tool_name
            or active.span_id != current_tool_span_id()
        ):
            raise ValueError(f"Publication requires an active {tool_name} registration")

    def _artifact_id(self, ref: str) -> str:
        if not isinstance(ref, str) or not ref.startswith(self._uri_prefix):
            raise ValueError("Expected a canonical artifact reference in the current run")
        identifier = ref[len(self._uri_prefix) :]
        if validate_identifier(identifier, field="artifact_id") != identifier:
            raise ValueError("Expected a canonical artifact identifier")
        return identifier

    def _read_verified(self, relative_path: str, sha256: str, size: int) -> bytes:
        # Verify the bytes returned by this very read, including after a concurrent reopen.
        try:
            if is_s3_enabled():
                handle = S3.open(self.run.layout.artifact_rel_path(relative_path), "rb")
            else:
                handle = open_local_run_artifact(self.run.layout, relative_path)
            with handle:
                data = handle.read(size + 1)
        except FileNotFoundError as exc:
            raise ArtifactIntegrityError(f"Artifact {relative_path!r} is missing") from exc
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise ArtifactIntegrityError(f"Artifact {relative_path!r} failed checksum verification")
        return data

    def put(self, kind: str, data: bytes, *, mime_type: str, parents: tuple[str, ...] = ()) -> str:
        """Publish immutable bytes and ordered parent references. Retries return the same URI."""
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("An artifact kind is required")
        if not isinstance(mime_type, str) or not mime_type.strip():
            raise ValueError("An artifact MIME type is required")
        if not isinstance(data, bytes):
            raise TypeError("Artifact data must be bytes")
        digest = hashlib.sha256(data).hexdigest()
        parents = tuple(parents)
        artifact_id = explorer_artifact_id(kind, mime_type, digest, parents)
        relative = f"explorer/objects/{artifact_id}"
        ref = self._uri_prefix + artifact_id
        parent_refs = list(parents)
        provenance = {"schema_version": 1, "parents": parent_refs}
        registration = _REGISTRATION.get()

        with S3.scoped_session_prefix(self._prefix):
            run = self.run.refresh()
            if current_tool_span_id() is not None and (
                registration is None or registration.span_id != current_tool_span_id()
            ):
                raise ValueError(
                    "Explorer artifact registration requires its active execution span"
                )
            if registration:
                if not _is_pending_tool_span(
                    self.run.events, registration.span_id, authoritative_run=run
                ):
                    from cs_copilot.workflows.receipt_recovery import fence_superseded_span

                    fence_superseded_span(run, self.run.events, registration.span_id)
                    raise ValueError("Explorer execution span is no longer active in this run")
                provenance.update(registration="automatic", invocation_span_id=registration.span_id)
            for parent in parents:
                self.run.verify_artifact(self._artifact_id(parent))
            existing = run.artifacts.get(artifact_id)
            if existing is None:
                _require_mutable_run(run, operation="publish an Explorer artifact")
                try:
                    with S3.open_atomic(
                        self.run.layout.artifact_rel_path(relative), "xb"
                    ) as handle:
                        handle.write(data)
                except (FileExistsError, PermissionError) as exc:
                    if not isinstance(
                        exc, FileExistsError
                    ) and "destination already exists" not in str(exc):
                        raise
                    # Another writer, or a crash after byte publication but before registration.
                    self._read_verified(relative, digest, len(data))
                try:
                    existing = self.run.register_artifact(
                        relative,
                        artifact_type=kind,
                        mime_type=mime_type,
                        artifact_id=artifact_id,
                        producer_tool=registration.tool_name if registration else "explorer",
                        producer_task_id=registration.task_id if registration else None,
                        active_task_id=registration.task_id if registration else None,
                        provenance=provenance,
                    )
                except (ValueError, WorkflowRuntimeError):
                    # The event ledger arbitrates concurrent registrations across processes.
                    existing = self.run.refresh().artifacts.get(artifact_id)
                    if existing is None:
                        raise
            if (
                existing.relative_path != relative
                or existing.sha256 != digest
                or existing.size_bytes != len(data)
                or existing.artifact_type != kind
                or existing.mime_type != mime_type
                or existing.provenance.get("schema_version") != 1
                or existing.provenance.get("parents") != parent_refs
            ):
                raise ArtifactIntegrityError(f"Registered identity mismatch for {ref}")
            self.run.verify_artifact(artifact_id)
        return ref

    def _record(self, ref: str) -> ArtifactRecord:
        artifact_id = self._artifact_id(ref)
        return self.run.refresh().artifacts[artifact_id]

    def read(self, ref: str) -> bytes:
        """Read exactly the bytes named by a registered, scoped reference."""
        with S3.scoped_session_prefix(self._prefix):
            record = self._record(ref)
            return self._read_verified(record.relative_path, record.sha256, record.size_bytes)

    def describe(self, ref: str) -> dict:
        """Describe a registered artifact using the authoritative run ledger."""
        with S3.scoped_session_prefix(self._prefix):
            record = self._record(ref)
            return {
                "ref": ref,
                "kind": record.artifact_type,
                "mime_type": record.mime_type,
                "sha256": record.sha256,
                "size_bytes": record.size_bytes,
                "parents": list(record.provenance.get("parents", ())),
            }
