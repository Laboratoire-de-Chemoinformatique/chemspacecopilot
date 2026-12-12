#!/usr/bin/env python3
"""Fail when built release archives omit contracts or contain private state."""

from __future__ import annotations

import argparse
import re
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
CLIENT_SETUP_FILES = {
    ".agents/plugins/marketplace.json",
    ".claude-plugin/marketplace.json",
    "plugins/chemspace-copilot/.claude-plugin/plugin.json",
    "plugins/chemspace-copilot/.codex-plugin/plugin.json",
    "plugins/chemspace-copilot/.mcp.json",
    "plugins/chemspace-copilot/README.md",
    "plugins/chemspace-copilot/skills/chemspace-explorer/SKILL.md",
    "plugins/chemspace-copilot/skills/chemspace-orchestrate/SKILL.md",
    "plugins/chemspace-copilot/skills/chemspace-orchestrate/agents/openai.yaml",
}
STRONG_SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
)
FORBIDDEN_COMPONENTS = {
    ".cache",
    ".codex",
    ".git",
    ".pytest_cache",
    ".staging",
    ".vscode",
    "__pycache__",
    "artifacts",
    "events",
    "runs",
    "sessions",
}
FORBIDDEN_ROOTS = {".chainlit", "data", "dist", "notebooks", "site"}
FORBIDDEN_DATABASE_SUFFIXES = (
    ".db",
    ".db-journal",
    ".db-shm",
    ".db-wal",
    ".sqlite",
    ".sqlite-journal",
    ".sqlite-shm",
    ".sqlite-wal",
    ".sqlite3",
    ".sqlite3-journal",
    ".sqlite3-shm",
    ".sqlite3-wal",
)


@dataclass(frozen=True)
class ArchiveEntry:
    """One normalized regular file and its archived bytes."""

    path: str
    content: bytes


def _project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


def _one_archive(dist_dir: Path, pattern: str) -> Path:
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one archive matching {pattern!r} in {dist_dir}, "
            f"found {[path.name for path in matches]}"
        )
    return matches[0]


def _safe_path(raw_path: str, *, strip_root: bool) -> str:
    candidate = PurePosixPath(raw_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RuntimeError(f"archive contains an unsafe path: {raw_path!r}")
    parts = candidate.parts[1:] if strip_root else candidate.parts
    if not parts:
        raise RuntimeError(f"archive contains an empty member path: {raw_path!r}")
    return PurePosixPath(*parts).as_posix()


def _zip_entries(path: Path) -> tuple[ArchiveEntry, ...]:
    with zipfile.ZipFile(path) as archive:
        return tuple(
            ArchiveEntry(
                _safe_path(info.filename, strip_root=False),
                archive.read(info),
            )
            for info in archive.infolist()
            if not info.is_dir()
        )


def _tar_entries(path: Path) -> tuple[ArchiveEntry, ...]:
    with tarfile.open(path, "r:gz") as archive:
        members = tuple(archive.getmembers())
        roots = {PurePosixPath(member.name).parts[0] for member in members if member.name}
        if len(roots) != 1:
            raise RuntimeError(f"sdist must have one archive root, found {sorted(roots)}")
        linked = [member.name for member in members if member.issym() or member.islnk()]
        if linked:
            raise RuntimeError(f"sdist contains symbolic or hard links: {linked}")
        entries = []
        for member in members:
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            if handle is None:
                raise RuntimeError(f"could not read sdist member {member.name!r}")
            entries.append(
                ArchiveEntry(
                    _safe_path(member.name, strip_root=True),
                    handle.read(),
                )
            )
        return tuple(entries)


def _forbidden_reason(path: str) -> str | None:
    parts = PurePosixPath(path).parts
    lowered = tuple(part.lower() for part in parts)
    name = lowered[-1]
    if lowered[0] in FORBIDDEN_ROOTS:
        return f"forbidden release root {parts[0]!r}"
    if any(part in FORBIDDEN_COMPONENTS for part in lowered):
        return "private/cache/runtime path component"
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return "environment-secret filename"
    if name.endswith(FORBIDDEN_DATABASE_SUFFIXES):
        return "database or database-sidecar filename"
    if name.endswith((".key", ".pem")):
        return "private-key filename"
    if name.endswith(".json") and ("credentials" in name or "client-secret" in name):
        return "credential filename"
    return None


def _validate_entries(
    entries: Iterable[ArchiveEntry],
    *,
    archive_name: str,
    required: set[str],
) -> set[str]:
    selected = tuple(entries)
    paths = {entry.path for entry in selected}
    if len(paths) != len(selected):
        raise RuntimeError(f"{archive_name} contains duplicate normalized paths")
    missing = sorted(required - paths)
    if missing:
        raise RuntimeError(f"{archive_name} is missing required files: {missing}")
    forbidden = {
        entry.path: reason
        for entry in selected
        if (reason := _forbidden_reason(entry.path)) is not None
    }
    if forbidden:
        raise RuntimeError(f"{archive_name} contains forbidden files: {forbidden}")
    secret_hits = []
    for entry in selected:
        if any(pattern.search(entry.content) for pattern in STRONG_SECRET_PATTERNS):
            secret_hits.append(entry.path)
    if secret_hits:
        raise RuntimeError(
            f"{archive_name} contains strong secret signatures: {sorted(secret_hits)}"
        )
    return paths


def _check_client_templates(archive_name: str, archived: dict[str, bytes]) -> None:
    source = {path: (ROOT / path).read_bytes() for path in CLIENT_SETUP_FILES}
    different = sorted(
        path for path in source.keys() | archived.keys() if source.get(path) != archived.get(path)
    )
    if different:
        raise RuntimeError(
            f"{archive_name} differs from the public client setup templates: {different}"
        )


def audit_standalone(dist_dir: Path) -> None:
    """Verify the CPU runtime files and client templates in both standalone archives."""
    version = _project_version()
    wheel = _one_archive(dist_dir, f"cs_copilot_explorer-{version}-*.whl")
    sdist = _one_archive(dist_dir, f"cs_copilot_explorer-{version}.tar.gz")
    runtime = "chemspace_explorer/_runtime/"
    required = {
        "chemspace_explorer/__init__.py",
        runtime + "launch.py",
        runtime + "cs_copilot/explorer/service.py",
        runtime + "cs_copilot/explorer/comparison.py",
        runtime + "cs_copilot/explorer/figure.py",
        runtime + "cs_copilot/explorer/depiction.py",
        runtime + "cs_copilot/explorer/structure_downloads.py",
        runtime + "cs_copilot/explorer/structure_report.py",
        runtime + "cs_copilot/mcp/explorer_app.html",
        runtime + "cs_copilot/mcp/discovery.py",
        runtime + "cs_copilot/mcp/auth.py",
    }
    for archive, entries, prefix in (
        (wheel, _zip_entries(wheel), ""),
        (sdist, _tar_entries(sdist), "src/"),
    ):
        _validate_entries(
            entries, archive_name=archive.name, required={prefix + path for path in required}
        )
        template_prefix = prefix + runtime + "client-setup/"
        _check_client_templates(
            archive.name,
            {
                entry.path.removeprefix(template_prefix): entry.content
                for entry in entries
                if entry.path.startswith(template_prefix)
            },
        )
        print(f"Standalone release archive audit passed: {archive.name} ({len(entries)} files)")


def audit(dist_dir: Path) -> None:
    """Audit the one wheel and sdist for the current project version."""

    version = _project_version()
    wheel = _one_archive(dist_dir, f"*-{version}-*.whl")
    sdist = _one_archive(dist_dir, f"*-{version}.tar.gz")
    explorer_files = {
        f"cs_copilot/examples/explorer_v1/{name}"
        for name in (
            "registry.csv",
            "assays.csv",
            "structures.sdf",
            "projection.json",
            "NOTICE.txt",
            "README.md",
        )
    }
    explorer_files.update(
        {
            "cs_copilot/client_setup.py",
            "cs_copilot/explorer/viewer.py",
            "cs_copilot/explorer/depiction.py",
            "cs_copilot/explorer/structure_downloads.py",
            "cs_copilot/explorer/structure_report.py",
            "cs_copilot/explorer/comparison.py",
            "cs_copilot/mcp/explorer_app.html",
            "cs_copilot/mcp/discovery.py",
            "cs_copilot/mcp/auth.py",
            "cs_copilot/mcp/facades/explorer.py",
        }
    )
    wheel_entries = _zip_entries(wheel)
    sdist_entries = _tar_entries(sdist)
    shared_prefix = f"cs_copilot-{version}.data/data/share/chemspace-copilot/client-setup/"
    wheel_paths = _validate_entries(
        wheel_entries,
        archive_name=wheel.name,
        required={
            *explorer_files,
            *(shared_prefix + path for path in CLIENT_SETUP_FILES),
            "cs_copilot/skills/catalog/chembl-to-gtm-report/SKILL.md",
            "cs_copilot/workflows/catalog/chembl-to-gtm-report/WORKFLOW.md",
        },
    )
    sdist_paths = _validate_entries(
        sdist_entries,
        archive_name=sdist.name,
        required={
            *(f"src/{path}" for path in explorer_files),
            *CLIENT_SETUP_FILES,
            ".env.example",
            "examples/agno/explorer.py",
            "examples/lab-import/registry.csv",
            "examples/lab-import/assays.csv",
            "examples/lab-import/columns.json",
            "examples/medchaimist/README.md",
            "examples/medchaimist/selection.py",
            "packaging/explorer/pyproject.toml",
            "packaging/explorer/hatch_build.py",
            "packaging/explorer/src/chemspace_explorer/__init__.py",
            "Dockerfile",
            "Dockerfile.minio",
            "docker-compose.yml",
            "docker-compose.cpu.yml",
            "docker-compose.gpu.yml",
            "scripts/audit_release_artifacts.py",
        },
    )
    _check_client_templates(
        wheel.name,
        {
            entry.path.removeprefix(shared_prefix): entry.content
            for entry in wheel_entries
            if entry.path.startswith(shared_prefix)
        },
    )
    _check_client_templates(
        sdist.name,
        {entry.path: entry.content for entry in sdist_entries if entry.path in CLIENT_SETUP_FILES},
    )

    leaked_delivery_files = sorted(
        path for path in wheel_paths if path.startswith((".agents/", ".claude-plugin/", "plugins/"))
    )
    if leaked_delivery_files:
        raise RuntimeError(
            "wheel contains plugin delivery files outside its data directory: "
            f"{leaked_delivery_files}"
        )
    print(
        f"Release archive audit passed: {wheel.name} ({len(wheel_paths)} files), "
        f"{sdist.name} ({len(sdist_paths)} files)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", action="store_true", help="Audit the CPU Explorer package.")
    parser.add_argument(
        "dist_dir",
        nargs="?",
        type=Path,
        default=ROOT / "dist",
        help="Directory containing exactly one current-version wheel and sdist.",
    )
    args = parser.parse_args()
    if args.standalone:
        audit_standalone(args.dist_dir.resolve())
    else:
        audit(args.dist_dir.resolve())


if __name__ == "__main__":
    main()
