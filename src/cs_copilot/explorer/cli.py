"""Command-line client for durable Explorer runs and verified artifact downloads."""

import argparse
import os
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit


def _scope_options(parser):
    parser.add_argument(
        "--workspace", type=Path, default=argparse.SUPPRESS, help="Workspace directory."
    )
    parser.add_argument(
        "--session-id",
        default=argparse.SUPPRESS,
        help="Owning session (default: SESSION_ID or explorer).",
    )
    parser.add_argument(
        "--run-id",
        default=argparse.SUPPRESS,
        help="Resume an existing run. Usually inferred from the artifact reference.",
    )


def add_commands(commands):
    explorer = commands.add_parser(
        "explorer", help="Import, map, select and export original registry records."
    )
    _scope_options(explorer)
    actions = explorer.add_subparsers(dest="action", required=True)
    import_cmd = actions.add_parser(
        "import", help="Import registry and assay CSVs, or the bundled example."
    )
    source = import_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--registry", type=Path, help="Original registry CSV.")
    source.add_argument(
        "--reference", action="store_true", help="Use the bundled Explorer reference dataset."
    )
    import_cmd.add_argument("--assays", type=Path, help="Original assay observations CSV.")
    import_cmd.add_argument(
        "--sdf",
        type=Path,
        help="Optional original structures with compound_id and batch_id properties.",
    )
    mapper = actions.add_parser("map", help="Open a map for a registered dataset.")
    mapper.add_argument("--dataset", required=True, help="Dataset artifact reference.")
    mapper.add_argument(
        "--figure", type=Path, help="Also save the verified PNG figure to a new file."
    )
    inspector = actions.add_parser("inspect", help="Inspect a map or a subset of it.")
    saver = actions.add_parser("save", help="Save a selection on a map.")
    for command in (inspector, saver):
        command.add_argument("--map", required=True, help="Map artifact reference.")
        selector = command.add_mutually_exclusive_group()
        selector.add_argument(
            "--node", dest="nodes", action="append", help="Node to include. Repeatable."
        )
        selector.add_argument(
            "--compound",
            dest="compounds",
            action="append",
            help="Compound ID to include. Repeatable.",
        )
    getter = actions.add_parser("get", help="Read a saved selection.")
    getter.add_argument("--selection", required=True)
    for command in (inspector, getter):
        command.add_argument("--cursor", type=int, default=0)
        command.add_argument("--limit", type=int, default=100)
    compare = actions.add_parser("compare", help="Compare two selections on the same map.")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    exporter = actions.add_parser(
        "export", help="Export a selection's structures and observations."
    )
    exporter.add_argument("--selection", required=True)
    exporter.add_argument(
        "--output-dir",
        type=Path,
        help="Also write the verified manifest, SDF and CSV to this directory.",
    )
    for command in (import_cmd, mapper, inspector, saver, getter, compare, exporter):
        _scope_options(command)

    doctor = commands.add_parser(
        "doctor", help="Check the local Explorer installation and workspace."
    )
    doctor.add_argument("--workspace", type=Path)
    doctor.add_argument("--profile", choices=["explorer"], default="explorer")


@contextmanager
def _workspace_scope(path: Path):
    previous = os.environ.get("CHEMSPACE_WORKSPACE")
    os.environ["CHEMSPACE_WORKSPACE"] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CHEMSPACE_WORKSPACE", None)
        else:
            os.environ["CHEMSPACE_WORKSPACE"] = previous


def _run_from_refs(args):
    from cs_copilot.storage import validate_identifier

    identifiers = set()
    for name in ("map", "dataset", "selection", "left", "right"):
        ref = getattr(args, name, None)
        if ref is None:
            continue
        uri = urlsplit(ref)
        parts = uri.path.split("/")
        if (
            uri.scheme != "cscopilot"
            or uri.netloc != "runs"
            or uri.query
            or uri.fragment
            or len(parts) != 4
            or parts[2] != "artifacts"
        ):
            raise ValueError(
                f"Expected a cscopilot://runs/<run>/artifacts/<id> reference for --{name}"
            )
        validate_identifier(parts[3], field="artifact_id")
        identifiers.add(validate_identifier(parts[1], field="run_id"))
    if run_id := getattr(args, "run_id", None):
        identifiers.add(validate_identifier(run_id, field="run_id"))
    if len(identifiers) > 1:
        raise ValueError("All artifact references and --run-id must refer to the same run")
    return next(iter(identifiers), None)


def _inputs(args):
    if args.reference:
        if args.assays or args.sdf:
            raise ValueError("--reference supplies the registry, assays and SDF together")
        directory = files("cs_copilot.examples").joinpath("explorer_v1")
        return tuple(
            directory.joinpath(name).read_bytes()
            for name in ("registry.csv", "assays.csv", "structures.sdf")
        )
    if not args.assays:
        raise ValueError("--assays is required with --registry")
    return (
        args.registry.read_bytes(),
        args.assays.read_bytes(),
        args.sdf.read_bytes() if args.sdf else None,
    )


def _download(run, result, output_dir: Path, names: dict[str, str]) -> dict:
    from cs_copilot.explorer.artifacts import ExplorerStore

    store = ExplorerStore(run)
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
        linked = []
        for key, name in names.items():
            Path(temp_dir, name).write_bytes(store.read(result[key]))
        try:
            for name in names.values():
                source, dest = Path(temp_dir, name), output_dir / name
                # Hard-linking a complete file in the same filesystem atomically refuses collisions.
                os.link(source, dest)
                linked.append((source, dest))
        except OSError:
            for source, dest in linked:
                if dest.exists() and dest.samefile(source):
                    dest.unlink()
            raise
    return {key: str(output_dir / name) for key, name in names.items()}


def _doctor(root: Path) -> dict:
    from cs_copilot.storage import get_s3_config

    backend = get_s3_config().storage_backend()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=root):
        pass
    rdkit_installed = find_spec("rdkit") is not None
    mcp_installed = find_spec("mcp") is not None
    matplotlib_installed = find_spec("matplotlib") is not None
    fixes = []
    if not rdkit_installed or not matplotlib_installed:
        fixes.append("Install the Explorer runtime dependencies for chemistry and map rendering.")
    if not mcp_installed:
        fixes.append("Install the MCP extra to connect an external client.")
    return {
        "version": version("cs-copilot"),
        "executable": sys.executable,
        "workspace": str(root),
        "storage_backend": backend,
        "workspace_writable": True,
        "rdkit_installed": rdkit_installed,
        "matplotlib_installed": matplotlib_installed,
        "mcp_installed": mcp_installed,
        "fixes": fixes,
    }


def execute(args) -> dict:
    """Resolve CLI state for this invocation and delegate to the shared Explorer service."""
    configured = getattr(args, "workspace", None)
    if configured is None:
        configured = Path(
            os.getenv("CHEMSPACE_WORKSPACE") or "~/.local/share/chemspace-copilot"
        ).expanduser()
        if not configured.is_absolute():
            raise ValueError("CHEMSPACE_WORKSPACE must be an absolute data directory")
    root = configured.expanduser().resolve()
    with _workspace_scope(root):
        if args.command == "doctor":
            return _doctor(root)

        from cs_copilot.explorer import service
        from cs_copilot.storage import S3, validate_identifier
        from cs_copilot.workflows import RunContext

        session = validate_identifier(
            getattr(args, "session_id", None) or os.getenv("SESSION_ID") or "explorer",
            field="session_id",
        )
        run_id = _run_from_refs(args)
        inputs = _inputs(args) if args.action == "import" else None
        with S3.scoped_session_prefix(f"sessions/{session}"):
            run = (
                RunContext.load(run_id, session_id=session)
                if run_id
                else RunContext.create("mcp-session", session_id=session)
            )
            if args.action == "import":
                return service.import_dataset(run, *inputs)
            if args.action == "map":
                result = service.open_map(run, args.dataset)
                if args.figure:
                    figure = args.figure.expanduser()
                    result["downloaded"] = _download(
                        run, result, figure.parent, {"figure_ref": figure.name}
                    )
                return result
            if args.action == "inspect":
                return service.inspect_view(
                    run,
                    args.map,
                    nodes=args.nodes,
                    compounds=args.compounds,
                    cursor=args.cursor,
                    limit=args.limit,
                )
            if args.action == "save":
                return service.save_selection(
                    run, args.map, nodes=args.nodes, compounds=args.compounds
                )
            if args.action == "get":
                return service.get_selection(
                    run, args.selection, cursor=args.cursor, limit=args.limit
                )
            if args.action == "compare":
                return service.compare_selections(run, args.left, args.right)
            result = service.export_selection(run, args.selection)
            if args.output_dir:
                names = {
                    "manifest_ref": "manifest.json",
                    "sdf_ref": "structures.sdf",
                    "csv_ref": "observations.csv",
                }
                result["downloaded"] = _download(run, result, args.output_dir, names)
            return result
