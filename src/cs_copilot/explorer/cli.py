"""Command-line client for durable Explorer runs and verified artifact downloads."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from cs_copilot.examples.explorer import reference_inputs as _reference_inputs

from . import DEFAULT_LOCAL_WORKSPACE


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


class _Rectangle(argparse.Action):
    def __call__(self, parser, namespace, corners, option_string=None):
        if getattr(namespace, self.dest) is not None:
            raise argparse.ArgumentError(self, "supply one rectangle per selection")
        setattr(namespace, self.dest, corners)


def add_commands(commands):
    explorer = commands.add_parser(
        "explorer", help="Import, map, select and export original registry records."
    )
    _scope_options(explorer)
    actions = explorer.add_subparsers(dest="action", required=True)
    connection = actions.add_parser(
        "check-connection", help="Verify a remote Explorer's public OAuth discovery before sign-in."
    )
    connection.add_argument("--url", required=True, help="Public HTTPS MCP resource URL.")
    connection.add_argument("--issuer", required=True, help="Expected OAuth issuer URL.")
    connection.add_argument(
        "--scope", action="append", default=[], help="Check an expected scope. Repeatable."
    )
    from .project_pins import add_project_commands

    add_project_commands(actions, _scope_options)
    preview = actions.add_parser(
        "preview", help="Check source files and their mapping before creating a run."
    )
    import_cmd = actions.add_parser(
        "import", help="Import registry and assay CSVs, or the bundled example."
    )
    for action in (preview, import_cmd):
        source = action.add_mutually_exclusive_group(required=True)
        source.add_argument("--registry", type=Path, help="Original registry CSV.")
        source.add_argument(
            "--reference", action="store_true", help="Use the bundled Explorer reference dataset."
        )
        action.add_argument("--assays", type=Path, help="Original assay observations CSV.")
        action.add_argument(
            "--sdf",
            type=Path,
            help="Optional original structures with compound_id and batch_id properties.",
        )
        action.add_argument(
            "--column-mapping",
            type=Path,
            metavar="JSON_FILE",
            help="Map canonical registry or assay fields to exact source column names.",
        )
    import_cmd.add_argument(
        "--expected-preview-sha256",
        metavar="SHA256",
        help="Import only if the source files and mapping match this reviewed preview.",
    )
    mapper = actions.add_parser("map", help="Open a map for a registered dataset.")
    mapper.add_argument("--dataset", required=True, help="Dataset artifact reference.")
    mapper.add_argument(
        "--projection",
        dest="projection_ref",
        help="Verified native fitted GTM projection in the same run.",
    )
    mapper.add_argument(
        "--figure", type=Path, help="Also save the verified PNG figure to a new file."
    )
    inspector = actions.add_parser("inspect", help="Inspect a map or a subset of it.")
    saver = actions.add_parser("save", help="Save a selection on a map.")
    saver.add_argument("--name", help="Name the saved selection.")
    for command in (inspector, saver):
        command.add_argument("--map", required=True, help="Map artifact reference.")
        selector = command.add_mutually_exclusive_group()
        selector.add_argument(
            "--node", dest="nodes", action="append", help="Node to include. Repeatable."
        )
        selector.add_argument(
            "--region",
            nargs=2,
            metavar=("CORNER", "OPPOSITE"),
            action=_Rectangle,
            help="Include every node in the rectangle between two map node IDs, including both corners.",
        )
        selector.add_argument(
            "--compound",
            dest="compounds",
            action="append",
            help="Compound ID to include. Repeatable.",
        )
    continuation = actions.add_parser(
        "continue",
        help="Start a child run from a saved selection in your completed local source run.",
    )
    continuation.add_argument(
        "--selection", required=True, help="Canonical source selection artifact URI."
    )
    continuation.add_argument(
        "--child-run-id",
        required=True,
        help="Fresh child ID in the source session. Reuse this ID to retry.",
    )
    continuation.add_argument(
        "--workspace",
        type=Path,
        default=argparse.SUPPRESS,
        help="Owner's local workspace directory.",
    )
    continuation.add_argument(
        "--session-id", default=argparse.SUPPRESS, help="Required original session ID."
    )
    getter = actions.add_parser("get", help="Read a saved selection.")
    getter.add_argument("--selection", required=True)
    for command in (mapper, saver, getter):
        command.add_argument(
            "--html", type=Path, help="Save the interactive offline view as a new HTML file."
        )
    for command in (inspector, getter):
        command.add_argument("--cursor", type=int, default=0)
        command.add_argument("--limit", type=int, default=100)
        command.add_argument(
            "--structures-dir",
            type=Path,
            metavar="DIR",
            help="Save drawings for up to four structure records on this page, a JSON index and an offline HTML sheet.",
        )
    compare = actions.add_parser("compare", help="Compare two selections on the same map.")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument(
        "--figure",
        type=Path,
        help="Save a PNG comparison with a shared compound-count scale to a new file.",
    )
    exporter = actions.add_parser(
        "export", help="Export a selection's structures and observations."
    )
    exporter.add_argument("--selection", required=True)
    exporter.add_argument(
        "--output-dir",
        type=Path,
        help="Also write the verified manifest, SDF and CSV to this directory.",
    )
    download = actions.add_parser(
        "download", help="Save the files from an existing export manifest."
    )
    download.add_argument("--manifest", required=True, help="Export manifest in its owning run.")
    download.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for the three new files."
    )
    for command in (import_cmd, mapper, inspector, saver, getter, compare, exporter, download):
        _scope_options(command)

    doctor = commands.add_parser(
        "doctor", help="Check the local Explorer installation and workspace."
    )
    doctor.add_argument("--workspace", type=Path)
    doctor.add_argument("--profile", choices=["explorer"], default="explorer")


@contextmanager
def _workspace_scope(path: Path, *, local: bool = False):
    settings = {"CHEMSPACE_WORKSPACE": str(path)}
    if local:
        settings["USE_S3"] = "false"
    previous = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_from_refs(args):
    from cs_copilot.storage import validate_identifier

    identifiers = set()
    for name in ("map", "dataset", "projection_ref", "selection", "left", "right", "manifest"):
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
        return _reference_inputs()
    if not args.assays:
        raise ValueError("--assays is required with --registry")
    return (
        args.registry.read_bytes(),
        args.assays.read_bytes(),
        args.sdf.read_bytes() if args.sdf else None,
    )


def _column_mapping(path):
    if path is None:
        return None

    def unique_fields(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"Duplicate field {key!r} in --column-mapping")
            fields[key] = value
        return fields

    mapping = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    if not isinstance(mapping, dict):
        raise ValueError("--column-mapping must contain a JSON object")
    return mapping


def _artifact_files(run, result, paths):
    from cs_copilot.explorer.artifacts import ExplorerStore

    store = ExplorerStore(run)
    for key, path in paths.items():
        if path is not None:
            yield key, path, store.read(result[key])


def _with_downloads(run, result, paths: dict[str, Path | None]) -> dict:
    from .structure_downloads import publish_new_files

    if downloaded := publish_new_files(_artifact_files(run, result, paths)):
        result["downloaded"] = downloaded
    return result


def _page_output(run, result, args):
    html = getattr(args, "html", None)
    if args.structures_dir is None:
        return _with_downloads(run, result, {"view_ref": html}) if html is not None else result

    from .structure_downloads import save_structure_page

    return save_structure_page(
        result,
        args.structures_dir,
        cursor=args.cursor,
        limit=args.limit,
        additional_files=_artifact_files(run, result, {"view_ref": html}),
    )


def _export_paths(directory):
    return {
        "manifest_ref": directory / "manifest.json",
        "sdf_ref": directory / "structures.sdf",
        "csv_ref": directory / "observations.csv",
    }


def _download_export(run, manifest_ref, directory):
    from cs_copilot.explorer.artifacts import ExplorerStore, explorer_artifact_id

    store = ExplorerStore(run)

    def metadata(ref, kinds, mime):
        info = store.describe(ref)
        expected_id = explorer_artifact_id(
            info["kind"], info["mime_type"], info["sha256"], tuple(info["parents"])
        )
        if ref != f"cscopilot://runs/{run.layout.run_id}/artifacts/{expected_id}":
            raise ValueError("Export artifact identity differs from its registered metadata")
        if info["kind"] not in kinds or info["mime_type"] != mime:
            raise ValueError(f"Expected a registered {' or '.join(kinds)} artifact")
        return info

    def document(ref):
        data = json.loads(store.read(ref))
        if (
            not isinstance(data, dict)
            or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1
        ):
            raise ValueError("Unsupported export document schema")
        return data

    info = metadata(
        manifest_ref, ("explorer_export", "explorer_handoff_export"), "application/json"
    )
    handoff = info["kind"] == "explorer_handoff_export"
    if handoff:
        from cs_copilot.explorer.handoff import _workspace as checked_handoff_workspace

        checked_handoff_workspace()
    manifest = document(manifest_ref)
    digests = manifest.get("output_sha256")
    if not isinstance(digests, dict) or not {"csv", "sdf"} <= digests.keys():
        raise ValueError("Missing CSV or SDF checksum in export manifest")
    if handoff:
        if (
            manifest.get("session_id") != run.layout.session_id
            or manifest.get("run_id") != run.layout.run_id
        ):
            raise ValueError("Handoff export does not belong to this recipient session and run")
        anchor = manifest["provenance_ref"]
        provenance = metadata(anchor, ("explorer_handoff_provenance",), "application/json")
        source = document(anchor).get("source")
        if (
            provenance["parents"]
            or not isinstance(source, dict)
            or source != manifest.get("source")
            or source.get("membership_sha256") != manifest.get("membership_sha256")
        ):
            raise ValueError("Handoff export disagrees with its registered source provenance")
    else:
        anchor = manifest["selection_ref"]
        metadata(anchor, ("explorer_selection",), "application/json")
        if document(anchor)["membership_sha256"] != manifest["membership_sha256"]:
            raise ValueError("Export disagrees with its registered selection")
    if info["parents"] != [anchor, manifest["csv_ref"], manifest["sdf_ref"]]:
        raise ValueError("Export file references differ from the registered manifest parents")
    for key, kind, mime in (
        ("csv", "explorer_assay_export", "text/csv"),
        ("sdf", "explorer_structure_export", "chemical/x-mdl-sdfile"),
    ):
        child = metadata(manifest[f"{key}_ref"], (kind,), mime)
        if child["parents"] != [anchor] or child["sha256"] != digests[key]:
            raise ValueError(
                f"Registered {key.upper()} parent or checksum differs from the manifest"
            )
    result = {
        **manifest,
        "manifest_ref": manifest_ref,
        "session_id": run.layout.session_id,
        "run_id": run.layout.run_id,
    }
    return _with_downloads(run, result, _export_paths(directory))


def _doctor(root: Path, distribution: str) -> dict:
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
    if not mcp_installed and distribution == "cs-copilot":
        fixes.append("Install the MCP extra to connect an external client.")
    return {
        "distribution": distribution,
        "version": version(distribution),
        "executable": sys.executable,
        "workspace": str(root),
        "storage_backend": backend,
        "workspace_writable": True,
        "rdkit_installed": rdkit_installed,
        "matplotlib_installed": matplotlib_installed,
        "mcp_installed": mcp_installed,
        "fixes": fixes,
    }


def execute(args, *, distribution="cs-copilot") -> dict:
    """Resolve CLI state for this invocation and delegate to the shared Explorer service."""
    if getattr(args, "action", None) == "check-connection":
        from cs_copilot.mcp.discovery import check_connection

        return check_connection(args.url, args.issuer, args.scope)
    if getattr(args, "action", None) in {"preview", "import"}:
        inputs = _inputs(args)
        mapping = _column_mapping(args.column_mapping)
        if args.action == "preview":
            from .registry import preview_import

            return preview_import(*inputs, column_mapping=mapping)
    project = getattr(args, "action", None) == "project"
    if project:
        from .project_pins import execute_project

        if args.pin_action != "pin":
            return execute_project(args)
    configured = getattr(args, "workspace", None)
    if configured is None:
        configured = Path(os.getenv("CHEMSPACE_WORKSPACE") or DEFAULT_LOCAL_WORKSPACE).expanduser()
        if not configured.is_absolute():
            raise ValueError("CHEMSPACE_WORKSPACE must be an absolute data directory")
    downloading = getattr(args, "action", None) == "download"
    continuing = getattr(args, "action", None) == "continue"
    # Keep every path component for the local owner and verified download checks.
    configured = configured.expanduser()
    root = configured.absolute() if downloading or continuing else configured.resolve()
    if project:
        return execute_project(args, root)
    demo = args.command == "demo"
    if demo:
        from cs_copilot.examples.explorer import inspect_reference

        if os.path.lexists(args.html.expanduser()):
            raise FileExistsError(f"Output already exists: {args.html}")
        node = args.node
        if node is not None:
            inspect_reference(node)
    with _workspace_scope(root, local=demo or downloading):
        if args.command == "doctor":
            return _doctor(root, distribution)

        from cs_copilot.explorer import service
        from cs_copilot.storage import S3, validate_identifier
        from cs_copilot.workflows import RunContext

        if getattr(args, "action", None) == "import" and args.expected_preview_sha256 is not None:
            from .registry import preview_digest

            # Reject a changed input before creating even an empty run for it.
            service.check_preview_digest(
                preview_digest(*inputs, column_mapping=mapping), args.expected_preview_sha256
            )
        if continuing and not getattr(args, "session_id", None):
            raise ValueError("Owner continuation requires the original --session-id explicitly")
        session = validate_identifier(
            getattr(args, "session_id", None) or os.getenv("SESSION_ID") or "explorer",
            field="session_id",
        )
        run_id = _run_from_refs(args)
        with S3.scoped_session_prefix(f"sessions/{session}"):
            if continuing:
                from .child_run import continue_selection

                return continue_selection(root, run_id, session, args.selection, args.child_run_id)
            if downloading:
                with S3.secure_local_reads():
                    run = RunContext.load(run_id, session_id=session)
                    return _download_export(run, args.manifest, args.output_dir)
            run = (
                RunContext.load(run_id, session_id=session)
                if run_id
                else RunContext.create("mcp-session", session_id=session)
            )
            if demo:
                if node is None:
                    from cs_copilot.examples.gtm import gtm_inputs

                    dataset = service.import_dataset(run, *gtm_inputs(args.library or "both"))
                    mapped = service.open_map(run, dataset["dataset_ref"])
                    if mapped["method"]["name"] != "fitted-gtm/v1":
                        raise ValueError("The GTM example requires the packaged fitted projection")
                    mapped.update(
                        workspace=str(root), storage_backend="local", counts=dataset["counts"]
                    )
                    return _with_downloads(run, mapped, {"view_ref": args.html})
                from rdkit import rdBase

                # The fixture includes one invalid structure. Its reason is reported below.
                with rdBase.BlockLogs():
                    dataset = service.import_dataset(run, *_reference_inputs())
                mapped = service.open_map(run, dataset["dataset_ref"])
                result = service.save_selection(run, mapped["map_ref"], nodes=[node])
                result.update(
                    node=node,
                    workspace=str(root),
                    storage_backend="local",
                    exclusions=dataset["exclusions"],
                )
                return _with_downloads(run, result, {"view_ref": args.html})
            if args.action == "import":
                return service.import_dataset(
                    run,
                    *inputs,
                    column_mapping=mapping,
                    expected_preview_sha256=args.expected_preview_sha256,
                )
            if args.action == "map":
                result = service.open_map(run, args.dataset, projection_ref=args.projection_ref)
                return _with_downloads(
                    run, result, {"figure_ref": args.figure, "view_ref": args.html}
                )
            if args.action == "inspect":
                result = service.inspect_view(
                    run,
                    args.map,
                    nodes=args.nodes,
                    compounds=args.compounds,
                    region=args.region,
                    cursor=args.cursor,
                    limit=args.limit,
                    include_depictions=args.structures_dir is not None,
                )
                return _page_output(run, result, args)
            if args.action == "save":
                result = service.save_selection(
                    run,
                    args.map,
                    nodes=args.nodes,
                    compounds=args.compounds,
                    region=args.region,
                    name=args.name,
                )
                return _with_downloads(run, result, {"view_ref": args.html})
            if args.action == "get":
                result = service.get_selection(
                    run,
                    args.selection,
                    cursor=args.cursor,
                    limit=args.limit,
                    include_depictions=args.structures_dir is not None,
                )
                return _page_output(run, result, args)
            if args.action == "compare":
                result = service.compare_selections(run, args.left, args.right)
                if args.figure is not None:
                    from .figure import comparison_png

                    destination = args.figure.expanduser().absolute()
                    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
                        with tempfile.NamedTemporaryFile(dir=staging, delete=False) as output:
                            output.write(comparison_png(result))
                        os.link(output.name, destination)
                    result["downloaded"] = {"figure": str(destination)}
                return result
            result = service.export_selection(run, args.selection)
            if args.output_dir:
                return _with_downloads(run, result, _export_paths(args.output_dir))
            return result
