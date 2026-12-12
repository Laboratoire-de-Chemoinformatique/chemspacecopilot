"""Install the local Explorer plugin through the native Codex and Claude Code CLIs."""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sysconfig
import tempfile
from contextlib import contextmanager
from pathlib import Path

from cs_copilot.explorer import DEFAULT_LOCAL_WORKSPACE

MARKETPLACE = "chemspace-local"
PLUGIN = "chemspace-copilot"
SELECTOR = f"{PLUGIN}@{MARKETPLACE}"
_PLUGIN_DIR = Path("plugins", PLUGIN)
_MARKETS = (Path(".agents/plugins/marketplace.json"), Path(".claude-plugin/marketplace.json"))
_PLUGIN_FILES = (
    ".claude-plugin/plugin.json",
    ".codex-plugin/plugin.json",
    ".mcp.json",
    "README.md",
    "skills/chemspace-explorer/SKILL.md",
    "skills/chemspace-orchestrate/SKILL.md",
    "skills/chemspace-orchestrate/agents/openai.yaml",
)
_MARKER = Path(".chemspace-client-setup.json")
_OWNER = b'{"generator":"cscopilot setup","format":1}\n'


def add_command(commands):
    setup = commands.add_parser("setup", help="Install the local Explorer plugin in a client.")
    setup.add_argument(
        "clients",
        nargs="+",
        choices=("codex", "claude"),
        metavar="CLIENT",
        help="codex, claude, or both separated by a space",
    )
    setup.add_argument(
        "--workspace", type=Path, help="Default Explorer workspace for both clients."
    )


def _template_root(distribution="cs-copilot"):
    if distribution == "cs-copilot-explorer":
        private = Path(__file__).resolve().parents[1] / "client-setup"
        if private.is_dir():
            return private
        raise RuntimeError(
            "Explorer client templates are missing. Reinstall the cs-copilot-explorer wheel."
        )
    installed = Path(sysconfig.get_path("data")) / "share/chemspace-copilot/client-setup"
    if installed.is_dir():
        return installed
    # An editable install loads this module directly from a src-layout checkout.
    module = Path(__file__).resolve()
    checkout = module.parents[2]
    if (
        checkout / "src/cs_copilot/client_setup.py" == module
        and (checkout / "pyproject.toml").is_file()
        and all((checkout / p).is_file() for p in _MARKETS)
    ):
        return checkout
    raise RuntimeError("Client templates are missing. Reinstall the full cs-copilot wheel.")


def _workspace(configured):
    if configured is None:
        configured = Path(os.getenv("CHEMSPACE_WORKSPACE") or DEFAULT_LOCAL_WORKSPACE).expanduser()
        if not configured.is_absolute():
            raise ValueError("CHEMSPACE_WORKSPACE must be an absolute data directory")
    root = configured.expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise ValueError(f"The workspace must be a directory: {root}")
    return root


def _market_location():
    fallback = (
        Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
        if os.name == "nt"
        else Path.home() / ".local/share"
    )
    base = Path(os.getenv("XDG_DATA_HOME") or fallback).expanduser()
    if not base.is_absolute():
        raise ValueError("The local user data directory must be absolute")
    return base.resolve() / "chemspace-copilot/client-setup" / MARKETPLACE


def _mcp_executable(distribution):
    name = "chemspace-explorer-mcp" if distribution == "cs-copilot-explorer" else "cscopilot-mcp"
    command = shutil.which(name, path=sysconfig.get_path("scripts"))
    if not command or importlib.util.find_spec("mcp") is None:
        raise RuntimeError(
            f"Setup requires {name} and the MCP SDK in this Python environment. "
            f"Install the {distribution} wheel with its [mcp] extra."
        )
    return str(Path(command).absolute())


def _json(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def _render_templates(source, server, workspace):
    paths = (*_MARKETS, *(_PLUGIN_DIR / name for name in _PLUGIN_FILES))
    content = {path: (source / path).read_bytes() for path in paths}
    for path in _MARKETS:
        value = json.loads(content[path])
        value["name"] = MARKETPLACE
        if path == _MARKETS[0]:
            value["interface"]["displayName"] = "ChemSpace Local"
        content[path] = _json(value)
    for path in (_PLUGIN_DIR / ".codex-plugin/plugin.json", _PLUGIN_DIR / ".mcp.json"):
        value = json.loads(content[path])
        spec = value["mcpServers"][PLUGIN]
        spec.update(
            command=server,
            args=[
                "--default-profile",
                "explorer",
                "--default-workspace",
                str(workspace),
                "--local-handoffs-if-explorer",
            ],
        )
        spec.setdefault("env", {})["USE_S3"] = "false"
        content[path] = _json(value)
    digest = hashlib.sha256()
    for path, data in sorted(content.items()):
        digest.update(path.as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
    revision = digest.hexdigest()[:24]
    for name in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
        path = _PLUGIN_DIR / name
        value = json.loads(content[path])
        version = f"{value['version'].split('+')[0]}+local.{revision}"
        value["version"] = version
        content[path] = _json(value)
    for path in _MARKETS:
        value = json.loads(content[path])
        [entry] = value["plugins"]
        location = f"./releases/{revision}/{_PLUGIN_DIR.as_posix()}"
        if path == _MARKETS[0]:
            entry["source"]["path"] = location
        else:
            entry["source"] = location
        content[path] = _json(value)
    return revision, version, content


@contextmanager
def _setup_lock(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".setup.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield  # Closing the file releases the lock on both platforms.


def _write_tree(root, files):
    root.mkdir(mode=0o700)
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _owned_market(root, path):
    live = root / path
    if live.resolve() != live:
        return False
    try:
        data = live.read_bytes()
        [plugin] = json.loads(data)["plugins"]
        source = plugin["source"]["path"] if path == _MARKETS[0] else plugin["source"]
        match = re.fullmatch(r"\./releases/([0-9a-f]{24})/plugins/chemspace-copilot", source)
        if match:
            published = root / "releases" / match.group(1) / path
            return published.resolve() == published and data == published.read_bytes()
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return False


def _publish(root, clients, revision, files):
    release = Path("releases", revision)
    with tempfile.TemporaryDirectory(prefix=".setup-", dir=root.parent) as tmp:
        stage = Path(tmp) / "stage"
        if not os.path.lexists(root):
            initial = {release / path: data for path, data in files.items()}
            initial.update({path: files[path] for path in _MARKETS})
            initial[_MARKER] = _OWNER
            _write_tree(stage, initial)
            stage.rename(root)
            return
        marker = root / _MARKER
        if marker.resolve() != marker or not marker.is_file() or marker.read_bytes() != _OWNER:
            raise RuntimeError(
                f"Another file or directory occupies {root}. Move it aside before setup."
            )
        active = [_MARKETS[0] if client == "codex" else _MARKETS[1] for client in clients]
        for path in active:
            if not _owned_market(root, path):
                raise RuntimeError(
                    f"The generated marketplace {root / path} has changed. Move the managed directory {root} to a backup, then rerun setup."
                )
        target = root / release
        if target.parent.resolve() != target.parent:
            raise RuntimeError(
                f"Unexpected link in the managed marketplace at {root}. Move it aside before setup."
            )
        if os.path.lexists(target):
            # Reject edits and extra files such as new plugin hooks in a managed release.
            existing = {
                p.relative_to(target) for p in target.rglob("*") if p.is_symlink() or not p.is_dir()
            }
            if (
                target.is_symlink()
                or existing != files.keys()
                or any(
                    (target / p).is_symlink() or (target / p).read_bytes() != content
                    for p, content in files.items()
                )
            ):
                raise RuntimeError(
                    f"The installed plugin templates have changed at {target}. Move the managed marketplace {root} to a backup, then rerun setup."
                )
        else:
            _write_tree(stage, files)
            stage.rename(target)
        for path in active:
            # Clients see either complete revision even if setup is interrupted here.
            if (root / path).read_bytes() != files[path]:
                replacement = Path(tmp) / "manifest.json"
                replacement.write_bytes(files[path])
                replacement.replace(root / path)


def _native(binary, *args, as_json=False):
    cmd = [binary, "plugin", *args]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{Path(binary).name} plugin {' '.join(args)} timed out. Rerun setup to continue."
        ) from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{Path(binary).name} plugin {' '.join(args)} failed. {detail}")
    if as_json:
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{Path(binary).name} returned an unreadable plugin list. Update the client and retry."
            ) from exc


def _registered(client, binary, root):
    reply = _native(binary, "marketplace", "list", "--json", as_json=True)
    listings = reply.get("marketplaces") if isinstance(reply, dict) and client == "codex" else reply
    if not isinstance(listings, list):
        raise ValueError(f"Unexpected {client} marketplace list. Update the client and retry.")
    for item in listings:
        if item.get("name") != MARKETPLACE:
            continue
        location = item.get("root") if client == "codex" else item.get("path")
        if (
            not location
            or Path(location).resolve() != root
            or (
                client == "codex" and item.get("marketplaceSource", {}).get("sourceType") != "local"
            )
            or (client == "claude" and item.get("source") != "directory")
        ):
            raise RuntimeError(
                f"{client} already uses the name {MARKETPLACE} for another marketplace. "
                f"Review it with {client} plugin marketplace list before retrying."
            )
        return True
    return False


def _installed(client, binary):
    listings = _native(binary, "list", "--json", as_json=True)
    entries = (
        listings.get("installed") if isinstance(listings, dict) and client == "codex" else listings
    )
    if not isinstance(entries, list):
        raise ValueError(f"Unexpected {client} plugin list. Update the client and rerun setup.")
    key = "pluginId" if client == "codex" else "id"
    return next(
        (
            entry
            for entry in entries
            if entry.get(key) == SELECTOR and (client == "codex" or entry.get("scope") == "user")
        ),
        None,
    )


def setup_clients(clients, workspace=None, *, distribution="cs-copilot"):
    workspace = _workspace(workspace)
    root = _market_location()
    server = _mcp_executable(distribution)
    revision, version, files = _render_templates(_template_root(distribution), server, workspace)
    binaries = {}
    for client in dict.fromkeys(clients):
        binary = shutil.which(client)
        if not binary:
            raise RuntimeError(
                f"Install the {client} CLI and make its executable available on PATH, then rerun setup."
            )
        binaries[client] = binary
    with _setup_lock(root.parent):
        registered = {
            client: _registered(client, binary, root) for client, binary in binaries.items()
        }
        _publish(root, binaries, revision, files)
        for client, binary in binaries.items():
            if not registered[client]:
                _native(binary, "marketplace", "add", str(root))
            installed = _installed(client, binary)
            if installed and not installed.get("enabled"):
                raise RuntimeError(
                    f"{SELECTOR} is already installed but disabled. Enable it in {client}'s plugin settings, then rerun setup."
                )
            if not installed or installed.get("version") != version:
                action = "add" if client == "codex" else ("update" if installed else "install")
                scope = ("--scope", "user") if client == "claude" else ()
                _native(binary, action, SELECTOR, *scope)
                current = _installed(client, binary)
                if not current or not current.get("enabled") or current.get("version") != version:
                    raise RuntimeError(
                        f"{client} has not activated {SELECTOR} version {version}. "
                        f"Check {client} plugin list, then rerun setup."
                    )
            print(
                f"{client}: {SELECTOR} installed. Restart {client} to open ChemSpace Explorer.",
                flush=True,
            )
    print(f"Workspace: {workspace}\nLocal marketplace: {root}")
