"""Include the same local Explorer implementation in the wheel and its rebuildable sdist."""

import tomllib
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def _include_client_templates(repo, target, includes):
    # Both distributions ship the same public files, in separate installation locations.
    with (repo / "pyproject.toml").open("rb") as metadata:
        targets = tomllib.load(metadata)["tool"]["hatch"]["build"]["targets"]
    public_root = "share/chemspace-copilot/client-setup/"
    for source, destination in targets["wheel"]["shared-data"].items():
        if destination.startswith(public_root):
            relative = destination.removeprefix(public_root)
            includes[str(repo / source)] = (target / relative).as_posix()


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        runtime = Path("chemspace_explorer/_runtime/cs_copilot")
        if (root / "src" / runtime / "explorer/service.py").is_file():
            # A standalone source archive already contains the shared sources and license.
            return
        repo = root.parents[1]
        source = repo / "src/cs_copilot"
        target = Path("src") / runtime if self.target_name == "sdist" else runtime
        includes = build_data["force_include"]
        _include_client_templates(repo, target.parent / "client-setup", includes)
        patterns = (
            "commands.py",
            "examples/*.py",
            "examples/explorer_v1/*",
            "explorer/*.py",
            "storage/*.py",
            "workflows/*.py",
            "execution/__init__.py",
            "execution/context.py",
            "execution/errors.py",
            "execution/tracing.py",
            "tools/chemistry/activity_schema.py",
            "tools/chemistry/smiles_columns.py",
        )
        for pattern in patterns:
            paths = sorted(path for path in source.glob(pattern) if path.is_file())
            if not paths:
                raise ValueError(f"Missing Explorer build input: {pattern}")
            for path in paths:
                includes[str(path)] = (target / path.relative_to(source)).as_posix()
        for workflow in ("dataset-normalization", "gtm-density-landscape"):
            asset = Path(workflow, "WORKFLOW.md")
            includes[str(repo / "workflow_catalog" / asset)] = (
                target / "workflows/catalog" / asset
            ).as_posix()
