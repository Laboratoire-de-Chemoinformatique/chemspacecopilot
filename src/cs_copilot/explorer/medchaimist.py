"""Compute molecular descriptors with the installed MedChAImist CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import Distribution
from pathlib import Path

MAX_STRUCTURE_RECORDS = 100
_MAX_ARGUMENT_BYTES = 24 * 1024
_MAX_RESULT_BYTES = 4 * 1024 * 1024
_TIMEOUT_SECONDS = 60
_UNITS = {
    "mw": "Da",
    "logp": "dimensionless",
    "hbd": "count",
    "hba": "count",
    "tpsa": "Å²",
    "rotatable_bonds": "count",
    "rings": "count",
    "aromatic_rings": "count",
    "qed": "dimensionless",
    "lipinski_violations": "count",
}


def installation() -> tuple[Path, str]:
    """Identify the installed console script and its distribution version without launching it."""
    command = os.getenv("CHEMSPACE_MEDCHAIMIST", "medchaimist")
    found = shutil.which(command)
    if not found:
        raise RuntimeError(
            "Cannot find MedChAImist. Install its CLI or set CHEMSPACE_MEDCHAIMIST "
            "to the installed medchaimist executable."
        )
    executable = Path(found).resolve()
    prefix = executable.parent.parent
    # The 0.5.3 CLI supplies no --version or version in its tool JSON. Read the
    # distribution whose installed-file RECORD identifies this exact executable.
    sites = [prefix / "Lib" / "site-packages"]
    sites.extend(prefix.glob("lib/python*/site-packages"))
    sites.extend(prefix.glob("lib/python*/dist-packages"))
    versions = set()
    for site in sites:
        for info in site.glob("medchaimist-*.dist-info"):
            dist = Distribution.at(info)
            if dist.version and any(
                entry.name == executable.name
                and Path(dist.locate_file(entry)).resolve() == executable
                for entry in dist.files or ()
            ):
                versions.add(dist.version)
    if len(versions) != 1:
        raise RuntimeError(
            "Cannot determine the installed MedChAImist version for this executable. "
            "Point CHEMSPACE_MEDCHAIMIST to the pip/uv-installed console script."
        )
    return executable, versions.pop()


def _run_provider(executable: Path, arguments: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="chemspace-medchaimist-") as directory:
        env = {
            "PATH": os.pathsep.join((str(executable.parent), os.defpath)),
            "HOME": directory,
            "USERPROFILE": directory,
            "XDG_DATA_HOME": directory,
            "XDG_CONFIG_HOME": directory,
            "XDG_CACHE_HOME": directory,
            "TMPDIR": directory,
            "TMP": directory,
            "TEMP": directory,
            "PYTHON_DOTENV_DISABLED": "1",
            "MCP_ENABLED": "false",
            "MCP_SERVERS_JSON": "{}",
            "PYTHONIOENCODING": "utf-8",
        }
        if "SystemRoot" in os.environ:
            env["SystemRoot"] = os.environ["SystemRoot"]
        # MedChAImist may also return depictions. Keep stdout off the Python
        # heap until the process is finished and the document size is checked.
        with tempfile.TemporaryFile(dir=directory) as output:
            try:
                result = subprocess.run(
                    [str(executable), "--json", "tool", "mol_properties", "--args", arguments],
                    cwd=directory,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    timeout=_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("MedChAImist mol_properties timed out") from exc
            except OSError as exc:
                raise RuntimeError("Could not start the installed MedChAImist executable") from exc
            if result.returncode:
                raise RuntimeError(
                    f"MedChAImist mol_properties exited with status {result.returncode}"
                )
            if output.tell() > _MAX_RESULT_BYTES:
                raise ValueError("MedChAImist mol_properties returned too much data")
            output.seek(0)
            try:
                data = json.loads(output.read().decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ValueError("MedChAImist mol_properties returned invalid JSON") from exc
    if not isinstance(data, dict) or data.get("error"):
        raise RuntimeError("MedChAImist mol_properties did not complete successfully")
    return data


def _properties(row: dict) -> dict:
    values = {}
    for field, unit in _UNITS.items():
        value = row.get(field)
        if unit == "count":
            if type(value) is not int or value < 0:
                raise ValueError(f"MedChAImist returned an invalid or missing count for {field}")
        else:
            if (
                type(value) not in (int, float)
                or not -sys.float_info.max <= value <= sys.float_info.max
            ):
                raise ValueError(f"MedChAImist returned an invalid or missing number for {field}")
            value = float(value)
            if (field in ("mw", "tpsa") and value < 0) or (field == "qed" and not 0 <= value <= 1):
                raise ValueError(f"MedChAImist returned an out-of-range {field}")
        values[field] = value
    if values["aromatic_rings"] > values["rings"] or values["lipinski_violations"] > 4:
        raise ValueError("MedChAImist returned inconsistent ring or Lipinski rule counts")
    return values


def compute_mol_properties(records: list[dict]) -> dict:
    """Profile selected source records atomically, preserving their order and identity."""
    if not 1 <= len(records) <= MAX_STRUCTURE_RECORDS:
        raise ValueError(f"Choose between 1 and {MAX_STRUCTURE_RECORDS} structure records")
    identities = set()
    inputs = {}
    for record in records:
        if not isinstance(record, dict) or not all(
            isinstance(record.get(k), str) and record[k].strip()
            for k in ("compound_id", "batch_id", "smiles")
        ):
            raise ValueError("A selected structure is missing its compound ID, batch ID or SMILES")
        identity = (record["compound_id"], record["batch_id"])
        if identity in identities:
            raise ValueError("The selection contains a duplicate compound and batch ID")
        identities.add(identity)
        inputs[record["smiles"]] = None
    arguments = json.dumps({"smiles_list": list(inputs)}, separators=(",", ":"))
    if len(arguments.encode("ascii")) > _MAX_ARGUMENT_BYTES:
        raise ValueError("Selected SMILES exceed the MedChAImist CLI argument limit")

    executable, version = installation()
    payload = _run_provider(executable, arguments)
    if not isinstance(payload.get("results"), list) or payload.get("errors") != []:
        raise ValueError("MedChAImist returned incomplete or unsupported molecular properties")
    by_smiles = {}
    for row in payload["results"]:
        if not isinstance(row, dict):
            raise ValueError("MedChAImist returned an unsupported property row")
        smiles = row.get("input_smiles")
        if not isinstance(smiles, str) or smiles not in inputs or smiles in by_smiles:
            raise ValueError("MedChAImist returned an unknown or duplicated input SMILES")
        by_smiles[smiles] = _properties(row)
    if by_smiles.keys() != inputs.keys():
        raise ValueError("MedChAImist omitted a submitted structure")
    return {
        "provider": "MedChAImist",
        "version": version,
        "operation": "mol_properties",
        "units": dict(_UNITS),
        "records": [
            {
                "compound_id": r["compound_id"],
                "batch_id": r["batch_id"],
                "smiles": r["smiles"],
                **by_smiles[r["smiles"]],
            }
            for r in records
        ],
    }
