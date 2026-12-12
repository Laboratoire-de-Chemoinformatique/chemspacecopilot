"""Read original registry records and exchange selected structures as an SDfile."""

import csv
import hashlib
import io
import json
from collections import Counter

from rdkit import Chem, rdBase

_REGISTRY_COLUMNS = ("compound_id", "batch_id", "smiles")
_OBSERVATION_COLUMNS = (
    "observation_id",
    "compound_id",
    "batch_id",
    "assay_id",
    "endpoint",
    "relation",
    "value",
    "unit",
)
REQUIRED_FIELDS = {"registry": _REGISTRY_COLUMNS, "assays": _OBSERVATION_COLUMNS}
_SAMPLE_ROWS = 5
_SAMPLE_CELL_CHARS = 512
_HEADER_COUNT = 32
_HEADER_CHARS = 128


class ImportValidationError(ValueError):
    """The original source files or their proposed field mapping failed validation."""


def _label(name):
    if isinstance(name, str) and len(name) > _HEADER_CHARS:
        return f"<name of {len(name)} characters>"
    return repr(name)


def _effective_mapping(column_mapping, issues):
    effective = {
        section: {key: key for key in fields} for section, fields in REQUIRED_FIELDS.items()
    }
    if column_mapping is None:
        return effective
    if not isinstance(column_mapping, dict):
        issues.append("column_mapping must be an object with registry and/or assays sections")
        return effective
    for section, overrides in column_mapping.items():
        if section not in effective:
            issues.append(
                f"Unknown column_mapping section {_label(section)}; use registry or assays"
            )
            continue
        if not isinstance(overrides, dict):
            issues.append(
                f"column_mapping.{section} must map required fields to source header names"
            )
            continue
        for field, source in overrides.items():
            if field not in effective[section]:
                issues.append(
                    f"Unknown canonical field {_label(field)} in column_mapping.{section}"
                )
            elif not isinstance(source, str) or not source.strip():
                issues.append(
                    f"column_mapping.{section}.{field} requires a nonempty source header name"
                )
            else:
                effective[section][field] = source
    for section, fields in effective.items():
        repeated = [
            _label(source) for source, count in Counter(fields.values()).items() if count > 1
        ]
        if repeated:
            issues.append(
                f"{section} maps multiple required fields to the same source column: {repeated!r}"
            )
    return effective


def _open_csv(data: bytes, mapping: dict[str, str], label: str, headers: dict) -> csv.DictReader:
    if not isinstance(data, bytes):
        raise ValueError(f"{label} CSV must be supplied as bytes")
    stream = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="")
    reader = csv.DictReader(stream, strict=True)
    try:
        header = reader.fieldnames or []
        headers[label] = header
        if any(not field.strip() for field in header) or len(set(header)) != len(header):
            raise ValueError(f"{label} contains empty or duplicate column names")
        inverse = {source: field for field, source in mapping.items()}
        missing = [
            f"{field} ({_label(source)})"
            for field, source in mapping.items()
            if source not in header
        ]
        if missing:
            raise ValueError(
                f"{label} is missing columns for {', '.join(missing)}. Set column_mapping.{label} "
                "to the exact source header for each missing field."
            )
        collisions = set(header).difference(inverse).intersection(mapping)
        if collisions:
            raise ValueError(
                f"{label} column mapping would overwrite extra source columns: {sorted(collisions)!r}"
            )
        reader.fieldnames = [inverse.get(source, source) for source in header]
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} CSV must be encoded as UTF-8") from exc
    except csv.Error as exc:
        raise ValueError(f"Invalid {label} CSV header: {exc}") from exc
    return reader


def _read_rows(reader: csv.DictReader, label: str) -> list[dict[str, str]]:
    rows = []
    try:
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{label} line {reader.line_num} has the wrong number of fields")
            rows.append(row)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} CSV must be encoded as UTF-8") from exc
    except csv.Error as exc:
        raise ValueError(f"Invalid {label} CSV on line {reader.line_num}: {exc}") from exc
    return rows


def _identity(record: dict[str, str]) -> tuple[str, str]:
    compound = record["compound_id"]
    batch = record["batch_id"]
    if not compound.strip() or not batch.strip():
        raise ValueError("compound_id and batch_id must both be present")
    return compound, batch


def _read_smiles(text: str) -> Chem.Mol | None:
    options = Chem.SmilesParserParams()
    options.parseName = False
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(text, options) if text.strip() else None


def _sdf_records(data: bytes) -> dict[tuple[str, str], tuple[bytes, str]]:
    """Index complete original blocks so selected SD properties and coordinates survive."""
    records = {}
    block = bytearray()
    for line in io.BytesIO(data):
        block.extend(line)
        if line.rstrip(b"\r\n") != b"$$$$":
            continue
        original = bytes(block)
        block.clear()
        with rdBase.BlockLogs():
            molecule = next(Chem.ForwardSDMolSupplier(io.BytesIO(original)), None)
        if molecule is None or not all(molecule.HasProp(k) for k in ("compound_id", "batch_id")):
            raise ValueError("Invalid SDF record or missing compound_id/batch_id properties")
        key = _identity({k: molecule.GetProp(k) for k in ("compound_id", "batch_id")})
        if key in records:
            raise ValueError(f"Duplicate SDF compound and batch {key!r}")
        records[key] = original, Chem.MolToSmiles(molecule)
    if block.strip():
        raise ValueError("SDF record missing the final $$$$ delimiter")
    return records


def _matching_block(
    records: dict[tuple[str, str], tuple[bytes, str]], key: tuple[str, str], molecule: Chem.Mol
) -> bytes:
    if key not in records:
        raise ValueError(f"Missing companion SDF record for {key!r}")
    original, structure = records[key]
    if structure != Chem.MolToSmiles(molecule):
        raise ValueError(f"Registry and SDF structures disagree for {key!r}")
    return original


def _validate_records(compounds, observations, structures_sdf):
    records = _sdf_records(structures_sdf) if structures_sdf is not None else None
    compounds_seen = set()
    exclusions = []
    for row in compounds:
        key = _identity(row)
        if key in compounds_seen:
            raise ValueError(f"Duplicate registry compound and batch {key!r}")
        compounds_seen.add(key)
        molecule = _read_smiles(row["smiles"])
        if molecule is None or not molecule.GetNumAtoms():
            exclusions.append(
                {"compound_id": key[0], "batch_id": key[1], "reason": "invalid_smiles"}
            )
        elif records is not None:
            _matching_block(records, key, molecule)
            del records[key]
    if records:
        raise ValueError(f"Unexpected companion SDF record for {next(iter(records))!r}")

    observations_seen = set()
    for row in observations:
        observation = row["observation_id"]
        if not observation.strip() or observation in observations_seen:
            raise ValueError(f"Duplicate or missing observation_id {observation!r}")
        observations_seen.add(observation)
        key = _identity(row)
        if key not in compounds_seen:
            raise ValueError(f"Unknown registry compound and batch {key!r} for {observation!r}")
    return {"compounds": compounds, "observations": observations, "exclusions": exclusions}


def _binding_digest(registry_csv, assays_csv, structures_sdf, effective):
    sources = {"registry.csv": registry_csv, "assays.csv": assays_csv}
    if structures_sdf is not None:
        sources["structures.sdf"] = structures_sdf
    if any(not isinstance(data, bytes) for data in sources.values()):
        raise ValueError("Original source files must be supplied as bytes")
    binding = {
        "schema_version": 1,
        "source_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()},
        "effective_mapping": effective,
    }
    encoded = json.dumps(binding, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def preview_digest(
    registry_csv: bytes,
    assays_csv: bytes,
    structures_sdf: bytes | None = None,
    *,
    column_mapping: dict | None = None,
) -> str:
    """Bind exact files and field choices; callers still validate the records before import."""
    issues = []
    effective = _effective_mapping(column_mapping, issues)
    if issues:
        raise ImportValidationError(" ".join(_bounded_issues(issues)))
    return _binding_digest(registry_csv, assays_csv, structures_sdf, effective)


def _bounded_issues(issues):
    messages = [message if len(message) <= 512 else message[:511] + "…" for message in issues[:10]]
    if len(issues) > 10:
        messages.append(f"{len(issues) - 10} more validation issues omitted")
    return messages


def _sample(table, rows, fields, oversized):
    sample = []
    for number, row in enumerate(rows[:_SAMPLE_ROWS], start=1):
        displayed = {}
        for field in fields:
            value = row[field]
            if len(value) <= _SAMPLE_CELL_CHARS:
                displayed[field] = value
            else:
                oversized.append(
                    {"table": table, "row": number, "field": field, "characters": len(value)}
                )
        sample.append(displayed)
    return sample


def _header_preview(header, fields):
    present = set(header)
    mapped = {
        field: {
            "present": name in present,
            "source_characters": len(name),
            "displayed": len(name) <= _HEADER_CHARS,
        }
        for field, name in fields.items()
    }
    wanted = {name for field, name in fields.items() if mapped[field]["displayed"]}
    # Reserve a slot for each mapped column, including ones far to the right.
    chosen = set()
    for i, name in enumerate(header):
        if name in wanted:
            chosen.add(i)
            wanted.remove(name)
    for i, name in enumerate(header):
        if len(chosen) >= _HEADER_COUNT:
            break
        if len(name) <= _HEADER_CHARS:
            chosen.add(i)
    return [header[i] for i in sorted(chosen)], {
        "total": len(header),
        "omitted": len(header) - len(chosen),
        "oversized": sum(len(name) > _HEADER_CHARS for name in header),
        "mapped_fields": mapped,
    }


def _prepare(registry_csv, assays_csv, structures_sdf, column_mapping, *, public):
    issues = []
    headers = {section: [] for section in REQUIRED_FIELDS}
    effective = _effective_mapping(column_mapping, issues)
    preview = {
        "ready": False,
        "issues": issues,
        "headers": headers,
        "required_fields": {section: list(fields) for section, fields in REQUIRED_FIELDS.items()},
        "effective_mapping": effective,
        "sample": {"compounds": [], "observations": []},
        "sample_limits": {
            "rows_per_table": _SAMPLE_ROWS,
            "characters_per_cell": _SAMPLE_CELL_CHARS,
            "headers_per_table": _HEADER_COUNT,
            "characters_per_header": _HEADER_CHARS,
        },
        "sample_omissions": {"extra_columns": {}, "oversized_cells": []},
        "counts": None,
        "excluded_records": None,
        "exclusions": [],
        "exclusion_counts": {},
        "preview_sha256": None,
    }
    readers = {}
    for section, data in (("registry", registry_csv), ("assays", assays_csv)):
        try:
            readers[section] = _open_csv(data, effective[section], section, headers)
        except ValueError as exc:
            issues.append(str(exc))
    if structures_sdf is not None and not isinstance(structures_sdf, bytes):
        issues.append("structures SDF must be supplied as bytes")
    preview["sample_omissions"]["extra_columns"] = {
        section: len(set(fields).difference(effective[section].values()))
        for section, fields in headers.items()
    }
    preview["header_summary"] = {}
    display_headers = {}
    for section, fields in effective.items():
        display_headers[section], preview["header_summary"][section] = _header_preview(
            headers[section], fields
        )
    if public:
        preview["headers"] = display_headers
        preview["effective_mapping"] = {
            section: {field: name for field, name in fields.items() if len(name) <= _HEADER_CHARS}
            for section, fields in effective.items()
        }
    if issues:
        preview["issues"] = _bounded_issues(issues)
        return None, preview
    try:
        records = _validate_records(
            _read_rows(readers["registry"], "registry"),
            _read_rows(readers["assays"], "assays"),
            structures_sdf,
        )
    except ValueError as exc:
        preview["issues"] = _bounded_issues([str(exc)])
        return None, preview

    exclusions = records["exclusions"]
    oversized = preview["sample_omissions"]["oversized_cells"]
    preview.update(
        ready=True,
        sample={
            "compounds": _sample("compounds", records["compounds"], _REGISTRY_COLUMNS, oversized),
            "observations": _sample(
                "observations", records["observations"], _OBSERVATION_COLUMNS, oversized
            ),
        },
        counts={
            "source_compounds": len({r["compound_id"] for r in records["compounds"]}),
            "structure_records": len(records["compounds"]),
            "assay_observations": len(records["observations"]),
        },
        excluded_records=len(exclusions),
        exclusions=_sample(
            "exclusions", exclusions, ("compound_id", "batch_id", "reason"), oversized
        ),
        exclusion_counts=dict(Counter(row["reason"] for row in exclusions)),
        preview_sha256=_binding_digest(registry_csv, assays_csv, structures_sdf, effective),
    )
    return records, preview


def preview_import(
    registry_csv: bytes,
    assays_csv: bytes,
    structures_sdf: bytes | None = None,
    *,
    column_mapping: dict | None = None,
) -> dict:
    """Validate the original files and describe their selected headers, values and full population."""
    _, preview = _prepare(registry_csv, assays_csv, structures_sdf, column_mapping, public=True)
    return preview


def prepare_import(
    registry_csv: bytes,
    assays_csv: bytes,
    structures_sdf: bytes | None = None,
    *,
    column_mapping: dict | None = None,
) -> tuple[dict, dict]:
    """Return canonical records with the complete effective mapping for durable import."""
    records, preview = _prepare(
        registry_csv, assays_csv, structures_sdf, column_mapping, public=False
    )
    if records is None:
        raise ImportValidationError(" ".join(preview["issues"]))
    return records, preview


def parse_registry(
    registry_csv: bytes,
    assays_csv: bytes,
    structures_sdf: bytes | None = None,
    *,
    column_mapping: dict | None = None,
) -> dict:
    """Preserve source values and extra fields; list excluded structures by compound and batch."""
    records, _ = prepare_import(
        registry_csv, assays_csv, structures_sdf, column_mapping=column_mapping
    )
    return records


def export_structures(
    compounds: list[dict[str, str]], structures_sdf: bytes | None = None
) -> bytes:
    """Export one SD record per selected compound/batch, in the requested order."""
    records = _sdf_records(structures_sdf) if structures_sdf is not None else None
    seen = set()
    output = bytearray()
    for row in compounds:
        key = _identity(row)
        if key in seen:
            raise ValueError(f"Duplicate selected compound and batch {key!r}")
        seen.add(key)
        molecule = _read_smiles(row["smiles"])
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError(f"Invalid SMILES for selected compound and batch {key!r}")
        if records is None:
            molecule.SetProp("_Name", key[0])
            for field, value in row.items():
                molecule.SetProp(field, value)
            block = Chem.SDWriter.GetText(molecule).encode("utf-8")
        else:
            block = _matching_block(records, key, molecule)
        output.extend(block)
        if not block.endswith(b"\n"):
            output.extend(b"\n")
    return bytes(output)
