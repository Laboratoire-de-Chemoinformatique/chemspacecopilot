"""Read original registry records and exchange selected structures as an SDfile."""

import csv
import io

from rdkit import Chem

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


def _read_csv(data: bytes, columns: tuple[str, ...], label: str) -> list[dict[str, str]]:
    stream = io.StringIO(data.decode("utf-8-sig"), newline="")
    reader = csv.DictReader(stream, strict=True)
    try:
        header = reader.fieldnames or []
        missing = set(columns).difference(header)
        if missing:
            raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing))}")
        if any(not field.strip() for field in header) or len(set(header)) != len(header):
            raise ValueError(f"{label} contains empty or duplicate column names")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{label} line {reader.line_num} has the wrong number of fields")
            rows.append(row)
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


def parse_registry(
    registry_csv: bytes, assays_csv: bytes, structures_sdf: bytes | None = None
) -> dict:
    """Preserve source rows verbatim as strings; list mapping exclusions by compound and batch."""
    compounds = _read_csv(registry_csv, _REGISTRY_COLUMNS, "registry")
    observations = _read_csv(assays_csv, _OBSERVATION_COLUMNS, "assays")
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
