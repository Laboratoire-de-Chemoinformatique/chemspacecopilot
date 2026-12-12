"""Qualified, source-row-level evidence for concentration observations in Explorer."""

from __future__ import annotations

_SCORE_NAMES = {"ic50": "pIC50", "ec50": "pEC50", "ki": "pKi", "kd": "pKd", "mic": "pMIC"}


def derived_measurements(observations: list[dict]) -> dict[str, dict]:
    """Return derived values separately from the original observations, keyed by source ID.

    A supported concentration endpoint and a recognized molar unit are both
    required for conversion. Unknown endpoints have no derived scale or value.
    """
    if not observations:
        return {}

    import pandas as pd

    from cs_copilot.tools.chemistry.activity_schema import ActivityMapping, normalized_measurements

    frame = pd.DataFrame.from_records(
        observations, columns=["observation_id", "endpoint", "value", "unit", "relation"]
    ).set_index("observation_id", verify_integrity=True)
    endpoints = frame["endpoint"].astype("string").fillna("").str.strip().str.casefold()
    score_names = endpoints.map(_SCORE_NAMES)
    supported = frame.loc[score_names.notna()]
    mapping = ActivityMapping(
        smiles_column=None,
        activity_column="value",
        activity_kind="regression",
        activity_semantics="lower_is_better",
        source_format="explorer",
        endpoint_column="endpoint",
        units_column="unit",
        relation_column="relation",
    )
    measurements = normalized_measurements(supported, mapping).reindex(frame.index)
    result = {}
    for observation_id, row in measurements.iterrows():
        status = row["measurement_status"]
        if pd.isna(status):
            status = "excluded" if endpoints.at[observation_id] else "missing"
        available = status in {"exact", "censored"}
        result[observation_id] = {
            "measurement_status": status,
            "normalized_value": float(row["normalized_value"]) if available else None,
            "normalized_relation": row["normalized_relation"] if available else None,
            "score_name": score_names.at[observation_id] if available else None,
            "scale": "-log10(mol/L)" if available else None,
        }
    return result
