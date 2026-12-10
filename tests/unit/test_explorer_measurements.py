"""The Explorer exposes derived numeric evidence separately from original assay rows."""

import csv
import json
from copy import deepcopy
from importlib.resources import files

import pytest

from cs_copilot.explorer.measurements import derived_measurements


def test_reference_observations_retain_values_and_bound_directions():
    resource = files("cs_copilot.examples").joinpath("explorer_v1", "assays.csv")
    with resource.open(encoding="utf-8", newline="") as handle:
        observations = list(csv.DictReader(handle))
    original = deepcopy(observations)
    result = derived_measurements(observations)
    assert result["r01"] == {
        "measurement_status": "exact",
        "normalized_value": 8.0,
        "normalized_relation": "=",
        "score_name": "pIC50",
        "scale": "-log10(mol/L)",
    }
    assert result["r02"] == {
        **result["r01"],
        "measurement_status": "censored",
        "normalized_relation": ">",
    }
    assert result["r04"]["normalized_value"] == pytest.approx(7.30103)
    assert observations == original


def test_mixed_endpoints_only_publish_supported_numeric_evidence():
    def row(i, endpoint, relation, value, unit):
        return {
            "observation_id": i,
            "endpoint": endpoint,
            "relation": relation,
            "value": value,
            "unit": unit,
        }

    result = derived_measurements(
        [
            row("A", "Ki", "≥", 1, "µM"),
            row("B", "arbitrary endpoint", "=", 10, "nM"),
            row("C", "Kd", "=", 10, None),
            row("D", "EC50", "~", 10, "nM"),
            row("E", "IC50", "=", float("inf"), "nM"),
            row("F", "", "=", 10, "nM"),
        ]
    )
    assert result["A"]["score_name"] == "pKi"
    assert result["A"]["normalized_value"] == 6.0
    assert result["A"]["normalized_relation"] == "<="
    for key, status in {
        "B": "excluded",
        "C": "missing",
        "D": "excluded",
        "E": "excluded",
        "F": "missing",
    }.items():
        assert result[key] == {
            "measurement_status": status,
            "normalized_value": None,
            "normalized_relation": None,
            "score_name": None,
            "scale": None,
        }
    json.dumps(result, allow_nan=False)
    assert derived_measurements([row("B", "arbitrary endpoint", "=", 10, "nM")]) == {
        "B": result["B"]
    }
    assert derived_measurements([]) == {}
