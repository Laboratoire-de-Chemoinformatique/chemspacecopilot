#!/usr/bin/env python
"""Tests for generic activity column inference."""

import pandas as pd
import pytest

from cs_copilot.tools.chemistry.activity_schema import (
    activity_series_for_landscape,
    build_compound_memory_preview,
    infer_activity_mapping,
    normalize_activity_labels,
    normalized_measurements,
)


def test_infers_user_ic50_nm_as_lower_is_better_regression():
    df = pd.DataFrame(
        {
            "canonical_smiles": ["CCO", "CCN"],
            "IC50_nM": [10.0, 100.0],
        }
    )

    mapping = infer_activity_mapping(df)
    values, kind, mapping = activity_series_for_landscape(df, mapping)

    assert mapping.smiles_column == "canonical_smiles"
    assert mapping.activity_column == "IC50_nM"
    assert mapping.activity_kind == "regression"
    assert mapping.activity_semantics == "lower_is_better"
    assert mapping.detected_units == "nm"
    assert kind == "regression"
    assert values.tolist() == pytest.approx([8.0, 7.0])


def test_infers_user_label_activity_as_classification():
    df = pd.DataFrame({"SMILES": ["CCO", "CCN"], "label": ["Active", "inactive"]})

    mapping = infer_activity_mapping(df)
    labels, kind, _mapping = activity_series_for_landscape(df, mapping)

    assert mapping.smiles_column == "SMILES"
    assert mapping.activity_column == "label"
    assert mapping.activity_kind == "classification"
    assert mapping.activity_semantics == "label"
    assert kind == "classification"
    assert labels.tolist() == ["active", "inactive"]


def test_infers_chembl_pchembl_as_higher_is_better_regression():
    df = pd.DataFrame(
        {
            "smi": ["CCO", "CCN"],
            "pchembl_value": [6.1, 8.2],
            "molecule_chembl_id": ["CHEMBL1", "CHEMBL2"],
        }
    )

    mapping = infer_activity_mapping(df)
    preview = build_compound_memory_preview(df, mapping)

    assert mapping.source_format == "chembl"
    assert mapping.activity_column == "pchembl_value"
    assert mapping.activity_semantics == "higher_is_better"
    assert preview[0]["smiles"] == "CCN"
    assert preview[0]["activity"]["score"] == 8.2


def test_compound_preview_allows_smiles_without_activity():
    df = pd.DataFrame({"smiles": ["CCO", "CCN"], "name": ["a", "b"]})

    mapping = infer_activity_mapping(df)
    preview = build_compound_memory_preview(df, mapping)

    assert mapping.activity_column is None
    assert preview == [{"smiles": "CCO"}, {"smiles": "CCN"}]


def test_normalize_activity_labels_handles_common_variants():
    labels = normalize_activity_labels(pd.Series(["Hit", "not active", "unknown"]))

    assert labels.tolist()[:2] == ["active", "inactive"]
    assert pd.isna(labels.iloc[2])


def test_potency_bounds_remain_visible_but_outside_exact_landscape():
    df = pd.DataFrame(
        {
            "standard_value": [10, 10, 10, 10, 10, 0.05, 10, 10, 0, None, 10, 10],
            "standard_units": ["nM"] * 5 + ["µM", None, "%", "nM", "nM", "nM", "nM"],
            "standard_relation": ["=", "<", "≤", ">", ">=", "=", "=", "=", "=", "=", "~", None],
            "standard_type": ["IC50"] * 12,
        },
        index=range(20, 32),
    )
    source = df.copy()
    mapping = infer_activity_mapping(df)
    result = normalized_measurements(df, mapping)
    assert result.index.equals(df.index)
    assert result.measurement_status.tolist() == [
        "exact",
        "censored",
        "censored",
        "censored",
        "censored",
        "exact",
        "missing",
        "excluded",
        "excluded",
        "missing",
        "excluded",
        "missing",
    ]
    assert result.normalized_relation.iloc[:6].tolist() == ["=", ">", ">=", "<", "<=", "="]
    assert result.normalized_value.iloc[:6].tolist() == pytest.approx([8] * 5 + [7.30103])
    assert result.normalized_value.iloc[6:].isna().all()
    scores, _, _ = activity_series_for_landscape(df, mapping)
    assert scores.dropna().index.tolist() == [20, 25]
    pd.testing.assert_frame_equal(df, source)


def test_pchembl_standard_relation_is_on_the_concentration_scale():
    df = pd.DataFrame(
        {
            "pchembl_value": [7.95, None, None],
            "standard_value": [10, 10, 20],
            "standard_relation": ["=", "<", "="],
            "standard_type": ["IC50", "IC50", "IC50"],
            "standard_units": ["nM", "nM", "nM"],
            "assay_chembl_id": ["A", "A", "A"],
        }
    )
    mapping = infer_activity_mapping(df)
    result = normalized_measurements(df, mapping)
    assert result.normalized_relation.tolist() == ["=", ">", "="]
    assert result.normalized_value.tolist() == pytest.approx([7.95, 8, 7.69897])
    scores, _, _ = activity_series_for_landscape(df, mapping)
    assert scores.dropna().index.tolist() == [0, 2]


def test_relation_on_pretransformed_pic50_keeps_its_direction():
    df = pd.DataFrame({"pIC50": [8, 9], "relation": ["<", "≥"]})
    mapping = infer_activity_mapping(df)
    result = normalized_measurements(df, mapping)
    assert result.normalized_relation.tolist() == ["<", ">="]
    assert result.normalized_value.tolist() == [8, 9]
    scores, _, _ = activity_series_for_landscape(df, mapping)
    assert scores.isna().all()


def test_declared_measurements_with_no_numeric_values_get_row_statuses():
    df = pd.DataFrame({"IC50_nM": [None, "invalid"]})
    result = normalized_measurements(df, infer_activity_mapping(df))
    assert result.measurement_status.tolist() == ["missing", "excluded"]
    assert result.normalized_value.isna().all()
    with_labels = df.assign(label=["active", "inactive"])
    assert infer_activity_mapping(with_labels).activity_kind == "classification"
