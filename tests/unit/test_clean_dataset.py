#!/usr/bin/env python
# coding: utf-8
"""Tests for clean molecular dataset artifact preparation."""

import pandas as pd
import pytest

from cs_copilot.storage import S3
from cs_copilot.storage import client as storage_client
from cs_copilot.tools.chemistry.clean_dataset import prepare_clean_dataset


def test_prepare_clean_dataset_merges_stereo_duplicates_and_writes_artifacts(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(storage_client, "LOCAL_STORAGE_ROOT", tmp_path / "data")
    old_prefix = S3.current_prefix()
    S3.set_session_prefix("unit-clean-dataset")

    try:
        df = pd.DataFrame(
            {
                "compound_id": ["cmp_a", "cmp_b", "cmp_c", "bad"],
                "canonical_smiles": [
                    "F[C@H](Cl)Br",
                    "F[C@@H](Cl)Br",
                    "CCO",
                    "not-a-smiles",
                ],
                "IC50_nM": [10.0, 100.0, 50.0, 5.0],
                "assay_chembl_id": ["assay_1", "assay_2", "assay_3", "assay_4"],
            }
        )

        result = prepare_clean_dataset(
            df,
            source_name="stereo_test",
            smiles_column="canonical_smiles",
        )

        clean = result.clean_df
        assert clean.shape[0] == 2
        assert "morgan_fingerprint" not in clean.columns
        assert result.standardization_summary["invalid_smiles_rows"] == 1
        assert result.standardization_summary["duplicate_rows_after_standardization"] == 1
        assert result.standardization_summary["raw_smiles_collapse_groups"] == 1
        assert "/01_chemical_space/datasets/clean/" in result.clean_dataset_path
        assert "/01_chemical_space/descriptors/" in result.descriptor_parquet_path
        assert "/01_chemical_space/standardization/" in result.standardization_report_path

        merged = clean.loc[clean["compound_ids"] == "cmp_a|cmp_b"].iloc[0]
        assert pd.isna(merged["activity_final"])
        assert merged["activity_summary_status"] == "multiple_measurement_contexts"
        assert merged["activity_exact_n"] == 2
        assert merged["activity_n"] == 0
        assert merged["assay_chembl_ids"] == "assay_1|assay_2"

        clean_from_disk = pd.read_csv(result.clean_dataset_path)
        assert "morgan_fingerprint" not in clean_from_disk.columns
        assert "activity_final" in clean_from_disk.columns

        descriptor_df = pd.read_parquet(result.descriptor_parquet_path)
        assert "morgan_fingerprint" in descriptor_df.columns
        assert "activity_final" in descriptor_df.columns
        assert descriptor_df.shape[0] == clean.shape[0]

        with open(result.standardization_report_path) as report_handle:
            report = report_handle.read()
        assert "Raw SMILES Collapse Examples" in report
        assert "Descriptor Parquet" in report
    finally:
        S3.set_session_prefix(old_prefix)


def test_prepare_clean_dataset_exports_qualified_observations_and_comparable_counts(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(storage_client, "LOCAL_STORAGE_ROOT", tmp_path)
    df = pd.DataFrame(
        {
            "smiles": ["CCO"] * 6 + ["CCC"] * 2,
            "compound_id": ["ID-A"] * 6 + ["ID-C"] * 2,
            "batch_id": ["one"] * 8,
            "assay_id": ["experiment"] * 8,
            "endpoint": ["IC50"] * 7 + ["Ki"],
            "observation_id": [f"obs-{i}" for i in range(8)],
            "value": [10, 0.1, 10, 40, 10, 30, 10, 10],
            "unit": ["nM", "µM", "nM", "nM", None, "nM", "nM", "nM"],
            "relation": ["=", "=", "<", ">=", "=", "~", "=", "="],
        }
    )
    with S3.scoped_session_prefix("unit-observations"):
        result = prepare_clean_dataset(df, source_name="qualified")
    clean = result.clean_df.set_index("compound_ids")
    a = clean.loc["ID-A"]
    assert a["activity_final"] == pytest.approx(7.5)
    assert a["activity_n"] == 2
    assert [a[f"activity_{s}_n"] for s in ("exact", "censored", "missing", "excluded")] == [
        2,
        2,
        1,
        1,
    ]
    assert clean.loc["ID-C", "activity_summary_status"] == "multiple_measurement_contexts"
    assert pd.isna(clean.loc["ID-C", "activity_final"])
    contributing = pd.read_csv(next(tmp_path.rglob("*_contributing.csv"))).set_index(
        "observation_id"
    )
    bound = contributing.loc["obs-2"]
    assert bound["relation"] == "<"
    assert bound["value"] == 10
    assert bound["unit"] == "nM"
    assert bound["normalized_relation"] == ">"
    assert bound["normalized_value"] == 8
    assert bound["measurement_status"] == "censored"
    assert result.standardization_summary["measurement_counts"] == {
        "exact": 4,
        "censored": 2,
        "missing": 1,
        "excluded": 1,
    }
