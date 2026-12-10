"""Read one verifiable source per import, across SQLite and frozen ChEMBL REST responses."""

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from cs_copilot.tools.databases.base import DatabaseError
from cs_copilot.tools.databases.chembl import ChemblToolkit
from cs_copilot.tools.databases.chembl_fetcher import RestChemblFetcher
from cs_copilot.tools.databases.types import QueryParams

RELEASE = "ChEMBL_37"
REST_ASSAY = {"assay_chembl_id": "ASSAY-A", "description": "reference", "assay_type": "B"}
REST_ACTIVITY = {
    "activity_id": 100,
    "assay_chembl_id": "ASSAY-A",
    "molecule_chembl_id": "CMP-A",
    "canonical_smiles": "CCO",
    "standard_type": "IC50",
    "standard_value": 10.0,
    "standard_relation": "<",
    "standard_units": "nM",
    "pchembl_value": None,
    "activity_comment": None,
    "data_validity_comment": None,
    "potential_duplicate": 0,
}


def sqlite_source(path):
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE version(name TEXT);
            INSERT INTO version VALUES ('ChEMBL_37');
            CREATE TABLE assays(assay_id INTEGER, chembl_id TEXT, description TEXT, assay_type TEXT, assay_organism TEXT, tid INTEGER);
            INSERT INTO assays VALUES (1, 'ASSAY-A', 'reference', 'B', NULL, NULL);
            CREATE TABLE target_dictionary(tid INTEGER, chembl_id TEXT, pref_name TEXT, target_type TEXT, organism TEXT, tax_id INTEGER, species_group_flag INTEGER);
            CREATE TABLE molecule_dictionary(molregno INTEGER, chembl_id TEXT);
            INSERT INTO molecule_dictionary VALUES (1, 'CMP-A');
            CREATE TABLE compound_structures(molregno INTEGER, canonical_smiles TEXT);
            INSERT INTO compound_structures VALUES (1, 'CCO');
            CREATE TABLE activities(activity_id INTEGER, assay_id INTEGER, molregno INTEGER, standard_type TEXT, standard_value REAL, standard_relation TEXT, standard_units TEXT, pchembl_value REAL, activity_comment TEXT, data_validity_comment TEXT, potential_duplicate INTEGER);
            INSERT INTO activities VALUES (100, 1, 1, 'IC50', 10, '<', 'nM', NULL, NULL, NULL, 0);
        """)


def rest_source(monkeypatch, activity=None):
    client = Mock()
    client.description = {
        "base_url": "https://example.test/",
        "methods": {"GET_status_api_dispatch_list": {"path": "/chembl/api/data/status/"}},
    }
    client.assay.filter.return_value = [REST_ASSAY]
    client.activity.filter.return_value.only.return_value = [activity or REST_ACTIVITY]
    response = Mock()
    response.json.return_value = {"chembl_db_version": RELEASE}
    request = Mock(return_value=response)
    monkeypatch.setattr("requests.get", request)
    return RestChemblFetcher(lambda: client, fresh=True), client, request


def run_import(toolkit, query="reference"):
    state = {}
    message = toolkit.fetch_compounds(
        query,
        assay_types=["B"],
        session_state=state,
        enable_retrieval_judge=False,
        enable_metadata_judge=False,
    )
    evidence = json.loads(Path(state["data_file_paths"]["evidence_path"]).read_text())
    origin = evidence["source_provenance"]
    rows = Path(origin["retrieved_rows_path"])
    assert origin["retrieved_rows_sha256"] == hashlib.sha256(rows.read_bytes()).hexdigest()
    return message, origin, pd.read_csv(rows)


def test_release_verified_reads_bypass_only_their_own_sdk_cache(monkeypatch):
    from chembl_webresource_client.query_set import QuerySet
    from requests_cache import CachedSession

    session = CachedSession(backend="memory")
    query = QuerySet(query=SimpleNamespace(model=None, session=session))
    # Exercise the installed SDK's QuerySet and cache with an offline data iterator.
    monkeypatch.setattr(
        QuerySet, "__iter__", lambda self: iter([self.query.session.settings.disabled])
    )
    monkeypatch.setattr(QuerySet, "__len__", lambda self: 1)
    assert RestChemblFetcher(lambda: None, fresh=True)._rows(query) == [True]
    assert RestChemblFetcher(lambda: None)._rows(query) == [False]


def test_chosen_sql_and_rest_release_preserve_the_same_original_observation(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "out"))
    path = tmp_path / "source.db"
    sqlite_source(path)
    monkeypatch.setenv("CHEMBL_SQLITE_PATH", str(path))
    sql = ChemblToolkit(backend="sqlite", source_policy="pinned", expected_release=RELEASE)
    fetcher, _, request = rest_source(monkeypatch)
    monkeypatch.setattr(ChemblToolkit, "_create_fetcher", lambda self, name: fetcher)
    rest = ChemblToolkit(backend="rest", source_policy="pinned", expected_release=RELEASE)
    _, sql_origin, sql_rows = run_import(sql)
    _, rest_origin, rest_rows = run_import(rest)
    for name, origin in (("sqlite", sql_origin), ("rest", rest_origin)):
        assert origin["source_release"] == RELEASE and origin["release_verified_before_and_after"]
        assert origin["requested_backend"] == origin["resolved_backend"] == name
        assert origin["source_policy"] == "pinned" and origin["assay_types"] == ["B"]
        assert origin["query"] == "reference" and origin["reported_units"] == ["nM"]
        assert origin["retrieval_excluded_rows"] == 0 and origin["retrieved_at"]
    fields = [
        "activity_id",
        "assay_chembl_id",
        "molecule_chembl_id",
        "standard_relation",
        "standard_value",
        "standard_units",
    ]
    pd.testing.assert_frame_equal(sql_rows[fields], rest_rows[fields])
    assert sql_rows["standard_relation"].tolist() == ["<"]
    assert request.call_count == 2
    assert request.call_args.args == ("https://example.test/chembl/api/data/status.json",)


def test_pinned_missing_database_never_creates_a_file_or_changes_source(tmp_path, monkeypatch):
    path = tmp_path / "missing.sqlite"
    monkeypatch.setenv("CHEMBL_SQLITE_PATH", str(path))
    monkeypatch.setenv("CHEMBL_BACKEND", "sqlite")
    monkeypatch.setenv("CHEMBL_SOURCE_POLICY", "pinned")
    monkeypatch.setenv("CHEMBL_EXPECTED_RELEASE", RELEASE)
    toolkit = ChemblToolkit()
    assert not toolkit.ping()
    with pytest.raises(DatabaseError, match="could not be verified"):
        toolkit.fetch_compounds("reference")
    assert not path.exists()


def test_release_mismatch_stops_before_data_queries(monkeypatch):
    fetcher, client, _ = rest_source(monkeypatch)
    monkeypatch.setattr(ChemblToolkit, "_create_fetcher", lambda self, backend: fetcher)
    toolkit = ChemblToolkit(backend="rest", expected_release="ChEMBL_36")
    with pytest.raises(DatabaseError, match="expected ChEMBL_36"):
        toolkit.fetch_compounds("reference")
    with pytest.raises(DatabaseError, match="fetch_compounds"):
        toolkit.query(QueryParams())
    client.assay.filter.assert_not_called()
    client.activity.filter.assert_not_called()


def test_explicit_fallback_discards_the_first_sources_partial_results(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_S3", "false")
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path / "out"))
    path = tmp_path / "source.db"
    sqlite_source(path)
    monkeypatch.setenv("CHEMBL_SQLITE_PATH", str(path))
    toolkit = ChemblToolkit(
        backend="sqlite", source_policy="allow-fallback", expected_release=RELEASE
    )
    original = toolkit._fetcher.fetch_assays
    visited = []

    def fail_on_second(keyword, organism, regex_pattern=None):
        visited.append(keyword)
        if keyword == "another":
            raise DatabaseError("source disconnected")
        return original(keyword, organism, regex_pattern)

    monkeypatch.setattr(toolkit._fetcher, "fetch_assays", fail_on_second)
    fetcher, client, _ = rest_source(monkeypatch, {**REST_ACTIVITY, "activity_id": 200})
    monkeypatch.setattr(toolkit, "_create_fetcher", lambda backend: fetcher)
    message, origin, rows = run_import(toolkit, "reference,another")
    assert visited == ["reference", "another"]
    assert client.assay.filter.call_count == 2
    assert origin["requested_backend"] == "sqlite" and origin["resolved_backend"] == "rest"
    assert [(a["backend"], a["outcome"]) for a in origin["attempts"]] == [
        ("sqlite", "discarded"),
        ("rest", "accepted"),
    ]
    assert rows["activity_id"].tolist() == [200] and "(fallback)" in message


def test_release_change_discards_results_before_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMSPACE_WORKSPACE", str(tmp_path))
    fetcher, _, _ = rest_source(monkeypatch)
    monkeypatch.setattr(fetcher, "source_release", Mock(side_effect=[RELEASE, "ChEMBL_38"]))
    monkeypatch.setattr(ChemblToolkit, "_create_fetcher", lambda self, backend: fetcher)
    toolkit = ChemblToolkit(backend="rest", source_policy="pinned", expected_release=RELEASE)
    with pytest.raises(DatabaseError, match="release changed"):
        toolkit.fetch_compounds("reference")
    assert not list(tmp_path.rglob("*.csv"))
