#!/usr/bin/env python
# coding: utf-8
"""
Strategy interfaces and implementations for ChEMBL data fetching.

Provides pluggable backends (REST API, MySQL) for the ChemblToolkit.
"""

import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urljoin

from .base import DatabaseError

logger = logging.getLogger(__name__)

# Bound how long a dead database host can stall toolkit start-up, where
# auto-detection checks the server before choosing it.
CONNECT_TIMEOUT_S = 5


class ChemblDataFetcher(ABC):
    """Abstract strategy interface for ChEMBL data backends."""

    @abstractmethod
    def fetch_assays(
        self,
        keyword: str,
        organism: Optional[str] = None,
        regex_pattern: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch assays matching keyword and optional organism filter.

        When *regex_pattern* is provided, it is used for case-insensitive
        regex matching against the assay description instead of plain
        substring matching on *keyword*.

        Returns list of assay dicts with at minimum:
        assay_chembl_id, description, assay_type, assay_organism.
        """

    @abstractmethod
    def fetch_activities(
        self,
        assay_ids: List[str],
        assay_type_codes: List[str],
        fields: List[str],
    ) -> List[Dict[str, Any]]:
        """Fetch activity records for given assay IDs with optional type filter.

        Returns list of activity dicts matching the requested fields.
        """

    def source_release(self) -> str | None:
        """Return the database's reported release, or None when it cannot be verified."""
        return None

    @abstractmethod
    def connect(self) -> None:
        """Establish and validate connection. Raises DatabaseError on failure."""

    @abstractmethod
    def ping(self) -> bool:
        """Test connectivity. Returns True if reachable."""

    @abstractmethod
    def close(self) -> None:
        """Release resources."""


class RestChemblFetcher(ChemblDataFetcher):
    """Fetches ChEMBL data via the REST API (chembl_webresource_client)."""

    TARGET_FIELDS = [
        "target_chembl_id",
        "pref_name",
        "target_type",
        "organism",
        "tax_id",
        "species_group_flag",
    ]

    def __init__(self, ensure_client_fn: Callable, *, fresh: bool = False):
        self._ensure_client = ensure_client_fn
        self._fresh = fresh

    def _rows(self, query) -> list:
        if self._fresh:
            from chembl_webresource_client.query_set import QuerySet
            from requests_cache import CachedSession

            # filter()/only() return an independent SDK QuerySet and session.
            # Older cached pages have no verified release and cannot serve a pin.
            if isinstance(query, QuerySet) and isinstance(query.query.session, CachedSession):
                with query.query.session.cache_disabled():
                    return list(query)
        return list(query)

    def fetch_assays(self, keyword, organism=None, regex_pattern=None):
        client = self._ensure_client()
        if regex_pattern is not None:
            filter_kwargs: Dict[str, Any] = {"description__iregex": regex_pattern}
        else:
            filter_kwargs: Dict[str, Any] = {"description__icontains": keyword}
        if organism:
            filter_kwargs["target_organism__icontains"] = organism
        assays = [
            self._normalize_assay_record(record)
            for record in self._rows(client.assay.filter(**filter_kwargs))
        ]
        return self._enrich_assays_with_target_metadata(client, assays)

    def _enrich_assays_with_target_metadata(
        self,
        client: Any,
        assays: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        target_ids = sorted(
            {
                str(assay.get("target_chembl_id")).strip()
                for assay in assays
                if assay.get("target_chembl_id")
            }
        )
        if not target_ids:
            return assays

        try:
            target_records = self._rows(
                client.target.filter(target_chembl_id__in=target_ids).only(self.TARGET_FIELDS)
            )
        except Exception as exc:
            if self._fresh:
                raise DatabaseError(
                    "ChEMBL target metadata could not be read from the verified source"
                ) from exc
            logger.warning("Could not enrich ChEMBL assays with target metadata: %s", exc)
            return assays

        target_lookup = {
            record.get("target_chembl_id"): record
            for record in target_records
            if record.get("target_chembl_id")
        }
        for assay in assays:
            target = target_lookup.get(assay.get("target_chembl_id")) or {}
            assay["target_pref_name"] = assay.get("target_pref_name") or target.get("pref_name")
            assay["target_type"] = assay.get("target_type") or target.get("target_type")
            assay["target_organism"] = assay.get("target_organism") or target.get("organism")
            assay["target_tax_id"] = assay.get("target_tax_id") or target.get("tax_id")
            assay["target_species_group_flag"] = assay.get(
                "target_species_group_flag"
            ) or target.get("species_group_flag")
        return assays

    @staticmethod
    def _normalize_assay_record(record: Dict[str, Any]) -> Dict[str, Any]:
        assay = dict(record)
        if "target_pref_name" not in assay and "pref_name" in assay:
            assay["target_pref_name"] = assay.get("pref_name")
        if "target_organism" not in assay and "organism" in assay:
            assay["target_organism"] = assay.get("organism")
        if "target_tax_id" not in assay and "tax_id" in assay:
            assay["target_tax_id"] = assay.get("tax_id")
        if "target_species_group_flag" not in assay and "species_group_flag" in assay:
            assay["target_species_group_flag"] = assay.get("species_group_flag")
        return assay

    def fetch_activities(self, assay_ids, assay_type_codes, fields):
        client = self._ensure_client()
        filter_kwargs: Dict[str, Any] = {"assay_chembl_id__in": assay_ids}
        if assay_type_codes:
            filter_kwargs["assay_type__in"] = assay_type_codes
        return self._rows(client.activity.filter(**filter_kwargs).only(fields))

    def source_release(self) -> str | None:
        import requests

        # The SDK builds this description from the same origin used for the
        # actual data. A custom client without a status route is unverifiable.
        description = getattr(self._ensure_client(), "description", None)
        if not isinstance(description, dict):
            return None
        route = description.get("methods", {}).get("GET_status_api_dispatch_list", {}).get("path")
        base = description.get("base_url")
        if not isinstance(route, str) or not isinstance(base, str):
            return None
        try:
            response = requests.get(
                urljoin(base, route.rstrip("/") + ".json"), timeout=CONNECT_TIMEOUT_S
            )
            response.raise_for_status()
            release = response.json().get("chembl_db_version")
        except (requests.RequestException, ValueError, AttributeError):
            return None
        return release.strip() if isinstance(release, str) and release.strip() else None

    def connect(self):
        client = self._ensure_client()
        list(client.target.filter(target_chembl_id="CHEMBL1").only(["target_chembl_id"])[:1])

    def ping(self):
        try:
            client = self._ensure_client()
            return client.status is not None
        except Exception:
            return False

    def close(self):
        pass  # REST client is stateless


class SqlChemblFetcher(ChemblDataFetcher):
    """Fetches ChEMBL data from a local SQL database via SQLAlchemy.

    Works with MySQL, PostgreSQL, and SQLite backends — the SQL queries
    use only ANSI-standard syntax.  Use the ``from_mysql_env``,
    ``from_postgres_env``, or ``from_sqlite`` classmethods to create an
    instance from environment configuration.
    """

    def __init__(self, engine, backend_label: str = "SQL"):
        self._engine = engine
        self._backend_label = backend_label

    @staticmethod
    def _build_connection_url(
        drivername: str,
        host: str,
        port: str,
        user: str,
        password: str,
        database: str,
    ):
        """Build a SQLAlchemy URL while preserving special characters in credentials."""
        from sqlalchemy.engine import URL

        return URL.create(
            drivername=drivername,
            username=user,
            password=password,
            host=host,
            port=int(port),
            database=database,
        )

    @classmethod
    def from_mysql_env(cls) -> "SqlChemblFetcher":
        """Create from CHEMBL_MYSQL_* environment variables."""
        try:
            import pymysql  # noqa: F401
        except ImportError:
            raise ImportError(
                "pymysql is required for MySQL backend. Install project dependencies with: uv sync"
            ) from None

        from sqlalchemy import create_engine

        host = os.getenv("CHEMBL_MYSQL_HOST", "localhost")
        port = os.getenv("CHEMBL_MYSQL_PORT", "3306")
        user = os.getenv("CHEMBL_MYSQL_USER", "root")
        password = os.getenv("CHEMBL_MYSQL_PASSWORD", "")
        database = os.getenv("CHEMBL_MYSQL_DATABASE", "chembl_35")

        url = cls._build_connection_url(
            drivername="mysql+pymysql",
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
        )
        engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            connect_args={"connect_timeout": CONNECT_TIMEOUT_S},
        )
        logger.info(f"Created MySQL engine for ChEMBL: {host}:{port}/{database}")
        return cls(engine, backend_label="MySQL")

    @classmethod
    def from_env(cls) -> "SqlChemblFetcher":
        """Backward-compatible alias for :meth:`from_mysql_env`."""
        return cls.from_mysql_env()

    @classmethod
    def from_postgres_env(cls) -> "SqlChemblFetcher":
        """Create from CHEMBL_PG_* environment variables."""
        try:
            import psycopg2  # noqa: F401
        except ImportError:
            raise ImportError(
                "psycopg2 is required for PostgreSQL backend. "
                "Install it with: uv sync --extra postgresql"
            ) from None

        from sqlalchemy import create_engine

        host = os.getenv("CHEMBL_PG_HOST", "localhost")
        port = os.getenv("CHEMBL_PG_PORT", "5432")
        user = os.getenv("CHEMBL_PG_USER", "chembl")
        password = os.getenv("CHEMBL_PG_PASSWORD", "")
        database = os.getenv("CHEMBL_PG_DATABASE", "chembl_36")

        url = cls._build_connection_url(
            drivername="postgresql+psycopg2",
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
        )
        engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            connect_args={"connect_timeout": CONNECT_TIMEOUT_S},
        )
        logger.info(f"Created PostgreSQL engine for ChEMBL: {host}:{port}/{database}")
        return cls(engine, backend_label="PostgreSQL")

    @classmethod
    def from_sqlite(cls, path: Optional[str] = None) -> "SqlChemblFetcher":
        """Create from a SQLite file path or CHEMBL_SQLITE_PATH env var."""
        from sqlalchemy import create_engine

        db_path = path or os.getenv("CHEMBL_SQLITE_PATH")
        if not db_path:
            raise ValueError("SQLite path required. Pass path= or set CHEMBL_SQLITE_PATH env var.")

        url = f"sqlite:///{db_path}"
        engine = create_engine(url)
        logger.info(f"Created SQLite engine for ChEMBL: {db_path}")
        return cls(engine, backend_label="SQLite")

    def _regex_where(self, column: str, pattern: str) -> tuple[str, Dict[str, Any]]:
        """Return a SQL WHERE fragment and params for case-insensitive regex."""
        if self._backend_label == "MySQL":
            return f"{column} REGEXP :regex_pattern", {"regex_pattern": pattern}
        elif self._backend_label == "PostgreSQL":
            return f"{column} ~* :regex_pattern", {"regex_pattern": pattern}
        else:  # SQLite or unknown
            return f"regexp(:regex_pattern, {column})", {"regex_pattern": pattern}

    @staticmethod
    def _ensure_sqlite_regexp(conn) -> None:
        """Register a Python-based REGEXP function on a raw SQLite connection."""
        import re as _re

        raw = conn.connection.dbapi_connection
        raw.create_function(
            "regexp",
            2,
            lambda pat, val: bool(_re.search(pat, val or "", _re.IGNORECASE)),
        )

    def fetch_assays(self, keyword, organism=None, regex_pattern=None):
        from sqlalchemy import text

        params: Dict[str, Any] = {}

        if regex_pattern is not None:
            where_clause, params = self._regex_where("a.description", regex_pattern)
        else:
            where_clause = "a.description LIKE :keyword_pattern"
            params["keyword_pattern"] = f"%{keyword}%"

        sql = f"""
            SELECT
                a.chembl_id AS assay_chembl_id,
                a.description,
                a.assay_type,
                a.assay_organism,
                td.chembl_id AS target_chembl_id,
                td.pref_name AS target_pref_name,
                td.target_type,
                td.organism AS target_organism,
                td.tax_id AS target_tax_id,
                td.species_group_flag AS target_species_group_flag
            FROM assays a
            LEFT JOIN target_dictionary td ON a.tid = td.tid
            WHERE {where_clause}
        """

        if organism:
            sql += " AND td.organism LIKE :organism_pattern"
            params["organism_pattern"] = f"%{organism}%"

        with self._connect() as conn:
            if self._backend_label == "SQLite" and regex_pattern is not None:
                self._ensure_sqlite_regexp(conn)
            result = conn.execute(text(sql), params)
            return [dict(row._mapping) for row in result]

    def fetch_activities(self, assay_ids, assay_type_codes, fields):
        from sqlalchemy import text

        if not assay_ids:
            return []

        # Build parameterized IN clause
        aid_placeholders = ", ".join([f":aid_{i}" for i in range(len(assay_ids))])
        params: Dict[str, Any] = {f"aid_{i}": aid for i, aid in enumerate(assay_ids)}

        sql = f"""
            SELECT
                act.activity_id,
                ass.chembl_id AS assay_chembl_id,
                md.chembl_id AS molecule_chembl_id,
                cs.canonical_smiles,
                act.standard_type,
                act.standard_value,
                act.standard_relation,
                act.standard_units,
                act.pchembl_value,
                act.activity_comment,
                act.data_validity_comment,
                act.potential_duplicate
            FROM activities act
            JOIN assays ass ON act.assay_id = ass.assay_id
            JOIN molecule_dictionary md ON act.molregno = md.molregno
            LEFT JOIN compound_structures cs ON md.molregno = cs.molregno
            WHERE ass.chembl_id IN ({aid_placeholders})
        """

        if assay_type_codes:
            type_placeholders = ", ".join([f":at_{i}" for i in range(len(assay_type_codes))])
            sql += f" AND ass.assay_type IN ({type_placeholders})"
            params.update({f"at_{i}": code for i, code in enumerate(assay_type_codes)})

        with self._connect() as conn:
            result = conn.execute(text(sql), params)
            return [dict(row._mapping) for row in result]

    def _connect(self):
        """Open a connection, explaining a server that cannot be reached."""
        from sqlalchemy.exc import DBAPIError

        try:
            return self._engine.connect()
        except DBAPIError as e:
            reason = str(e).splitlines()[0]
            # The backend is chosen once per session, so retrieval does not
            # switch to the REST API here: one dataset would then mix two
            # ChEMBL releases.
            raise DatabaseError(
                f"The ChEMBL {self._backend_label} database could not be reached: {reason}. "
                "Fix its connection settings, or remove them to use the ChEMBL REST API, "
                "then start a new session."
            ) from e

    def _sqlite_file_missing(self) -> bool:
        if self._backend_label == "SQLite":
            filename = self._engine.url.database
            if isinstance(filename, str) and filename not in ("", ":memory:"):
                return not Path(filename).is_file()
        return False

    def source_release(self) -> str | None:
        from sqlalchemy import text
        from sqlalchemy.exc import SQLAlchemyError

        if self._sqlite_file_missing():
            return None
        try:
            with self._engine.connect() as conn:
                release = conn.execute(text("SELECT name FROM version")).scalar_one()
        except SQLAlchemyError:
            return None
        return release.strip() if isinstance(release, str) and release.strip() else None

    def connect(self):
        if self._sqlite_file_missing():
            raise DatabaseError("The configured ChEMBL SQLite file does not exist")
        try:
            with self._engine.connect() as conn:
                from sqlalchemy import text

                conn.execute(text("SELECT 1"))
            logger.info(f"Connected to ChEMBL {self._backend_label} database successfully")
        except Exception as e:
            raise DatabaseError(f"ChEMBL {self._backend_label} connection failed: {e}") from e

    def ping(self):
        try:
            self.connect()
            return True
        except Exception:
            return False

    def close(self):
        self._engine.dispose()
