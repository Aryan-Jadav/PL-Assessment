"""SQLite database bootstrap and query helpers for the portfolio analytics agent.

The database is built from ``database_schema.sql`` and the CSV files in ``data/``.
By default everything lives in memory, so the agent has no setup step beyond
installing the (optional) LLM dependencies.
"""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_SCHEMA_PATH = BASE_DIR / "database_schema.sql"

# Words that do not help distinguish one portfolio name from another.
_NAME_STOPWORDS = {
    "a",
    "an",
    "and",
    "for",
    "fund",
    "in",
    "of",
    "portfolio",
    "the",
    "to",
}


class DatabaseError(RuntimeError):
    """Raised when the database cannot be initialised or queried."""


class PortfolioDatabase:
    """Small wrapper around an SQLite connection holding the sample data.

    Parameters
    ----------
    db_path:
        ``":memory:"`` (default) for an ephemeral database, or a file path.
        Existing files are reused when they already contain data.
    data_dir / schema_path:
        Overrides used mainly by tests or alternate datasets.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        data_dir: str | Path = DEFAULT_DATA_DIR,
        schema_path: str | Path = DEFAULT_SCHEMA_PATH,
    ) -> None:
        self.db_path = str(db_path)
        self.data_dir = Path(data_dir)
        self.schema_path = Path(schema_path)
        self.schema_text = ""
        self.conn: sqlite3.Connection | None = None
        self._portfolios_cache: list[dict[str, Any]] | None = None

        try:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON")
            self._initialise()
            # Defence in depth: the agent only ever needs to read. This blocks
            # accidental writes even if a generated SQL statement slips through.
            self.conn.execute("PRAGMA query_only = ON")
        except (OSError, sqlite3.Error, DatabaseError) as exc:
            if self.conn is not None:
                self.conn.close()
                self.conn = None
            if isinstance(exc, DatabaseError):
                raise
            raise DatabaseError(f"Could not initialise the portfolio database: {exc}") from exc

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _initialise(self) -> None:
        if not self.schema_path.exists():
            raise DatabaseError(f"Schema file not found: {self.schema_path}")
        if not self.data_dir.exists():
            raise DatabaseError(f"Data directory not found: {self.data_dir}")

        self.schema_text = self.schema_path.read_text(encoding="utf-8")
        assert self.conn is not None
        try:
            self.conn.executescript(self.schema_text)
            self.conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not create the database schema: {exc}") from exc

        # A pre-existing file database is treated as already loaded. This lets
        # users point the agent at a persistent database without duplicating rows.
        if self._table_is_empty("portfolios"):
            self._load_csv_files()
        else:
            LOGGER.info("Using existing data in %s", self.db_path)

    def _table_is_empty(self, table: str) -> bool:
        assert self.conn is not None
        try:
            row = self.conn.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()
            return row is None or int(row[0]) == 0
        except sqlite3.Error:
            return True

    def _load_csv_files(self) -> None:
        assert self.conn is not None
        table_names = {
            str(row[0])
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        # Load in the order tables are declared in the schema so foreign keys
        # (for example historical_prices -> securities) are satisfied.
        declared_tables = re.findall(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
            self.schema_text,
            flags=re.IGNORECASE,
        )
        csv_by_table = {path.stem: path for path in self.data_dir.glob("*.csv")}
        ordered_tables = [
            table for table in declared_tables if table in csv_by_table and table in table_names
        ]
        extra_tables = sorted(
            table
            for table in csv_by_table
            if table not in ordered_tables and table in table_names
        )

        for table in ordered_tables + extra_tables:
            self._load_table(table, csv_by_table[table])

        unknown = sorted(set(csv_by_table) - set(table_names))
        for table in unknown:
            LOGGER.warning("Skipping %s: no matching table in schema", csv_by_table[table].name)

    def _load_table(self, table: str, csv_path: Path) -> None:
        assert self.conn is not None
        table_info = self.conn.execute(
            f"PRAGMA table_info({_quote_identifier(table)})"
        ).fetchall()
        column_types = {str(row[1]): str(row[2] or "TEXT") for row in table_info}

        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = [name for name in (reader.fieldnames or []) if name in column_types]
                if not fields:
                    LOGGER.warning("Skipping %s: no matching columns", csv_path.name)
                    return

                rows: list[list[Any]] = []
                for record in reader:
                    rows.append(
                        [_coerce_value(record.get(name), column_types[name]) for name in fields]
                    )
        except (OSError, csv.Error) as exc:
            raise DatabaseError(f"Could not read {csv_path.name}: {exc}") from exc

        if not rows:
            return

        columns_sql = ", ".join(_quote_identifier(name) for name in fields)
        placeholders = ", ".join("?" for _ in fields)
        try:
            self.conn.executemany(
                f"INSERT OR REPLACE INTO {_quote_identifier(table)} ({columns_sql}) "
                f"VALUES ({placeholders})",
                rows,
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not load {csv_path.name} into {table}: {exc}") from exc

        LOGGER.debug("Loaded %d rows into %s", len(rows), table)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def execute(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
    ) -> tuple[list[str], list[list[Any]]]:
        """Execute a read-only query and return ``(columns, rows)``."""
        if self.conn is None:
            raise DatabaseError("Database connection is closed.")
        try:
            cursor = self.conn.execute(sql, tuple(params or ()))
            rows = [list(row) for row in cursor.fetchall()]
            columns = [description[0] for description in cursor.description] if cursor.description else []
            return columns, rows
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQL execution failed: {exc}") from exc

    def fetch_portfolios(self) -> list[dict[str, Any]]:
        """Return portfolio metadata, cached for repeated lookups."""
        if self._portfolios_cache is not None:
            return self._portfolios_cache
        columns, rows = self.execute(
            "SELECT portfolio_id, portfolio_name, status, target_risk_level "
            "FROM portfolios ORDER BY portfolio_id"
        )
        self._portfolios_cache = [dict(zip(columns, row)) for row in rows]
        return self._portfolios_cache

    def find_portfolio(self, hint: str) -> dict[str, Any] | None:
        """Resolve a user-supplied portfolio name.

        Handles exact matches, partial names, and fuzzy names such as
        ``"international equity"`` for ``"International Equity Fund"``.
        """
        if not hint or not str(hint).strip():
            return None

        portfolios = self.fetch_portfolios()
        raw_hint = str(hint).strip()
        normalized_hint = _normalise_name(raw_hint)

        # 1. Exact match (case-insensitive).
        for portfolio in portfolios:
            if str(portfolio["portfolio_name"]).lower() == raw_hint.lower():
                return portfolio

        # 2. Normalised exact match.
        for portfolio in portfolios:
            if _normalise_name(str(portfolio["portfolio_name"])) == normalized_hint:
                return portfolio

        # 3. One name contains the other, e.g. "Growth Equity" / "Growth Equity Fund".
        for portfolio in portfolios:
            name = str(portfolio["portfolio_name"])
            if normalized_hint and (
                normalized_hint in _normalise_name(name) or _normalise_name(name) in normalized_hint
            ):
                return portfolio

        # 4. Fuzzy token coverage. A short hint such as "international equity"
        #    should still match "International Equity Fund".
        best: tuple[float, dict[str, Any] | None] = (0.0, None)
        hint_tokens = _name_tokens(raw_hint)
        if hint_tokens:
            for portfolio in portfolios:
                name_tokens = _name_tokens(str(portfolio["portfolio_name"]))
                if not name_tokens:
                    continue
                coverage = len(name_tokens & hint_tokens) / len(name_tokens)
                if coverage > best[0]:
                    best = (coverage, portfolio)
        if best[1] is not None and best[0] >= 0.6:
            return best[1]

        return None

    def find_portfolio_in_text(self, text: str) -> dict[str, Any] | None:
        """Find the portfolio mentioned inside a longer natural-language question."""
        if not text:
            return None

        normalized_text = _normalise_name(text)
        text_tokens = _name_tokens(text)
        best: tuple[float, dict[str, Any] | None] = (0.0, None)

        for portfolio in self.fetch_portfolios():
            name = str(portfolio["portfolio_name"])
            normalized_name = _normalise_name(name)
            name_tokens = _name_tokens(name)

            if normalized_name and normalized_name in normalized_text:
                return portfolio

            # Also try the name without generic words ("fund", "portfolio").
            alias = " ".join(
                token
                for token in _normalise_name(name).split()
                if token not in _NAME_STOPWORDS
            )
            if alias and alias in normalized_text:
                return portfolio

            if not name_tokens:
                continue
            coverage = len(name_tokens & text_tokens) / len(name_tokens)
            if coverage > best[0]:
                best = (coverage, portfolio)

        return best[1] if best[1] is not None and best[0] >= 0.75 else None

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "PortfolioDatabase":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _coerce_value(raw: str | None, column_type: str) -> Any:
    if raw is None:
        return None
    value = raw.strip()
    if value == "" or value.lower() in {"null", "none", "nan"}:
        return None

    type_name = column_type.upper()
    try:
        if "INT" in type_name:
            return int(float(value))
        if any(token in type_name for token in ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "DECIMAL")):
            return float(value)
    except ValueError:
        LOGGER.warning("Could not coerce %r to %s; storing as text", raw, column_type)
    return value


def _normalise_name(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _name_tokens(value: str) -> set[str]:
    return {token for token in _normalise_name(value).split() if token not in _NAME_STOPWORDS}
