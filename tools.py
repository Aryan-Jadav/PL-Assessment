"""Tools used by the portfolio agent.

Two tools are exposed:

* ``SQLQueryTool`` - validate and run a read-only SQLite query.
* ``ExposureCalculatorTool`` - calculate equity-only sector exposures for a
  portfolio, using each holding's ``current_weight`` (with a market-value
  fallback if weights are missing).
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from textwrap import dedent
from typing import Any, Sequence

from database import DatabaseError, PortfolioDatabase

LOGGER = logging.getLogger(__name__)

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|ATTACH|DETACH|"
    r"PRAGMA|VACUUM|REINDEX|GRANT|REVOKE|EXEC|EXECUTE)\b"
    r"|\bREPLACE\s+INTO\b",
    re.IGNORECASE,
)
_SELECT_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_LIMIT_CLAUSE = re.compile(r"\bLIMIT\b", re.IGNORECASE)


class ToolError(RuntimeError):
    """A tool could not complete the request."""


@dataclass
class ToolResponse:
    """Uniform result returned by every tool."""

    tool: str
    answer: str
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# SQL tool
# ----------------------------------------------------------------------
class SQLQueryTool:
    """Run a validated, read-only SQL query against the portfolio database."""

    def __init__(self, db: PortfolioDatabase, max_rows: int = 200) -> None:
        self.db = db
        self.max_rows = max(1, int(max_rows))

    def run(self, sql: str, params: Sequence[Any] | None = None) -> ToolResponse:
        try:
            safe_sql = validate_read_only_sql(sql)
            limited_sql = _add_limit(safe_sql, self.max_rows)
            columns, rows = self.db.execute(limited_sql, params)
        except (ToolError, DatabaseError) as exc:
            raise ToolError(str(exc)) from exc

        return ToolResponse(
            tool="sql_query",
            answer=format_result(columns, rows),
            sql=limited_sql,
            columns=columns,
            rows=rows,
            data={"row_count": len(rows)},
        )


def validate_read_only_sql(sql: str) -> str:
    """Reject anything that is not a single read-only SELECT statement."""
    if not sql or not sql.strip():
        raise ToolError("The generated SQL query is empty.")

    cleaned = sql.strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    if ";" in cleaned:
        raise ToolError("Only one SQL statement is allowed per query.")
    if "--" in cleaned or "/*" in cleaned:
        raise ToolError("SQL comments are not allowed.")
    if not _SELECT_START.match(cleaned):
        raise ToolError("Only read-only SELECT queries are allowed.")
    if _FORBIDDEN_SQL.search(cleaned):
        raise ToolError("The query contains a disallowed SQL keyword.")

    return cleaned


def _add_limit(sql: str, max_rows: int) -> str:
    """Add an outer LIMIT when the query does not already have one."""
    if _LIMIT_CLAUSE.search(sql):
        return sql
    return f"{sql} LIMIT {int(max_rows)}"


def format_result(columns: list[str], rows: list[list[Any]]) -> str:
    """Render a query result as a short human-readable answer."""
    if not rows:
        return "No results found."
    if len(rows) == 1 and len(columns) == 1:
        return _format_value(rows[0][0])
    if len(columns) == 1:
        return "\n".join(_format_value(row[0]) for row in rows if row)
    return _format_table(columns, rows)


def _format_table(columns: list[str], rows: list[list[Any]], max_display_rows: int = 30) -> str:
    display_rows = rows[:max_display_rows]
    string_rows = [[_format_value(value) for value in row] for row in display_rows]
    widths = []
    for index, column in enumerate(columns):
        cell_widths = [len(row[index]) for row in string_rows if index < len(row)]
        widths.append(min(40, max([len(str(column))] + cell_widths)))

    def pad(value: str, width: int) -> str:
        return value[:width].ljust(width)

    header = " | ".join(pad(str(column), widths[index]) for index, column in enumerate(columns))
    separator = "-+-".join("-" * width for width in widths)
    lines = [header, separator]
    for row in string_rows:
        lines.append(" | ".join(pad(row[index], widths[index]) for index in range(len(columns))))

    if len(rows) > max_display_rows:
        lines.append(f"... ({len(rows) - max_display_rows} more rows)")
    return "\n".join(lines)


def _format_value(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value)):,}"
        return f"{value:,.2f}"
    return str(value)


# ----------------------------------------------------------------------
# Exposure calculator
# ----------------------------------------------------------------------
class ExposureCalculatorTool:
    """Calculate equity sector exposures for a single portfolio.

    The exposure of each sector is the sum of ``current_weight`` for equity
    holdings in that sector, normalised to the portfolio's equity sleeve so the
    percentages add up to 100%. Bond holdings are deliberately excluded.
    """

    def __init__(self, db: PortfolioDatabase) -> None:
        self.db = db

    def calculate(self, portfolio_name: str) -> ToolResponse:
        portfolio = self.db.find_portfolio(portfolio_name)
        if portfolio is None:
            available = ", ".join(
                str(item["portfolio_name"]) for item in self.db.fetch_portfolios()
            )
            raise ToolError(
                f"Portfolio '{portfolio_name}' was not found. Available portfolios: {available}"
            )

        portfolio_id = int(portfolio["portfolio_id"])
        resolved_name = str(portfolio["portfolio_name"])

        equity_sql = """
            SELECT sec.sector_name,
                   SUM(COALESCE(h.current_weight, 0.0)) AS equity_weight,
                   COUNT(*) AS holding_count
            FROM holdings h
            JOIN securities s ON s.security_id = h.security_id
            JOIN sectors sec ON sec.sector_id = s.sector_id
            WHERE h.portfolio_id = ?
              AND s.asset_type = 'Stock'
            GROUP BY sec.sector_name
            ORDER BY equity_weight DESC
        """
        _, rows = self.db.execute(equity_sql, (portfolio_id,))
        basis = "current_weight"

        equity_total = sum(float(row[1] or 0.0) for row in rows)
        if not rows:
            raise ToolError(
                f"Portfolio '{resolved_name}' has no equity holdings, so a sector exposure "
                "cannot be calculated."
            )

        if equity_total <= 0:
            # Defensive fallback for datasets where current_weight is missing.
            LOGGER.info("No usable current_weight for %s; using market value", resolved_name)
            equity_sql = """
                SELECT sec.sector_name,
                       SUM(h.quantity * s.current_price) AS market_value,
                       COUNT(*) AS holding_count
                FROM holdings h
                JOIN securities s ON s.security_id = h.security_id
                JOIN sectors sec ON sec.sector_id = s.sector_id
                WHERE h.portfolio_id = ?
                  AND s.asset_type = 'Stock'
                GROUP BY sec.sector_name
                ORDER BY market_value DESC
            """
            _, rows = self.db.execute(equity_sql, (portfolio_id,))
            basis = "market_value"
            equity_total = sum(float(row[1] or 0.0) for row in rows)
            if equity_total <= 0:
                raise ToolError(f"Portfolio '{resolved_name}' has no usable equity value.")

        if basis == "current_weight":
            _, asset_type_rows = self.db.execute(
                """
                SELECT s.asset_type, COALESCE(SUM(h.current_weight), 0.0) AS total_weight
                FROM holdings h
                JOIN securities s ON s.security_id = h.security_id
                WHERE h.portfolio_id = ?
                GROUP BY s.asset_type
                """,
                (portfolio_id,),
            )
            totals_by_type = {
                str(row[0]): float(row[1] or 0.0) for row in asset_type_rows
            }
            total_portfolio = sum(totals_by_type.values())
        else:
            _, asset_type_rows = self.db.execute(
                """
                SELECT s.asset_type, COALESCE(SUM(h.quantity * s.current_price), 0.0)
                    AS total_value
                FROM holdings h
                JOIN securities s ON s.security_id = h.security_id
                WHERE h.portfolio_id = ?
                GROUP BY s.asset_type
                """,
                (portfolio_id,),
            )
            totals_by_type = {
                str(row[0]): float(row[1] or 0.0) for row in asset_type_rows
            }
            total_portfolio = sum(totals_by_type.values())

        exposures: dict[str, float] = {}
        raw_portfolio_weights: dict[str, float] = {}
        holding_count = 0
        for row in rows:
            sector = str(row[0])
            weight = float(row[1] or 0.0)
            count = int(row[2] or 0)
            exposures[sector] = round(weight / equity_total * 100.0, 2)
            if total_portfolio > 0:
                raw_portfolio_weights[sector] = round(
                    weight / total_portfolio * 100.0, 2
                )
            holding_count += count

        # Present sectors in descending order of exposure.
        exposures = dict(sorted(exposures.items(), key=lambda item: item[1], reverse=True))
        raw_portfolio_weights = dict(
            sorted(raw_portfolio_weights.items(), key=lambda item: item[1], reverse=True)
        )

        answer_lines = [
            f"Sector exposures for {resolved_name} "
            f"({'equities only' if basis == 'current_weight' else 'market value, equities only'}, "
            "normalized to 100%):"
        ]
        answer_lines.extend(f"  {sector}: {value:.2f}%" for sector, value in exposures.items())
        if total_portfolio > 0:
            bond_pct = totals_by_type.get("Bond", 0.0) / total_portfolio * 100.0
            equity_pct = equity_total / total_portfolio * 100.0
        else:
            bond_pct = 0.0
            equity_pct = 100.0

        if bond_pct > 0:
            answer_lines.append(
                f"Bond holdings excluded: {bond_pct:.2f}% of the portfolio."
            )
        else:
            answer_lines.append("Bond holdings excluded: none.")

        return ToolResponse(
            tool="exposure_calculator",
            answer="\n".join(answer_lines),
            sql=dedent(equity_sql).strip(),
            columns=["sector_name", "exposure_pct"],
            rows=[[sector, value] for sector, value in exposures.items()],
            data={
                "portfolio_id": portfolio_id,
                "portfolio_name": resolved_name,
                "exposures": exposures,
                "raw_portfolio_weights": raw_portfolio_weights,
                "equity_weight_pct": round(equity_pct, 2),
                "bond_weight_pct": round(bond_pct, 2),
                "basis": basis,
                "sector_count": len(exposures),
                "holding_count": holding_count,
            },
        )
