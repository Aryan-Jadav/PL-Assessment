"""Evaluate the portfolio agent against ``ground_truth_dataset.json``.

For text-to-SQL questions the evaluator executes the ground-truth SQL and
compares the agent's structured rows with the expected result. For exposure
questions it independently calculates the expected equity-only sector
exposures from the database and compares them to the agent's answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from agent import PortfolioAgent
from database import PortfolioDatabase

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_GROUND_TRUTH = BASE_DIR / "ground_truth_dataset.json"


# ----------------------------------------------------------------------
# Comparison helpers
# ----------------------------------------------------------------------
def _normalise_column(name: Any) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    # Treat common aliases as the same column when comparing projections.
    text = re.sub(r"\btechnology\b", "tech", text)
    text = re.sub(r"\baverage\b", "avg", text)
    text = re.sub(r"\bpercent(?:age)?\b", "pct", text)
    return text


def _to_comparable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        try:
            return float(text)
        except ValueError:
            return text
    return text.lower()


def _cell_equal(left: Any, right: Any) -> bool:
    left_value = _to_comparable(left)
    right_value = _to_comparable(right)
    if left_value is None or right_value is None:
        return left_value is None and right_value is None
    if isinstance(left_value, float) and isinstance(right_value, float):
        return math.isclose(left_value, right_value, rel_tol=1e-9, abs_tol=0.02)
    return str(left_value) == str(right_value)


def _rows_match(
    expected_rows: list[list[Any]],
    actual_rows: list[list[Any]],
    expected_indices: Sequence[int],
    actual_indices: Sequence[int],
) -> bool:
    if len(expected_rows) != len(actual_rows):
        return False

    used = [False] * len(actual_rows)
    for expected_row in expected_rows:
        for actual_index, actual_row in enumerate(actual_rows):
            if used[actual_index]:
                continue
            if all(
                _cell_equal(expected_row[expected_index], actual_row[actual_index_value])
                for expected_index, actual_index_value in zip(
                    expected_indices, actual_indices
                )
            ):
                used[actual_index] = True
                break
        else:
            return False
    return True


def _column_map(columns: Sequence[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for index, column in enumerate(columns):
        mapping.setdefault(_normalise_column(column), index)
    return mapping


def _preview_rows(rows: list[list[Any]], limit: int = 4) -> str:
    preview = rows[:limit]
    text = json.dumps(preview, default=str)
    if len(rows) > limit:
        text += f" ... ({len(rows) - limit} more)"
    return text


def compare_single_value(
    expected_rows: list[list[Any]], actual_rows: list[list[Any]]
) -> tuple[bool, str]:
    if not expected_rows or not expected_rows[0]:
        return False, "ground-truth query returned no value"
    if not actual_rows or not actual_rows[0]:
        return False, "agent returned no value"

    expected_value = expected_rows[0][0]
    for cell in actual_rows[0]:
        if _cell_equal(expected_value, cell):
            return True, f"value {cell!r} matched"

    return False, f"expected {expected_value!r}, got {actual_rows[0]!r}"


def compare_list(
    expected_columns: list[str],
    expected_rows: list[list[Any]],
    actual_columns: list[str],
    actual_rows: list[list[Any]],
) -> tuple[bool, str]:
    if not expected_rows:
        return (len(actual_rows) == 0), "expected an empty list"

    expected_values = [row[0] for row in expected_rows]
    actual_index = 0
    if expected_columns and actual_columns:
        expected_name = _normalise_column(expected_columns[0])
        actual_map = _column_map(actual_columns)
        if expected_name in actual_map:
            actual_index = actual_map[expected_name]
        elif len(actual_columns) > 1:
            # Try every column to find the one carrying the list values.
            for candidate in range(len(actual_columns)):
                candidate_values = [
                    row[candidate] for row in actual_rows if candidate < len(row)
                ]
                if len(candidate_values) == len(expected_values) and all(
                    any(_cell_equal(expected, value) for value in candidate_values)
                    for expected in expected_values
                ):
                    actual_index = candidate
                    break

    actual_values = [
        row[actual_index] for row in actual_rows if actual_index < len(row)
    ]
    if len(expected_values) != len(actual_values):
        return (
            False,
            f"expected {len(expected_values)} values, got {len(actual_values)}",
        )

    used = [False] * len(actual_values)
    for expected in expected_values:
        for index, actual in enumerate(actual_values):
            if not used[index] and _cell_equal(expected, actual):
                used[index] = True
                break
        else:
            return False, f"missing value {expected!r} in agent result"

    return True, f"{len(expected_values)} values matched"


def compare_table(
    expected_columns: list[str],
    expected_rows: list[list[Any]],
    actual_columns: list[str],
    actual_rows: list[list[Any]],
) -> tuple[bool, str]:
    if len(expected_rows) != len(actual_rows):
        return (
            False,
            f"row count mismatch: expected {len(expected_rows)}, got {len(actual_rows)}",
        )
    if not expected_rows:
        return True, "both result sets are empty"
    if not actual_columns:
        return False, "agent returned rows without column names"

    # 1. Positional match (also covers reordered columns when names match).
    if len(expected_columns) == len(actual_columns):
        if _rows_match(
            expected_rows,
            actual_rows,
            list(range(len(expected_columns))),
            list(range(len(actual_columns))),
        ):
            return True, f"{len(expected_rows)} rows matched"

    # 2. Match on shared column names. This tolerates extra/missing projection
    #    columns while still requiring the meaningful values to agree.
    expected_map = _column_map(expected_columns)
    actual_map = _column_map(actual_columns)
    common = [name for name in expected_map if name in actual_map]
    required_common = 2 if len(expected_columns) >= 2 else 1
    if len(common) >= required_common:
        expected_indices = [expected_map[name] for name in common]
        actual_indices = [actual_map[name] for name in common]
        if _rows_match(expected_rows, actual_rows, expected_indices, actual_indices):
            return (
                True,
                f"{len(expected_rows)} rows matched on columns: {', '.join(common)}",
            )

    # 3. If the expected result is a single column, look for it anywhere.
    if len(expected_columns) == 1:
        for index, column in enumerate(actual_columns):
            if _rows_match(expected_rows, actual_rows, [0], [index]):
                return True, f"{len(expected_rows)} values matched in column {column!r}"

    return (
        False,
        f"rows differ; expected {_preview_rows(expected_rows)}, got {_preview_rows(actual_rows)}",
    )


# ----------------------------------------------------------------------
# Exposure reference
# ----------------------------------------------------------------------
def reference_exposure(db: PortfolioDatabase, portfolio_name: str) -> dict[str, float]:
    portfolio = db.find_portfolio(portfolio_name)
    if portfolio is None:
        raise ValueError(f"Unknown portfolio in ground truth: {portfolio_name}")

    portfolio_id = int(portfolio["portfolio_id"])
    _, rows = db.execute(
        """
        SELECT sec.sector_name,
               SUM(COALESCE(h.current_weight, 0.0)) AS weight
        FROM holdings h
        JOIN securities s ON h.security_id = s.security_id
        JOIN sectors sec ON s.sector_id = sec.sector_id
        WHERE h.portfolio_id = ?
          AND s.asset_type = 'Stock'
        GROUP BY sec.sector_name
        ORDER BY weight DESC
        """,
        (portfolio_id,),
    )
    total = sum(float(row[1] or 0.0) for row in rows)

    if total <= 0:
        _, rows = db.execute(
            """
            SELECT sec.sector_name,
                   SUM(h.quantity * s.current_price) AS market_value
            FROM holdings h
            JOIN securities s ON h.security_id = s.security_id
            JOIN sectors sec ON s.sector_id = sec.sector_id
            WHERE h.portfolio_id = ?
              AND s.asset_type = 'Stock'
            GROUP BY sec.sector_name
            ORDER BY market_value DESC
            """,
            (portfolio_id,),
        )
        total = sum(float(row[1] or 0.0) for row in rows)

    if total <= 0:
        return {}
    return {
        str(row[0]): round(float(row[1] or 0.0) / total * 100.0, 2)
        for row in rows
    }


def compare_exposure(
    expected: dict[str, float], response: dict[str, Any]
) -> tuple[bool, str]:
    actual = response.get("data", {}).get("exposures")
    if not isinstance(actual, dict):
        rows = response.get("rows") or []
        actual = {
            str(row[0]): row[1]
            for row in rows
            if isinstance(row, list) and len(row) >= 2
        }

    if not actual:
        return False, "agent did not return a sector exposure breakdown"

    expected_by_key = {str(key).strip().lower(): (key, value) for key, value in expected.items()}
    actual_by_key = {str(key).strip().lower(): (key, value) for key, value in actual.items()}

    missing = sorted(set(expected_by_key) - set(actual_by_key))
    extra = sorted(set(actual_by_key) - set(expected_by_key))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing sectors: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected sectors: {', '.join(extra)}")
        return False, "; ".join(details)

    differences: list[float] = []
    for key, (_, expected_value) in expected_by_key.items():
        _, actual_value = actual_by_key[key]
        try:
            differences.append(abs(float(expected_value) - float(actual_value)))
        except (TypeError, ValueError):
            return False, f"non-numeric exposure for {key!r}: {actual_value!r}"

    max_difference = max(differences) if differences else 0.0
    if max_difference <= 0.11:
        return (
            True,
            f"{len(expected)} sectors matched; max difference {max_difference:.2f} pp",
        )
    return False, f"exposure differs by up to {max_difference:.2f} percentage points"


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
def evaluate_item(
    item: dict[str, Any], response: dict[str, Any], db: PortfolioDatabase
) -> tuple[bool, str]:
    if response.get("error"):
        return False, f"agent error: {response['error']}"

    question_type = item.get("type")
    ground_truth = item.get("ground_truth", {})

    if question_type == "text2sql":
        sql = ground_truth.get("sql_query")
        if not sql:
            return False, "ground truth has no sql_query"
        expected_columns, expected_rows = db.execute(sql)
        actual_columns = [str(column) for column in (response.get("columns") or [])]
        actual_rows = [list(row) for row in (response.get("rows") or [])]
        result_type = ground_truth.get("expected_result_type", "table")

        if result_type == "single_value":
            return compare_single_value(expected_rows, actual_rows)
        if result_type == "list":
            return compare_list(
                expected_columns, expected_rows, actual_columns, actual_rows
            )
        return compare_table(
            expected_columns, expected_rows, actual_columns, actual_rows
        )

    if question_type == "exposure_calculator":
        parameters = ground_truth.get("parameters", {})
        portfolio_name = parameters.get("portfolio_name")
        if not portfolio_name:
            return False, "ground truth has no portfolio_name"
        expected = reference_exposure(db, portfolio_name)
        return compare_exposure(expected, response)

    return False, f"unknown question type: {question_type!r}"


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = []
    for index, header in enumerate(headers):
        cell_widths = [len(str(row[index])) for row in rows if index < len(row)]
        widths.append(max([len(header)] + cell_widths))

    def pad(value: str, width: int) -> str:
        return value.ljust(width)

    print("  ".join(pad(header, widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(pad(str(row[index]), widths[index]) for index in range(len(headers))))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the ground-truth evaluation suite for the portfolio agent."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH,
        help="Path to ground_truth_dataset.json.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Evaluate the deterministic fallback planner instead of Gemini.",
    )
    parser.add_argument("--model", default=None, help="Gemini model name.")
    parser.add_argument(
        "--max-rows", type=int, default=200, help="Maximum rows returned by the SQL tool."
    )
    parser.add_argument("--json", action="store_true", help="Print JSON results.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write JSON results to this file.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Show SQL and per-question details."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not args.ground_truth.exists():
        print(f"Error: ground truth file not found: {args.ground_truth}", file=sys.stderr)
        return 1

    try:
        ground_truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
        questions = ground_truth["questions"]
        if not isinstance(questions, list):
            raise ValueError("'questions' must be a list")
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"Error: could not load ground truth: {exc}", file=sys.stderr)
        return 1

    try:
        db = PortfolioDatabase()
        agent = PortfolioAgent(
            db=db,
            model=args.model,
            use_llm=not args.no_llm,
            use_cache=False,
            max_rows=args.max_rows,
        )
    except Exception as exc:
        print(f"Error: could not start the agent: {exc}", file=sys.stderr)
        return 1

    planner = "Gemini (fallback enabled)" if agent.use_llm else "deterministic fallback"
    if not args.json:
        print(f"Planner: {planner}")

    results: list[dict[str, Any]] = []
    for item in questions:
        question_id = item.get("id", "?")
        question = str(item.get("question", ""))
        started = time.perf_counter()
        response: dict[str, Any]
        try:
            response = agent.answer_question(question)
            passed, details = evaluate_item(item, response, db)
        except Exception as exc:  # One bad question should not stop the suite.
            LOGGER.exception("Evaluation failed for question %s", question_id)
            response = {"error": str(exc), "tool": "error", "source": "none"}
            passed = False
            details = f"evaluation error: {exc}"

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        result = {
            "id": question_id,
            "type": item.get("type"),
            "difficulty": item.get("difficulty"),
            "question": question,
            "passed": passed,
            "details": details,
            "tool": response.get("tool"),
            "source": response.get("source"),
            "sql": response.get("sql"),
            "error": response.get("error"),
            "latency_ms": elapsed_ms,
        }
        results.append(result)

        if not args.json:
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] Q{question_id} ({item.get('type')}, {item.get('difficulty')})")
            print(f"       {question}")
            print(f"       {details}")
            if args.verbose:
                print(f"       tool: {response.get('tool')} | source: {response.get('source')}")
                if response.get("sql"):
                    print(f"       SQL: {response['sql']}")
                if response.get("notes"):
                    for note in response["notes"]:
                        print(f"       note: {note}")
                if response.get("error"):
                    print(f"       error: {response['error']}")

    passed_count = sum(1 for result in results if result["passed"])
    total = len(results)
    failed_count = total - passed_count
    accuracy = (passed_count / total * 100.0) if total else 0.0

    summary = {
        "total": total,
        "passed": passed_count,
        "failed": failed_count,
        "accuracy_pct": round(accuracy, 1),
        "planner": planner,
    }
    payload = {"summary": summary, "results": results}

    if args.output:
        try:
            args.output.write_text(
                json.dumps(payload, indent=2, default=str), encoding="utf-8"
            )
        except OSError as exc:
            print(f"Warning: could not write {args.output}: {exc}", file=sys.stderr)

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print()
        _print_table(
            ["ID", "Type", "Difficulty", "Result", "Details"],
            [
                [
                    str(result["id"]),
                    str(result["type"]),
                    str(result["difficulty"]),
                    "PASS" if result["passed"] else "FAIL",
                    str(result["details"])[:100],
                ]
                for result in results
            ],
        )
        print()
        print(
            f"Summary: {passed_count}/{total} passed "
            f"({accuracy:.1f}% accuracy), {failed_count} failed. Planner: {planner}."
        )

    agent.close()
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
