#!/usr/bin/env python3
"""Enforce independent statement and branch coverage thresholds.

Reads coverage.py JSON output and fails unless statement coverage is at least
90% and branch coverage is at least 80%. Combined coverage is reported but is
not used as a substitute for those independent gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

STATEMENT_THRESHOLD = 90.0
BRANCH_THRESHOLD = 80.0


class CoverageGateError(ValueError):
    """Raised when coverage JSON is missing required independent counts."""


def _ratio(covered: int, total: int) -> float:
    if total <= 0:
        raise CoverageGateError("coverage totals must be positive")
    return 100.0 * covered / total


def independent_coverage(payload: dict[str, Any]) -> tuple[float, float]:
    totals = payload.get("totals")
    if not isinstance(totals, dict):
        raise CoverageGateError("coverage JSON is missing totals")
    try:
        statements = int(totals["num_statements"])
        covered_statements = int(totals["covered_lines"])
        branches = int(totals["num_branches"])
        covered_branches = int(totals["covered_branches"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CoverageGateError("coverage JSON is missing independent counts") from exc
    return _ratio(covered_statements, statements), _ratio(covered_branches, branches)


def evaluate(
    payload: dict[str, Any],
    *,
    statement_threshold: float = STATEMENT_THRESHOLD,
    branch_threshold: float = BRANCH_THRESHOLD,
) -> tuple[float, float]:
    statement_pct, branch_pct = independent_coverage(payload)
    failures: list[str] = []
    if statement_pct < statement_threshold:
        failures.append(
            f"statement coverage {statement_pct:.1f}% is below {statement_threshold:.1f}%"
        )
    if branch_pct < branch_threshold:
        failures.append(f"branch coverage {branch_pct:.1f}% is below {branch_threshold:.1f}%")
    if failures:
        raise CoverageGateError("; ".join(failures))
    return statement_pct, branch_pct


def load_coverage(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CoverageGateError(f"coverage JSON not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CoverageGateError(f"invalid coverage JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise CoverageGateError("coverage JSON root must be an object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coverage_json", nargs="?", default="coverage.json", type=Path)
    parser.add_argument("--statement-threshold", type=float, default=STATEMENT_THRESHOLD)
    parser.add_argument("--branch-threshold", type=float, default=BRANCH_THRESHOLD)
    args = parser.parse_args(argv)
    try:
        statement_pct, branch_pct = evaluate(
            load_coverage(args.coverage_json),
            statement_threshold=args.statement_threshold,
            branch_threshold=args.branch_threshold,
        )
    except CoverageGateError as exc:
        print(f"coverage gate failed: {exc}", file=sys.stderr)
        return 1
    print(f"statement coverage: {statement_pct:.1f}%")
    print(f"branch coverage: {branch_pct:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
