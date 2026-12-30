from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.check_coverage import CoverageGateError, evaluate, independent_coverage, main


def _payload(
    *,
    statements: int = 100,
    covered_statements: int = 95,
    branches: int = 50,
    covered_branches: int = 45,
    combined: float = 99.0,
) -> dict[str, object]:
    return {
        "totals": {
            "num_statements": statements,
            "covered_lines": covered_statements,
            "num_branches": branches,
            "covered_branches": covered_branches,
            "percent_covered": combined,
        }
    }


def test_independent_counts_ignore_combined_percent() -> None:
    statement_pct, branch_pct = independent_coverage(
        _payload(covered_statements=90, covered_branches=40, combined=99.0)
    )
    assert statement_pct == pytest.approx(90.0)
    assert branch_pct == pytest.approx(80.0)


def test_evaluate_accepts_thresholds() -> None:
    statement_pct, branch_pct = evaluate(_payload())
    assert statement_pct >= 90.0
    assert branch_pct >= 80.0


def test_evaluate_rejects_low_statement_coverage() -> None:
    with pytest.raises(CoverageGateError, match="statement coverage"):
        evaluate(_payload(covered_statements=89, covered_branches=50, combined=99.0))


def test_evaluate_rejects_low_branch_coverage() -> None:
    with pytest.raises(CoverageGateError, match="branch coverage"):
        evaluate(_payload(covered_statements=100, covered_branches=39, combined=99.0))


def test_combined_coverage_cannot_mask_branch_failure() -> None:
    with pytest.raises(CoverageGateError, match="branch coverage"):
        evaluate(_payload(covered_statements=100, covered_branches=30, combined=95.0))


def test_missing_independent_counts() -> None:
    with pytest.raises(CoverageGateError, match="independent counts"):
        independent_coverage({"totals": {"percent_covered": 99.0}})


def test_cli_success_and_failure(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(json.dumps(_payload()), encoding="utf-8")
    bad.write_text(
        json.dumps(_payload(covered_statements=80, covered_branches=20)),
        encoding="utf-8",
    )
    assert main([str(good)]) == 0
    assert main([str(bad)]) == 1
    assert main([str(tmp_path / "missing.json")]) == 1
