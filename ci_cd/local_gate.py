"""
Local CI/CD Gate — run a quick baseline evaluation on a local machine.

This script is designed to be called from:
    - A pre-commit hook (before pushing)
    - A local CI runner (e.g., GitHub Actions local, local shell script)
    - Developer manually before committing

Exit codes:
    0 = all gates passed (safe to commit/push)
    1 = gate failed (fix before proceeding)

Usage:
    python ci_cd/local_gate.py
    python ci_cd/local_gate.py --baseline D --limit 5
    python ci_cd/local_gate.py --strict  # fail on warnings too
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# ── Paths ──────────────────────────────────────────────────────────────────────

AGENTLOOP_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = AGENTLOOP_ROOT / "results"


# ── Gate thresholds ──────────────────────────────────────────────────────────

ID_GATE_THRESHOLDS = {
    "objective_accuracy":      0.80,   # 80% exact objective match
    "constraint_satisfaction":  0.95,   # 95% constraint satisfaction rate
    "first_attempt_success":    0.50,   # 50% first-attempt success
    "solve_rate":               0.70,   # 70% overall solve rate
}

OOD_GATE_THRESHOLDS = {
    "objective_accuracy":      0.50,
    "constraint_satisfaction": 0.80,
    "first_attempt_success":   0.30,
    "solve_rate":              0.40,
}


# ── Gate evaluation ───────────────────────────────────────────────────────────

@dataclass
class GateResult:
    baseline: str
    test_set: str
    passed: bool
    metrics: dict[str, float]
    violations: list[str]
    warnings: list[str]

    def print_report(self) -> None:
        icon = "[PASS]" if self.passed else "[FAIL]"
        print(f"\n  {icon} Baseline {self.baseline} on {self.test_set.upper()} test set")
        for metric, value in self.metrics.items():
            threshold = self._get_threshold(metric)
            status = "[OK]" if value >= threshold else "[FAIL]"
            print(f"    {status}  {metric:<30} {value:.2%}  (threshold: {threshold:.0%})")
        if self.violations:
            print(f"    Violations: {', '.join(self.violations)}")
        if self.warnings:
            print(f"    Warnings: {', '.join(self.warnings)}")

    def _get_threshold(self, metric: str) -> float:
        thresholds = ID_GATE_THRESHOLDS if self.test_set == "id" else OOD_GATE_THRESHOLDS
        return thresholds.get(metric, 0.5)


@dataclass
class GateReport:
    overall_passed: bool
    gates: list[GateResult]
    total_time_s: float

    def print_full_report(self) -> None:
        sep = "=" * 70
        print(f"\n{sep}")
        print("  AgentLoop Local CI/CD Gate — Report")
        print(sep)
        for gate in self.gates:
            gate.print_report()
        print(sep)
        if self.overall_passed:
            print(f"\n  [ALL PASS] Overall: {len(self.gates)}/{len(self.gates)} gates passed")
        else:
            failed = [g for g in self.gates if not g.passed]
            print(f"\n  [SOME FAIL] {len(failed)}/{len(self.gates)} gates FAILED:")
            for g in failed:
                print(f"    - Baseline {g.baseline} on {g.test_set}: {', '.join(g.violations)}")
        print(f"  Total time: {self.total_time_s:.1f}s")
        print(sep)


def run_gate(
    baseline: str = "D",
    test_set: str = "id",
    thresholds: Optional[dict[str, float]] = None,
    warn_on: Optional[list[str]] = None,
) -> GateResult:
    """
    Run a single gate check.

    Args:
        baseline:   Baseline to check ("B", "C", "D", "E")
        test_set:   "id" or "ood"
        thresholds: Override default thresholds
        warn_on:    Metrics that should generate warnings (not failures)

    Returns:
        GateResult with pass/fail and details
    """
    import time
    t0 = time.time()

    result_file = RESULTS_DIR / f"results_{baseline}_{test_set}.json"
    if not result_file.exists():
        return GateResult(
            baseline=baseline,
            test_set=test_set,
            passed=False,
            metrics={},
            violations=[f"Results file not found: {result_file}"],
            warnings=[],
        )

    with open(result_file, encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])
    summary = data.get("summary", {})

    if not results:
        return GateResult(
            baseline=baseline,
            test_set=test_set,
            passed=False,
            metrics={},
            violations=["No results found in file"],
            warnings=[],
        )

    gate_thresholds = thresholds or (
        ID_GATE_THRESHOLDS if test_set == "id" else OOD_GATE_THRESHOLDS
    )
    warn_list = warn_on or ["first_attempt_success", "efficiency"]

    violations: list[str] = []
    warnings: list[str] = []
    metrics: dict[str, float] = {}

    for metric_name, threshold in gate_thresholds.items():
        if metric_name == "solve_rate":
            value = summary.get("solve_rate", 0.0)
        elif metric_name == "objective_accuracy":
            value = summary.get("objective_match_rate", 0.0)
        elif metric_name == "constraint_satisfaction":
            value = summary.get("avg_constraint_rate", 0.0)
        elif metric_name == "first_attempt_success":
            value = summary.get("first_attempt_rate", 0.0)
        else:
            value = summary.get(metric_name, 0.0)

        metrics[metric_name] = value

        if value < threshold:
            if metric_name in warn_list:
                warnings.append(
                    f"{metric_name}={value:.1%} < {threshold:.0%}"
                )
            else:
                violations.append(
                    f"{metric_name}={value:.1%} < {threshold:.0%}"
                )

    elapsed = time.time() - t0
    passed = len(violations) == 0

    return GateResult(
        baseline=baseline,
        test_set=test_set,
        passed=passed,
        metrics=metrics,
        violations=violations,
        warnings=warnings,
    )


# ── Main gate runner ──────────────────────────────────────────────────────────

def run_local_gate(
    baselines: list[str] = ["D"],
    test_sets: list[str] = ["id"],
    thresholds: Optional[dict[str, float]] = None,
    fail_fast: bool = True,
    strict: bool = False,
) -> GateReport:
    """
    Run the full CI/CD gate.

    Args:
        baselines:   List of baselines to check
        test_sets:   List of test sets to check
        thresholds: Override thresholds
        fail_fast:   Stop on first failure
        strict:      Treat warnings as failures

    Returns:
        GateReport with overall pass/fail
    """
    import time
    t0 = time.time()

    # Run missing baselines first
    print("\n[AgentLoop] Checking CI/CD Gate")
    print("=" * 70)

    for baseline in baselines:
        for test_set in test_sets:
            result_file = RESULTS_DIR / f"results_{baseline}_{test_set}.json"
            if not result_file.exists():
                print(f"\n  [MISSING] Baseline {baseline} {test_set.upper()}: no results file")
                print(f"            Run: python baselines/run_baseline.py --baseline {baseline} --test-set {test_set}")
                if fail_fast:
                    return GateReport(
                        overall_passed=False,
                        gates=[],
                        total_time_s=time.time() - t0,
                    )

    # Evaluate gates
    all_gates: list[GateResult] = []
    for baseline in baselines:
        for test_set in test_sets:
            gate = run_gate(baseline, test_set, thresholds)
            gate.print_report()
            all_gates.append(gate)

            if strict:
                # Promote warnings to violations
                gate.violations.extend(gate.warnings)
                gate.warnings = []
                gate.passed = len(gate.violations) == 0

            if not gate.passed and fail_fast:
                print(f"\n[ABORT] Gate failed at baseline {baseline}/{test_set}")
                return GateReport(
                    overall_passed=False,
                    gates=all_gates,
                    total_time_s=time.time() - t0,
                )

    report = GateReport(
        overall_passed=all(g.passed for g in all_gates),
        gates=all_gates,
        total_time_s=time.time() - t0,
    )
    report.print_full_report()

    return report


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AgentLoop Local CI/CD Gate")
    parser.add_argument(
        "--baseline",
        default="D",
        help="Baseline to gate (default: D)",
    )
    parser.add_argument(
        "--test-set",
        default="id",
        help="Test set to gate (default: id)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures",
    )
    parser.add_argument(
        "--no-fail-fast",
        action="store_false",
        dest="fail_fast",
        help="Run all gates even if one fails",
    )
    args = parser.parse_args()

    baselines = ["B", "C", "D", "E"] if args.baseline == "all" else [args.baseline]
    test_sets = ["id", "ood"] if args.test_set == "both" else [args.test_set]

    report = run_local_gate(
        baselines=baselines,
        test_sets=test_sets,
        fail_fast=args.fail_fast,
        strict=args.strict,
    )

    sys.exit(0 if report.overall_passed else 1)
