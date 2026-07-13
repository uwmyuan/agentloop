"""
Regression Gate — compare new baseline run against historical baseline.

Uses Langfuse experiments API to compare:
    - Current run vs. previous best
    - New skill version vs. old skill version
    - Across all test sets

This is the production CI/CD gate that runs on every skill change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass


@dataclass
class RegressionResult:
    """Result of a regression comparison."""
    baseline: str
    test_set: str
    compared_against: str   # Run ID being compared against
    regression_detected: bool
    improvements: list[str]
    regressions: list[str]
    details: dict[str, Any]


# ── Regression detection ─────────────────────────────────────────────────────

REGRESSION_THRESHOLDS = {
    # Key metrics — 5% absolute drop is a regression
    "objective_accuracy":      0.05,
    "constraint_satisfaction": 0.05,
    "solve_rate":              0.05,
    # Efficiency metrics — 20% increase is a regression
    "total_cost_usd":          0.20,
    "total_time_s":            0.20,
}


def compare_summaries(
    current: dict[str, Any],
    baseline_run: dict[str, Any],
) -> RegressionResult:
    """
    Compare two run summaries to detect regressions.

    Args:
        current:       Current run summary dict
        baseline_run:  Historical baseline run summary dict

    Returns:
        RegressionResult
    """
    improvements: list[str] = []
    regressions: list[str] = []

    for metric, threshold_pct in REGRESSION_THRESHOLDS.items():
        current_val = current.get(metric, 0)
        baseline_val = baseline_run.get(metric, 0)

        if metric in ("total_cost_usd", "total_time_s"):
            # Efficiency: increase is bad
            if baseline_val > 0 and current_val > baseline_val * (1 + threshold_pct):
                regressions.append(
                    f"{metric}: {current_val:.3f} > {baseline_val:.3f} "
                    f"(+{(current_val/baseline_val-1)*100:.1f}%, threshold: +{threshold_pct*100:.0f}%)"
                )
            elif baseline_val > 0 and current_val < baseline_val * (1 - threshold_pct):
                improvements.append(
                    f"{metric}: {current_val:.3f} < {baseline_val:.3f} "
                    f"({(1-current_val/baseline_val)*100:.1f}% faster)"
                )
        else:
            # Quality: decrease is bad
            if baseline_val > 0 and current_val < baseline_val - threshold_pct:
                regressions.append(
                    f"{metric}: {current_val:.1%} < {baseline_val:.1%} "
                    f"(-{(baseline_val-current_val)*100:.1f}pp, threshold: -{threshold_pct*100:.0f}pp)"
                )
            elif baseline_val > 0 and current_val > baseline_val + threshold_pct:
                improvements.append(
                    f"{metric}: {current_val:.1%} > {baseline_val:.1%} "
                    f"(+{(current_val-baseline_val)*100:.1f}pp improvement)"
                )

    return RegressionResult(
        baseline=current.get("baseline", "X"),
        test_set="",
        compared_against="historical",
        regression_detected=len(regressions) > 0,
        improvements=improvements,
        regressions=regressions,
        details={
            "current": current,
            "baseline": baseline_run,
        },
    )


# ── Langfuse experiment integration ─────────────────────────────────────────

def get_langfuse_baseline(
    baseline: str,
    test_set: str,
    dataset_name: str,
) -> Optional[dict[str, Any]]:
    """
    Fetch the most recent baseline run from Langfuse experiments.

    Uses Langfuse's experiments API to find the previous successful run
    for comparison.

    Returns:
        Summary dict from the previous run, or None if not found
    """
    try:
        from langfuse import get_client
        langfuse = get_client()
    except ImportError:
        return None
    except Exception:
        return None

    try:
        # Fetch recent runs for this baseline
        runs = langfuse.get_runs(
            dataset_name=dataset_name,
            limit=5,
        )
        # Find the most recent successful run
        for run in runs:
            if run.get("status") == "success":
                return run.get("summary", {})
    except Exception:
        pass

    return None


def submit_to_langfuse(
    summary: dict[str, Any],
    baseline: str,
    test_set: str,
) -> bool:
    """
    Submit a run summary to Langfuse for experiment tracking.

    Args:
        summary:   Summary dict from run_baseline.py
        baseline:  Baseline name
        test_set:  Test set name

    Returns:
        True if submitted successfully, False otherwise
    """
    try:
        from langfuse import get_client
        langfuse = get_client()
    except ImportError:
        return False
    except Exception:
        return False

    try:
        dataset_name = f"id_test_set" if test_set == "id" else "ood_test_set"
        metadata = {
            **summary,
            "agentloop_version": "1.0.0",
            "baseline": baseline,
            "test_set": test_set,
        }
        langfuse.create_run(
            dataset_name=dataset_name,
            run_name=f"{baseline}_{test_set}_{summary.get('total_problems', 0)}probs",
            description=f"Baseline {baseline} on {test_set} test set",
            metadata=metadata,
            status="success",
        )
        return True
    except Exception:
        return False


# ── Main regression gate ──────────────────────────────────────────────────────

def run_regression_gate(
    baselines: list[str] = ["D"],
    test_sets: list[str] = ["id", "ood"],
    baseline_file: Optional[str] = None,
    current_results_dir: str = "./results",
) -> list[RegressionResult]:
    """
    Run regression gate by comparing current runs against baseline.

    Args:
        baselines:           Baselines to check
        test_sets:           Test sets to check
        baseline_file:       Path to baseline JSON (e.g., best_run.json)
        current_results_dir: Directory with current results

    Returns:
        List of RegressionResult objects
    """
    import time
    t0 = time.time()

    RESULTS_DIR = Path(current_results_dir)
    results: list[RegressionResult] = []

    # Load baseline (historical best)
    baseline_data: dict[str, Any] = {}
    if baseline_file:
        with open(baseline_file, encoding="utf-8") as f:
            baseline_data = json.load(f)

    print(f"\n[AgentLoop] Regression Gate")
    print("=" * 70)

    for baseline in baselines:
        for test_set in test_sets:
            result_file = RESULTS_DIR / f"results_{baseline}_{test_set}.json"
            if not result_file.exists():
                print(f"\n  [SKIP] No current results for {baseline}/{test_set}")
                continue

            with open(result_file, encoding="utf-8") as f:
                data = json.load(f)
            current_summary = data.get("summary", {})

            # Get historical baseline
            historical = baseline_data.get(baseline, {}).get(test_set, {})
            if not historical:
                # Try Langfuse
                historical = get_langfuse_baseline(
                    baseline, test_set,
                    dataset_name=f"{test_set}_test_set",
                ) or {}

            if not historical:
                print(f"\n  [SKIP] No baseline for {baseline}/{test_set} — first run?")
                continue

            reg = compare_summaries(current_summary, historical)
            results.append(reg)

            icon = "[REGRESSION]" if reg.regression_detected else "[OK]"
            print(f"\n  {icon} Baseline {baseline} on {test_set.upper()}")
            if reg.regressions:
                print(f"     Regressions:")
                for r in reg.regressions:
                    print(f"       - {r}")
            if reg.improvements:
                print(f"     Improvements:")
                for i in reg.improvements:
                    print(f"       + {i}")

    elapsed = time.time() - t0
    n_reg = sum(1 for r in results if r.regression_detected)

    print(f"\n{'=' * 70}")
    print(f"  Regression Gate — {n_reg}/{len(results)} regressions detected")
    print(f"  Time: {elapsed:.1f}s")
    print(f"{'=' * 70}")

    return results


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AgentLoop Regression Gate")
    parser.add_argument(
        "--baseline",
        default="D",
        help="Baseline to check (default: D)",
    )
    parser.add_argument(
        "--test-set",
        default="both",
        choices=["id", "ood", "both"],
        help="Test sets to check (default: both)",
    )
    parser.add_argument(
        "--baseline-file",
        default=None,
        help="Path to historical baseline JSON",
    )
    parser.add_argument(
        "--results-dir",
        default="./results",
        help="Directory with current results (default: ./results)",
    )
    args = parser.parse_args()

    baselines = ["B", "C", "D", "E"] if args.baseline == "all" else [args.baseline]
    test_sets = ["id", "ood"] if args.test_set == "both" else [args.test_set]

    results = run_regression_gate(
        baselines=baselines,
        test_sets=test_sets,
        baseline_file=args.baseline_file,
        current_results_dir=args.results_dir,
    )

    has_regression = any(r.regression_detected for r in results)
    sys.exit(0 if not has_regression else 1)
