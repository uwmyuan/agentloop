"""
Statistical Test Suite for AgentLoop evaluation results.

Implements statistical significance testing for baseline comparisons:
    - Paired t-test for solve_rate comparison
    - Mann-Whitney U test for non-normal distributions
    - Effect size (Cohen's d) for practical significance
    - Bonferroni correction for multiple comparisons
"""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class StatisticalTestResult:
    """Result of a statistical test."""
    test_name: str
    metric: str
    baseline_a: str
    baseline_b: str
    statistic: float
    p_value: float
    significant: bool        # p < 0.05
    highly_significant: bool  # p < 0.01
    effect_size: float        # Cohen's d
    effect_label: str         # "negligible" / "small" / "medium" / "large"
    conclusion: str           # Human-readable conclusion


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    n1, n2 = len(a), len(b)
    var1, var2 = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def interpret_effect(d: float) -> str:
    """Interpret Cohen's d magnitude."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def load_all_results(results_dir: Path) -> dict[str, dict[str, list[dict]]]:
    """Load all result JSON files from a directory."""
    all_results: dict[str, dict[str, list[dict]]] = {}
    for fpath in results_dir.glob("results_*.json"):
        parts = fpath.stem.split("_")
        if len(parts) >= 3:
            baseline = parts[1]
            test_set = parts[2]
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            if baseline not in all_results:
                all_results[baseline] = {}
            all_results[baseline][test_set] = data.get("results", [])
    return all_results


def paired_ttest(
    values_a: list[float],
    values_b: list[float],
) -> tuple[float, float]:
    """
    Perform a paired t-test.
    Returns (statistic, p_value).
    """
    try:
        from scipy import stats
        t, p = stats.ttest_rel(values_a, values_b)
        return float(t), float(p)
    except ImportError:
        # Manual implementation
        n = len(values_a)
        diffs = np.array(values_a) - np.array(values_b)
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs, ddof=1)
        if std_diff == 0:
            return 0.0, 1.0
        t_stat = mean_diff / (std_diff / np.sqrt(n))
        # Approximate p-value using t distribution with n-1 df
        from scipy.stats import t as t_dist
        p_val = 2 * float(t_dist.sf(abs(t_stat), n - 1))
        return float(t_stat), p_val


def mann_whitney_u(
    values_a: list[float],
    values_b: list[float],
) -> tuple[float, float]:
    """
    Perform Mann-Whitney U test (non-parametric).
    Returns (statistic, p_value).
    """
    try:
        from scipy import stats
        u, p = stats.mannwhitneyu(values_a, values_b, alternative="two-sided")
        return float(u), float(p)
    except ImportError:
        # Simplified fallback: use rank-based approximation
        n1, n2 = len(values_a), len(values_b)
        combined = np.concatenate([values_a, values_b])
        ranks = np.argsort(np.argsort(combined)) + 1
        r1 = np.sum(ranks[:n1])
        u1 = r1 - n1 * (n1 + 1) / 2
        u = min(u1, n1 * n2 - u1)
        # Approximate: use normal approximation
        mean_u = n1 * n2 / 2
        std_u = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
        if std_u == 0:
            return float(u), 1.0
        z = (u - mean_u) / std_u
        # Approximate p from z
        from scipy.stats import norm
        p_val = 2 * float(norm.sf(abs(z)))
        return float(u), p_val


def bonferroni_correct(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Apply Bonferroni correction for multiple comparisons."""
    n = len(p_values)
    adjusted_alpha = alpha / n if n > 0 else alpha
    return [p < adjusted_alpha for p in p_values]


def compare_baselines(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    metric: str,
    baseline_a: str = "A",
    baseline_b: str = "B",
    alpha: float = 0.05,
) -> StatisticalTestResult:
    """
    Compare two baselines on a specific metric using multiple tests.

    Args:
        results_a:    Results from baseline A
        results_b:    Results from baseline B
        metric:       Metric to compare ("objective_match", "constraint_rate", etc.)
        baseline_a:  Name of baseline A
        baseline_b:  Name of baseline B
        alpha:        Significance level

    Returns:
        StatisticalTestResult
    """
    # Extract metric values (aligned by problem_id)
    id_to_a = {r["problem_id"]: r.get(metric, 0.0) for r in results_a}
    id_to_b = {r["problem_id"]: r.get(metric, 0.0) for r in results_b}
    common_ids = set(id_to_a.keys()) & set(id_to_b.keys())

    if len(common_ids) < 3:
        return StatisticalTestResult(
            test_name="insufficient_data",
            metric=metric,
            baseline_a=baseline_a,
            baseline_b=baseline_b,
            statistic=0.0,
            p_value=1.0,
            significant=False,
            highly_significant=False,
            effect_size=0.0,
            effect_label="negligible",
            conclusion=f"Insufficient paired data: only {len(common_ids)} common problems",
        )

    vals_a = np.array([id_to_a[i] for i in common_ids])
    vals_b = np.array([id_to_b[i] for i in common_ids])

    # Paired t-test
    t_stat, t_p = paired_ttest(list(vals_a), list(vals_b))

    # Mann-Whitney U
    u_stat, u_p = mann_whitney_u(list(vals_a), list(vals_b))

    # Use the more conservative p-value
    stat = (t_stat + u_stat) / 2
    p_val = min(t_p, u_p)

    # Effect size
    d = cohens_d(vals_a, vals_b)
    d_label = interpret_effect(d)

    # Apply Bonferroni for this comparison only
    significant = p_val < alpha
    highly_significant = p_val < alpha / 2

    if significant:
        if d > 0:
            conclusion = (
                f"{baseline_a} significantly OUTPERFORMS {baseline_b} "
                f"(p={p_val:.4f}, d={d:.2f} {d_label})"
            )
        else:
            conclusion = (
                f"{baseline_b} significantly OUTPERFORMS {baseline_a} "
                f"(p={p_val:.4f}, d={d:.2f} {d_label})"
            )
    else:
        conclusion = (
            f"No statistically significant difference between "
            f"{baseline_a} and {baseline_b} (p={p_val:.4f})"
        )

    return StatisticalTestResult(
        test_name="paired_ttest_mann_whitney",
        metric=metric,
        baseline_a=baseline_a,
        baseline_b=baseline_b,
        statistic=round(stat, 4),
        p_value=round(p_val, 6),
        significant=significant,
        highly_significant=highly_significant,
        effect_size=round(d, 4),
        effect_label=d_label,
        conclusion=conclusion,
    )


def run_full_comparison(
    results_dir: str = "./results",
    output_file: Optional[str] = None,
) -> dict[str, Any]:
    """
    Run statistical comparison across all baselines.

    Returns:
        Dict with comparison results and summary
    """
    results_dir = Path(results_dir)
    all_results = load_all_results(results_dir)

    baselines = list(all_results.keys())
    test_sets_set = set()
    for bs_results in all_results.values():
        test_sets_set.update(bs_results.keys())

    all_tests: list[dict] = []
    comparison_matrix: dict[str, dict[str, StatisticalTestResult]] = {}

    metrics = [
        "objective_match",
        "constraint_rate",
        "first_attempt_success",
        "solved",
    ]

    for baseline_a in baselines:
        comparison_matrix[baseline_a] = {}
        for baseline_b in baselines:
            if baseline_a >= baseline_b:
                continue

            for test_set in test_sets_set:
                res_a = all_results.get(baseline_a, {}).get(test_set, [])
                res_b = all_results.get(baseline_b, {}).get(test_set, [])

                if not res_a or not res_b:
                    continue

                for metric in metrics:
                    test_result = compare_baselines(
                        res_a, res_b, metric,
                        baseline_a=baseline_a,
                        baseline_b=baseline_b,
                    )
                    all_tests.append({
                        **test_result.__dict__,
                        "test_set": test_set,
                    })

    # Bonferroni correction across all tests
    if all_tests:
        p_values = [t["p_value"] for t in all_tests]
        corrected = bonferroni_correct(p_values)
        for t, sig in zip(all_tests, corrected):
            t["bonferroni_significant"] = sig

    # Summary
    n_sig = sum(1 for t in all_tests if t.get("bonferroni_significant", t["significant"]))
    n_total = len(all_tests)

    summary = {
        "n_comparisons": n_total,
        "n_significant": n_sig,
        "significance_rate": round(n_sig / n_total, 4) if n_total else 0.0,
        "baselines_compared": baselines,
        "test_sets": sorted(test_sets_set),
    }

    report = {
        "summary": summary,
        "tests": all_tests,
    }

    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def print_comparison_report(report: dict[str, Any]) -> None:
    """Print a formatted comparison report."""
    summary = report["summary"]
    tests = report["tests"]

    print(f"\n{'=' * 70}")
    print("  Statistical Comparison Report")
    print(f"{'=' * 70}")
    print(f"  Baselines: {', '.join(summary['baselines_compared'])}")
    print(f"  Test sets: {', '.join(summary['test_sets'])}")
    print(f"  Comparisons: {summary['n_comparisons']}")
    print(f"  Significant (Bonferroni): {summary['n_significant']}/{summary['n_comparisons']}")
    print()

    # Print significant results
    sig_tests = [t for t in tests if t.get("bonferroni_significant", t["significant"])]
    if sig_tests:
        print("  Significant Differences:")
        print(f"  {'Metric':<25} {'Baseline A':<10} {'Baseline B':<10} {'p-value':>10} {'d':>6} {'Effect':>12}")
        print("  " + "-" * 75)
        for t in sig_tests:
            print(
                f"  {t['metric']:<25} {t['baseline_a']:<10} {t['baseline_b']:<10} "
                f"{t['p_value']:>10.4f} {t['effect_size']:>6.2f} {t['effect_label']:>12}"
            )
    else:
        print("  No statistically significant differences found.")

    print()
    for t in tests[:5]:
        print(f"  [{'+' if t['significant'] else ' '}] {t['conclusion']}")
    print(f"{'=' * 70}")
