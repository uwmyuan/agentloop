"""
Report Generator — generate comprehensive AgentLoop evaluation reports.

Produces:
    1. Summary CSV table (baseline × metric)
    2. Detailed JSON report (full results + analysis)
    3. Markdown report (human-readable)

Usage:
    python analysis/generate_report.py
    python analysis/generate_report.py --format html
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ReportConfig:
    """Configuration for report generation."""
    results_dir: Path
    output_dir: Path
    baselines: list[str]
    test_sets: list[str]
    include_individual: bool = False


def load_summaries(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all summary.json files."""
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for fpath in results_dir.glob("results_*.json"):
        parts = fpath.stem.split("_")
        if len(parts) >= 3:
            baseline = parts[1]
            test_set = parts[2]
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            summaries.setdefault(baseline, {})[test_set] = data.get("summary", {})
    return summaries


def generate_csv(summaries: dict, output_path: Path) -> None:
    """Generate a CSV comparison table."""
    rows = []
    for baseline, ts_data in sorted(summaries.items()):
        for test_set, summary in sorted(ts_data.items()):
            rows.append({
                "baseline": baseline,
                "test_set": test_set,
                "total_problems": summary.get("total_problems", 0),
                "solved": summary.get("solved", 0),
                "solve_rate": summary.get("solve_rate", 0.0),
                "objective_match_rate": summary.get("objective_match_rate", 0.0),
                "avg_constraint_rate": summary.get("avg_constraint_rate", 0.0),
                "status_match_rate": summary.get("status_match_rate", 0.0),
                "first_attempt_rate": summary.get("first_attempt_rate", 0.0),
                "total_tokens": summary.get("total_tokens", 0),
                "total_cost_usd": summary.get("total_cost_usd", 0.0),
                "total_time_s": summary.get("total_time_s", 0.0),
            })

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  CSV: {output_path}")


def generate_markdown(
    summaries: dict,
    individual_results: dict,
    output_path: Path,
    config: ReportConfig,
) -> None:
    """Generate a Markdown report."""
    lines: list[str] = []

    lines.append("# AgentLoop Evaluation Report\n")
    lines.append(f"**Date:** Generated automatically\n")
    lines.append(f"**Baselines:** {', '.join(config.baselines)}\n")
    lines.append(f"**Test sets:** {', '.join(config.test_sets)}\n")

    # ── Summary Table ──────────────────────────────────────────────────────
    lines.append("\n## Summary Table\n")
    lines.append(
        "| Baseline | Test Set | Solved | Solve Rate | Obj Match | "
        "Constr Rate | First OK | Cost ($) | Time (s) |"
    )
    lines.append("|----------|----------|--------|------------|-----------|"
                 "-------------|----------|----------|----------|")

    for baseline in sorted(summaries.keys()):
        ts_data = summaries[baseline]
        for test_set in sorted(ts_data.keys()):
            s = ts_data[test_set]
            lines.append(
                f"| {baseline} | {test_set.upper()} | "
                f"{s.get('solved', 0)} | "
                f"{s.get('solve_rate', 0):.1%} | "
                f"{s.get('objective_match_rate', 0):.1%} | "
                f"{s.get('avg_constraint_rate', 0):.1%} | "
                f"{s.get('first_attempt_rate', 0):.1%} | "
                f"{s.get('total_cost_usd', 0):.4f} | "
                f"{s.get('total_time_s', 0):.1f} |"
            )

    # ── Detailed Results ──────────────────────────────────────────────────
    if config.include_individual:
        lines.append("\n## Individual Problem Results\n")
        for baseline in sorted(individual_results.keys()):
            lines.append(f"\n### Baseline {baseline}\n")
            for test_set in sorted(individual_results[baseline].keys()):
                results = individual_results[baseline][test_set]
                lines.append(f"\n#### {test_set.upper()} Test Set\n")
                lines.append(
                    "| Problem ID | Solved | Obj Match | Constr Rate | "
                    "Status Match | First OK | Time (s) |"
                )
                lines.append(
                    "|------------|--------|----------|-------------|"
                    "-------------|----------|----------|"
                )
                for r in results[:20]:  # Limit to first 20
                    lines.append(
                        f"| {r.get('problem_id', '?')} | "
                        f"{'Y' if r.get('solved') else 'N'} | "
                        f"{'Y' if r.get('objective_match') else 'N'} | "
                        f"{r.get('constraint_rate', 0):.1%} | "
                        f"{'Y' if r.get('status_match') else 'N'} | "
                        f"{'Y' if r.get('first_attempt_success') else 'N'} | "
                        f"{r.get('elapsed_s', 0):.1f} |"
                    )
                if len(results) > 20:
                    lines.append(f"\n_... and {len(results) - 20} more problems_")

    # ── Threshold Compliance ─────────────────────────────────────────────
    lines.append("\n## Threshold Compliance\n")
    for baseline in sorted(summaries.keys()):
        lines.append(f"\n### Baseline {baseline}\n")
        lines.append("| Metric | Value | Threshold | Pass? |")
        lines.append("|--------|-------|-----------|-------|")

        for test_set in sorted(summaries[baseline].keys()):
            s = summaries[baseline][test_set]
            lines.append(f"\n**{test_set.upper()}**\n")

            checks = [
                ("Solve Rate", s.get("solve_rate", 0), 0.70),
                ("Objective Match", s.get("objective_match_rate", 0), 0.80),
                ("Constraint Rate", s.get("avg_constraint_rate", 0), 0.95),
            ]
            for name, value, threshold in checks:
                ok = value >= threshold
                lines.append(
                    f"| {name} | {value:.1%} | {threshold:.0%} | "
                    f"{'PASS' if ok else 'FAIL'} |"
                )

    # Write
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Markdown: {output_path}")


def generate_json_report(
    summaries: dict,
    individual_results: dict,
    output_path: Path,
) -> None:
    """Generate a comprehensive JSON report."""
    report = {
        "generated_by": "AgentLoop Report Generator",
        "summaries": summaries,
        "individual_results": individual_results,
        "baselines": list(summaries.keys()),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  JSON: {output_path}")


def load_individual_results(results_dir: Path) -> dict:
    """Load all individual result files."""
    individual: dict = {}
    for fpath in results_dir.glob("results_*.json"):
        parts = fpath.stem.split("_")
        if len(parts) >= 3:
            baseline = parts[1]
            test_set = parts[2]
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
            individual.setdefault(baseline, {})[test_set] = data.get("results", [])
    return individual


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate AgentLoop evaluation reports")
    parser.add_argument(
        "--results-dir",
        default="./results",
        help="Directory with results JSON files",
    )
    parser.add_argument(
        "--output-dir",
        default="./reports",
        help="Output directory for reports",
    )
    parser.add_argument(
        "--baselines",
        default="B,C,D,E",
        help="Comma-separated baseline names",
    )
    parser.add_argument(
        "--test-sets",
        default="id,ood",
        help="Comma-separated test set names",
    )
    parser.add_argument(
        "--include-individual",
        action="store_true",
        help="Include individual problem results in report",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "md", "json", "all"],
        default="all",
        help="Output format",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    baselines = args.baselines.split(",")
    test_sets = args.test_sets.split(",")

    config = ReportConfig(
        results_dir=results_dir,
        output_dir=output_dir,
        baselines=baselines,
        test_sets=test_sets,
        include_individual=args.include_individual,
    )

    print(f"\n[AgentLoop] Generating reports from {results_dir}")
    print(f"           Output to: {output_dir}")

    summaries = load_summaries(results_dir)
    individual_results = load_individual_results(results_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.format in ("csv", "all"):
        generate_csv(summaries, output_dir / "comparison.csv")

    if args.format in ("md", "all"):
        generate_markdown(summaries, individual_results, output_dir / "report.md", config)

    if args.format in ("json", "all"):
        generate_json_report(summaries, individual_results, output_dir / "full_report.json")

    print(f"\n[Done] Reports saved to {output_dir}")


if __name__ == "__main__":
    main()
