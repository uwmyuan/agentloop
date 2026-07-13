"""
Baseline Runner — run one or all baselines against the test set.

Usage:
    # Run all baselines on all problems
    python baselines/run_baseline.py

    # Run specific baseline on specific test set
    python baselines/run_baseline.py --baseline D --test-set id

    # Run on subset of problems
    python baselines/run_baseline.py --baseline D --limit 5

    # Resume from checkpoint
    python baselines/run_baseline.py --resume
"""

from __future__ import annotations

import json
import argparse
import sys
import time
import os
from pathlib import Path
from typing import Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Paths ──────────────────────────────────────────────────────────────────────

AGENTLOOP_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = AGENTLOOP_ROOT / "results"
CHECKPOINT_FILE = RESULTS_DIR / "checkpoint.json"

# ── Test data loader ─────────────────────────────────────────────────────────

def load_problems(test_set: str = "id") -> list[dict[str, Any]]:
    """Load test problems from JSON file."""
    fname = f"{test_set}_test_set.json"
    # Try the canonical location first
    for candidate in [
        AGENTLOOP_ROOT / fname,
        AGENTLOOP_ROOT / "test_data" / fname,
        AGENTLOOP_ROOT / ".." / fname,
    ]:
        if candidate.exists():
            with open(candidate, encoding="utf-8") as f:
                return json.load(f)
    # Fallback: load from id_problems.json / ood_problems.json
    suffix = "ood" if test_set == "ood" else "id"
    fname = f"{suffix}_problems.json"
    with open(AGENTLOOP_ROOT / "test_data" / fname, encoding="utf-8") as f:
        return json.load(f)


# ── Checkpoint management ────────────────────────────────────────────────────

def load_checkpoint() -> dict[str, Any]:
    """Load checkpoint to resume interrupted runs."""
    if not CHECKPOINT_FILE.exists():
        return {"completed": {}, "results": []}
    with open(CHECKPOINT_FILE, encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(checkpoint: dict[str, Any]) -> None:
    """Save checkpoint."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)


# ── Per-baseline runner ──────────────────────────────────────────────────────

def run_on_problem(
    baseline: str,
    problem: dict[str, Any],
    model: str = "gpt-4o",
    use_experience: bool = False,
) -> dict[str, Any]:
    """Run a single baseline on a single problem."""
    nl_description = problem["input"]["nl_description"]
    gold = problem["expected_output"]
    problem_id = problem["metadata"]["problem_id"]

    if baseline == "B":
        from baselines.direct_llm import run_baseline_b
        result = run_baseline_b(nl_description, gold, problem_id, model=model)
        return result.to_dict()

    elif baseline == "C":
        from baselines.generic_agent import run_baseline_c
        result = run_baseline_c(nl_description, gold, problem_id, model=model)
        return result.to_dict()

    elif baseline in ("D", "E"):
        use_exp = (baseline == "E") or use_experience
        from baselines.skill_wrapper import run_baseline_d
        result = run_baseline_d(
            nl_description, gold, problem_id,
            use_experience=use_exp, model=model,
        )
        return result.to_dict()

    else:
        raise ValueError(f"Unknown baseline: {baseline}")


# ── Summary statistics ───────────────────────────────────────────────────────

def summarize(results: list[dict[str, Any]], baseline: str) -> dict[str, Any]:
    """Compute aggregate statistics for a set of results."""
    total = len(results)
    if total == 0:
        return {}

    solved = sum(1 for r in results if r.get("solved", False))
    obj_match = sum(1 for r in results if r.get("objective_match", False))
    const_rate = sum(r.get("constraint_rate", 0.0) for r in results) / total
    status_match = sum(1 for r in results if r.get("status_match", False))
    first_ok = sum(1 for r in results if r.get("first_attempt_success", False))

    total_tokens = sum(r.get("total_tokens", 0) for r in results)
    total_cost = sum(r.get("cost_usd", 0.0) for r in results)
    total_time = sum(r.get("elapsed_s", 0.0) for r in results)

    return {
        "baseline": baseline,
        "total_problems": total,
        "solved": solved,
        "solve_rate": round(solved / total, 4),
        "objective_match_rate": round(obj_match / total, 4),
        "avg_constraint_rate": round(const_rate, 4),
        "status_match_rate": round(status_match / total, 4),
        "first_attempt_rate": round(first_ok / total, 4),
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "total_time_s": round(total_time, 1),
        "avg_time_s": round(total_time / total, 1),
    }


def print_summary(summary: dict[str, Any]) -> None:
    """Print a formatted summary table."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  Baseline {summary['baseline']} — Summary")
    print(sep)
    print(f"  Problems:              {summary['total_problems']}")
    print(f"  Solved correctly:      {summary['solved']} ({summary['solve_rate']*100:.1f}%)")
    print(f"  Objective match:       {summary['objective_match_rate']*100:.1f}%")
    print(f"  Constraint rate:       {summary['avg_constraint_rate']*100:.1f}%")
    print(f"  Status match:          {summary['status_match_rate']*100:.1f}%")
    print(f"  First attempt:         {summary['first_attempt_rate']*100:.1f}%")
    print(f"  Total tokens:          {summary['total_tokens']:,}")
    print(f"  Total cost:            ${summary['total_cost_usd']:.4f}")
    print(f"  Total time:            {summary['total_time_s']:.1f}s")
    print(f"  Avg time/problem:      {summary['avg_time_s']:.1f}s")
    print(sep)


# ── Main run loop ─────────────────────────────────────────────────────────────

def run_all_baselines(
    baselines: list[str],
    test_set: str = "id",
    limit: Optional[int] = None,
    model: str = "gpt-4o",
    resume: bool = False,
    parallel: int = 1,
    output_file: Optional[str] = None,
) -> dict[str, Any]:
    """
    Run one or more baselines on the test set.

    Args:
        baselines:  List of baseline names ["B", "C", "D", "E"]
        test_set:   "id" (in-distribution) or "ood" (out-of-distribution)
        limit:      Maximum number of problems to run (for testing)
        model:      LLM model name
        resume:     Resume from checkpoint
        parallel:   Number of parallel workers (1 = sequential)
        output_file:Path to write results JSON

    Returns:
        Dict mapping baseline -> list of results + summary
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    problems = load_problems(test_set)
    if limit:
        problems = problems[:limit]

    print(f"\n[AgentLoop] Running baselines {baselines} on {len(problems)} {test_set.upper()} problems")
    print(f"            Model: {model} | Parallel: {parallel}")

    all_results: dict[str, list[dict]] = {}
    all_summaries: dict[str, dict] = {}

    for baseline in baselines:
        print(f"\n{'─'*70}")
        print(f"  Running Baseline {baseline}")
        print(f"{'─'*70}")

        # Load checkpoint
        checkpoint = load_checkpoint() if resume else {"completed": {}, "results": []}
        key = f"{baseline}_{test_set}"
        existing = set(checkpoint["completed"].get(key, []))

        results = list(checkpoint["results"])
        # Filter to this baseline
        results = [r for r in results if r.get("baseline") == baseline]

        completed_ids = {r["problem_id"] for r in results}

        # Run remaining problems
        remaining = [
            p for p in problems
            if p["metadata"]["problem_id"] not in completed_ids
        ]
        print(f"  Already done: {len(results)} | Remaining: {len(remaining)}")

        if remaining:
            run_list = [(baseline, p) for p in remaining]

            if parallel <= 1:
                for i, (b, p) in enumerate(run_list):
                    pid = p["metadata"]["problem_id"]
                    print(f"  [{i+1}/{len(remaining)}] {pid}...", end=" ", flush=True)
                    try:
                        r = run_on_problem(b, p, model=model)
                        results.append(r)
                        print("OK" if r.get("solved") else "FAIL")
                    except Exception as e:
                        print(f"ERROR: {e}")
                        results.append({
                            "baseline": b,
                            "problem_id": pid,
                            "error": str(e),
                            "solved": False,
                        })
                    # Checkpoint every 5 problems
                    if (i + 1) % 5 == 0:
                        checkpoint["completed"][key] = list(completed_ids | {r["problem_id"] for r in results})
                        checkpoint["results"] = results
                        save_checkpoint(checkpoint)
            else:
                # Parallel execution
                with ThreadPoolExecutor(max_workers=parallel) as ex:
                    futures = {
                        ex.submit(run_on_problem, b, p, model): p
                        for b, p in run_list
                    }
                    for future in as_completed(futures):
                        p = futures[future]
                        pid = p["metadata"]["problem_id"]
                        try:
                            r = future.result()
                            results.append(r)
                            print(f"  [done] {pid}: {'OK' if r.get('solved') else 'FAIL'}")
                        except Exception as e:
                            print(f"  [error] {pid}: {e}")
                            results.append({
                                "baseline": baseline,
                                "problem_id": pid,
                                "error": str(e),
                                "solved": False,
                            })

        # Summary
        summary = summarize(results, baseline)
        print_summary(summary)

        all_results[baseline] = results
        all_summaries[baseline] = summary

        # Save results
        out_path = RESULTS_DIR / f"results_{baseline}_{test_set}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "summary": summary}, f, indent=2, ensure_ascii=False)
        print(f"  Results saved to {out_path}")

    # Save combined results
    combined = {
        "baselines": baselines,
        "test_set": test_set,
        "model": model,
        "results": all_results,
        "summaries": all_summaries,
    }
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2, ensure_ascii=False)

    # Print comparison table
    print("\n" + "=" * 70)
    print("  Baseline Comparison")
    print("=" * 70)
    print(f"  {'Baseline':<12} {'Solved':>8} {'Rate':>8} {'Obj Match':>10} {'Constr Rate':>12} {'Avg Cost':>10}")
    print("-" * 70)
    for b, s in all_summaries.items():
        print(f"  {b:<12} {s['solved']:>8} {s['solve_rate']*100:>7.1f}% {s['objective_match_rate']*100:>9.1f}% {s['avg_constraint_rate']*100:>11.1f}% ${s['total_cost_usd']:>9.4f}")
    print("=" * 70)

    return combined


def run_single_baseline(baseline: str, **kwargs) -> dict:
    """Convenience function for running one baseline."""
    return run_all_baselines(baselines=[baseline], **kwargs)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AgentLoop Baseline Runner")
    parser.add_argument(
        "--baseline",
        choices=["B", "C", "D", "E", "all"],
        default="D",
        help="Baseline to run (default: D)",
    )
    parser.add_argument(
        "--test-set",
        choices=["id", "ood", "both"],
        default="id",
        help="Test set (default: id)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to N problems (for quick testing)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o"),
        help="LLM model (default: gpt-4o or $OPENAI_MODEL)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1 = sequential)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON file path",
    )
    args = parser.parse_args()

    baselines = ["B", "C", "D", "E"] if args.baseline == "all" else [args.baseline]
    test_sets = ["id", "ood"] if args.test_set == "both" else [args.test_set]

    for ts in test_sets:
        run_all_baselines(
            baselines=baselines,
            test_set=ts,
            limit=args.limit,
            model=args.model,
            resume=args.resume,
            parallel=args.parallel,
            output_file=args.output,
        )


if __name__ == "__main__":
    main()
