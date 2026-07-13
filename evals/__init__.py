"""
AgentLoop Phoenix Evaluators.

Provides agent-as-a-judge evaluation using Phoenix's experiments API.
Phoenix's evaluation layer uses LLM-based judges to assess trajectory quality.

Evaluators:
    Tier 1 →  ObjectiveAccuracyEvaluator     (exact match + epsilon tolerance)
    Tier 1 →  ConstraintSatisfactionEvaluator (plugs solution into constraints)
    Tier 2 →  FirstAttemptSuccessEvaluator   (did it work on first try?)
    Tier 2 →  StatusMatchEvaluator           (optimal/feasible/infeasible match)
    Tier 3 →  EfficiencyEvaluator           (tokens, cost, wall time)
    Tier 4 →  CodeQualityEvaluator           (AST validity, error categories)
    Tier 5 →  CraftednessEvaluator           (intent→code signal alignment)

Each evaluator returns a score dict compatible with Phoenix experiments API.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Evaluator base
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvaluationResult:
    """Result from a single evaluator."""
    evaluator: str
    score: float          # 0.0–1.0 or any float
    passed: bool          # threshold-based pass/fail
    details: dict[str, Any]
    comment: str = ""


class Evaluator:
    """Base class for all evaluators."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        raise NotImplementedError

    def __call__(self, result: dict, gold: dict) -> EvaluationResult:
        return self.evaluate(result, gold)


# ─────────────────────────────────────────────────────────────────────────────
# Tier 1: Correctness Evaluators
# ─────────────────────────────────────────────────────────────────────────────

class ObjectiveAccuracyEvaluator(Evaluator):
    """
    Tier 1 — Exact/approximate match of objective value.

    Score 1.0 if |agent_obj - gold_obj| / |gold_obj| <= epsilon.
    epsilon default = 1e-3 (exact match).
    """

    def __init__(self, threshold: float = 0.5, epsilon: float = 1e-3):
        super().__init__(threshold)
        self.epsilon = epsilon

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        agent_obj = result.get("final", {}).get("objective")
        gold_obj = gold.get("objective")

        if agent_obj is None or gold_obj is None:
            return EvaluationResult(
                evaluator="objective_accuracy",
                score=0.0,
                passed=False,
                details={"agent_objective": agent_obj, "gold_objective": gold_obj},
                comment="no_objective",
            )

        if gold_obj == 0:
            diff = abs(agent_obj)
        else:
            diff = abs(agent_obj - gold_obj) / abs(gold_obj)

        score = 1.0 if diff <= self.epsilon else max(0.0, 1.0 - diff)
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="objective_accuracy",
            score=round(score, 6),
            passed=passed,
            details={
                "agent_objective": agent_obj,
                "gold_objective": gold_obj,
                "relative_error": round(diff, 6),
                "epsilon": self.epsilon,
            },
            comment=f"error={diff:.4e}",
        )


class ConstraintSatisfactionEvaluator(Evaluator):
    """
    Tier 1 — Post-hoc constraint satisfaction.

    Plugs the agent's solution into each constraint independently
    (never trust the agent's self-reported status).
    """

    def __init__(self, threshold: float = 1.0, tolerance: float = 1e-6):
        super().__init__(threshold)
        self.tolerance = tolerance

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        import numpy as np

        solution = result.get("final", {}).get("solution", [])
        constraints = gold.get("constraints", [])
        verification = result.get("verification", {})

        # Use our own independent check
        if not solution or not constraints:
            return EvaluationResult(
                evaluator="constraint_satisfaction",
                score=1.0,
                passed=True,
                details={"note": "no_constraints"},
                comment="trivial",
            )

        try:
            x = np.array(solution)
        except (TypeError, ValueError):
            return EvaluationResult(
                evaluator="constraint_satisfaction",
                score=0.0,
                passed=False,
                details={"note": "invalid_solution_format"},
                comment="solution_parse_error",
            )

        satisfied = 0
        details_list = []
        for i, (coeffs, rhs, sense) in enumerate(constraints):
            try:
                lhs = float(np.dot(np.array(coeffs), x))
            except Exception:
                lhs = float("nan")

            if sense == "<=":
                ok = lhs <= rhs + self.tolerance
            elif sense == ">=":
                ok = lhs >= rhs - self.tolerance
            elif sense == "==":
                ok = abs(lhs - rhs) < self.tolerance
            else:
                ok = True

            if ok:
                satisfied += 1
            details_list.append({"idx": i, "lhs": lhs, "rhs": rhs, "sense": sense, "ok": ok})

        rate = satisfied / len(constraints) if constraints else 1.0
        passed = rate >= self.threshold

        # Compare with agent's own verification
        agent_rate = verification.get("constraint_rate", -1.0)
        if agent_rate >= 0 and abs(agent_rate - rate) > 0.01:
            comment = f"verification_mismatch (agent={agent_rate:.2f}, ours={rate:.2f})"
        else:
            comment = f"satisfied={satisfied}/{len(constraints)}"

        return EvaluationResult(
            evaluator="constraint_satisfaction",
            score=round(rate, 6),
            passed=passed,
            details={
                "satisfied": satisfied,
                "total": len(constraints),
                "rate": round(rate, 6),
                "constraints": details_list,
                "agent_verification_rate": agent_rate,
            },
            comment=comment,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tier 2: Efficiency / First-Attempt Evaluators
# ─────────────────────────────────────────────────────────────────────────────

class FirstAttemptSuccessEvaluator(Evaluator):
    """
    Tier 2 — Did the solver succeed on the first compilation attempt?
    """

    def __init__(self, threshold: float = 0.5):
        super().__init__(threshold)

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        attempts = result.get("attempts", 99)
        first_success = attempts == 1
        score = 1.0 if first_success else 0.0
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="first_attempt_success",
            score=score,
            passed=passed,
            details={"attempts": attempts},
            comment=f"attempts={attempts}",
        )


class StatusMatchEvaluator(Evaluator):
    """
    Tier 2 — Did the solver report the correct status?

    Valid statuses: optimal, infeasible, unbounded, feasible,
                   max_refinements_exceeded, runtime_error, unknown
    """

    def __init__(self, threshold: float = 0.5):
        super().__init__(threshold)

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        agent_status = result.get("final", {}).get("status", "unknown")
        gold_status = gold.get("status", "unknown")

        match = agent_status == gold_status
        score = 1.0 if match else 0.0
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="status_match",
            score=score,
            passed=passed,
            details={"agent_status": agent_status, "gold_status": gold_status},
            comment=f"agent={agent_status} vs gold={gold_status}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tier 3: Cost / Token Efficiency
# ─────────────────────────────────────────────────────────────────────────────

class EfficiencyEvaluator(Evaluator):
    """
    Tier 3 — Token and cost efficiency.

    Uses the aggregate metrics from the solver run.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        max_tokens: int = 50000,
        max_cost: float = 5.0,
        max_time: float = 120.0,
    ):
        super().__init__(threshold)
        self.max_tokens = max_tokens
        self.max_cost = max_cost
        self.max_time = max_time

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        agg = result.get("aggregate", {})
        tokens = agg.get("total_tokens", 0)
        cost = agg.get("total_cost_usd", 0.0)
        wall_time = agg.get("wall_clock_s", 0.0)
        llm_calls = agg.get("total_llm_calls", 0)

        token_score = max(0.0, 1.0 - tokens / self.max_tokens)
        cost_score = max(0.0, 1.0 - cost / self.max_cost)
        time_score = max(0.0, 1.0 - wall_time / self.max_time)

        score = (token_score + cost_score + time_score) / 3.0
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="efficiency",
            score=round(score, 6),
            passed=passed,
            details={
                "total_tokens": tokens,
                "token_score": round(token_score, 4),
                "total_cost_usd": round(cost, 6),
                "cost_score": round(cost_score, 4),
                "wall_clock_s": round(wall_time, 3),
                "time_score": round(time_score, 4),
                "llm_calls": llm_calls,
            },
            comment=f"tokens={tokens} cost=${cost:.4f} time={wall_time:.1f}s",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tier 4: Code Quality Evaluators
# ─────────────────────────────────────────────────────────────────────────────

class CodeQualityEvaluator(Evaluator):
    """
    Tier 4 — Static code quality analysis.

    Checks: AST validity, error-free compilation, absence of common mistakes.
    """

    def __init__(self, threshold: float = 0.5):
        super().__init__(threshold)

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        code = result.get("code", "")
        validation = result.get("validation", {})
        compilation = result.get("phases", [])
        errors: list[dict] = []

        # Check AST validity
        ast_ok = validation.get("passed", False)

        # Check for common import errors
        import_errors = [
            e for phase in compilation
            for e in ([phase.get("stderr", "")] if "importerror" in phase.get("error_category", "").lower() else [])
        ]

        # Check for scipy usage
        has_scipy = "scipy.optimize" in code
        has_cplex = "cplex" in code or "docplex" in code
        has_appropriate_solver = has_scipy or has_cplex

        # Check code length (sanity — too short = likely placeholder)
        n_lines = code.count("\n") + 1
        length_ok = 5 <= n_lines <= 500

        # Score components
        ast_score = 1.0 if ast_ok else 0.0
        solver_score = 1.0 if has_appropriate_solver else 0.5  # Partial credit
        length_score = 1.0 if length_ok else 0.0
        error_score = max(0.0, 1.0 - len(import_errors) * 0.3)

        score = (ast_score * 0.4 + solver_score * 0.3 + length_score * 0.1 + error_score * 0.2)
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="code_quality",
            score=round(score, 6),
            passed=passed,
            details={
                "ast_valid": ast_ok,
                "has_scipy": has_scipy,
                "has_cplex": has_cplex,
                "n_lines": n_lines,
                "length_ok": length_ok,
                "import_errors": import_errors,
                "scores": {
                    "ast": round(ast_score, 3),
                    "solver": round(solver_score, 3),
                    "length": round(length_score, 3),
                    "error_free": round(error_score, 3),
                },
            },
            comment=f"ast={ast_ok} lines={n_lines}",
        )


class ErrorCategoryEvaluator(Evaluator):
    """
    Tier 4 — Error category analysis.

    Classifies the types of errors encountered and scores based on
    whether they are correctable vs fundamental failures.
    """

    CATEGORIES = {
        "syntax_error":          0.0,   # Never correctable on retry
        "import_error":           0.1,   # Rarely correctable
        "dimension_mismatch":     0.3,   # Usually correctable
        "type_error":             0.2,   # Correctable with error context
        "value_error":            0.4,   # Often correctable
        "api_error":              0.5,   # Sometimes correctable
        "timeout":                0.6,   # Often correctable with better code
        "status_mismatch":        0.7,   # Easily correctable
        "none":                   1.0,   # No errors
        "unknown_error":          0.3,   # Depends
        "unbounded":              0.5,   # Problem-dependent
        "infeasible":            0.5,   # Problem-dependent
    }

    def __init__(self, threshold: float = 0.3):
        super().__init__(threshold)

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        phases = result.get("phases", [])
        attempts = result.get("attempts", 0)

        # Extract error categories from execution attempts
        error_categories = [
            phase.get("error_category", "none")
            for phase in phases
            if "attempt" in phase.get("phase", "")
        ]

        # Weight errors by recency (most recent error is most informative)
        total_score = 0.0
        weights = 0.0
        for i, cat in enumerate(error_categories):
            weight = 1.0 / (i + 1)  # Later attempts weighted more
            score = self.CATEGORIES.get(cat, self.CATEGORIES["unknown_error"])
            total_score += score * weight
            weights += weight

        avg_score = total_score / weights if weights > 0 else 1.0
        passed = avg_score >= self.threshold

        return EvaluationResult(
            evaluator="error_category",
            score=round(avg_score, 6),
            passed=passed,
            details={
                "error_categories": error_categories,
                "attempts": attempts,
                "scores_per_attempt": [
                    round(self.CATEGORIES.get(c, 0.3), 3)
                    for c in error_categories
                ],
            },
            comment=f"errors={error_categories[-1] if error_categories else 'none'}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tier 5: Craftedness / Generalization Evaluators
# ─────────────────────────────────────────────────────────────────────────────

class CraftednessEvaluator(Evaluator):
    """
    Tier 5 — Did the solver correctly identify problem signals?

    Checks whether the spec's problem_type matches the gold's category,
    and whether the solver chose an appropriate solver method.
    """

    PROBLEM_TYPE_SIGNALS = {
        "LP":        ["scipy.optimize.linprog", "linprog", "minimize", "maximize"],
        "MILP":      ["scipy.optimize.milp", "milp", "binary", "integer"],
        "QP":        ["quadratic", "qp", "minimize.*\\^2", "portfolio"],
        "NLP":       ["minimize.*x\\*y", "nonlinear", "nlp", "gradient"],
        "TSP":       ["tsp", "permutation", "vehicle"],
        "VRP":       ["vrp", "routing", "vehicle"],
        "SOCP":      ["socp", "second-order cone"],
        "SDP":       ["sdp", "semidefinite"],
    }

    def __init__(self, threshold: float = 0.5):
        super().__init__(threshold)

    def evaluate(self, result: dict, gold: dict) -> EvaluationResult:
        spec = result.get("spec", {})
        code = result.get("code", "")
        gold_type = gold.get("problem_type", gold.get("category", "LP"))

        # Check spec problem type match
        spec_type = spec.get("problem_type", "unknown")
        type_match = spec_type.lower().replace("-", "").replace("_", "") == gold_type.lower().replace("-", "").replace("_", "")

        # Check solver method appropriateness
        code_lower = code.lower()
        solver_matches = []
        for ptype, signals in self.PROBLEM_TYPE_SIGNALS.items():
            for sig in signals:
                if re.search(sig, code_lower, re.IGNORECASE):
                    solver_matches.append(ptype)
                    break

        # Appropriate if gold type is in matches
        solver_appropriate = gold_type in solver_matches

        # Score: spec accuracy (40%) + solver appropriateness (60%)
        spec_score = 1.0 if type_match else 0.0
        solver_score = 1.0 if solver_appropriate else 0.5
        score = 0.4 * spec_score + 0.6 * solver_score
        passed = score >= self.threshold

        return EvaluationResult(
            evaluator="craftedness",
            score=round(score, 6),
            passed=passed,
            details={
                "spec_problem_type": spec_type,
                "gold_problem_type": gold_type,
                "type_match": type_match,
                "solver_matches": solver_matches,
                "solver_appropriate": solver_appropriate,
            },
            comment=f"spec={spec_type} gold={gold_type} match={type_match}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Phoenix Experiments API integration
# ─────────────────────────────────────────────────────────────────────────────

def run_phoenix_evaluation(
    result: dict,
    gold: dict,
    thresholds: Optional[dict[str, float]] = None,
) -> dict[str, EvaluationResult]:
    """
    Run all Phoenix evaluators against a single result.

    Args:
        result:     The solver result dict
        gold:       The gold standard dict
        thresholds: Optional per-evaluator thresholds override

    Returns:
        Dict mapping evaluator name -> EvaluationResult
    """
    if thresholds is None:
        thresholds = {}

    evaluators = [
        ("objective_accuracy",      ObjectiveAccuracyEvaluator(threshold=thresholds.get("objective_accuracy", 0.9))),
        ("constraint_satisfaction", ConstraintSatisfactionEvaluator(threshold=thresholds.get("constraint_satisfaction", 1.0))),
        ("first_attempt_success",   FirstAttemptSuccessEvaluator(threshold=thresholds.get("first_attempt_success", 0.6))),
        ("status_match",            StatusMatchEvaluator(threshold=thresholds.get("status_match", 0.5))),
        ("efficiency",              EfficiencyEvaluator(threshold=thresholds.get("efficiency", 0.5))),
        ("code_quality",            CodeQualityEvaluator(threshold=thresholds.get("code_quality", 0.5))),
        ("error_category",           ErrorCategoryEvaluator(threshold=thresholds.get("error_category", 0.3))),
        ("craftedness",             CraftednessEvaluator(threshold=thresholds.get("craftedness", 0.5))),
    ]

    results: dict[str, EvaluationResult] = {}
    for name, evaluator in evaluators:
        results[name] = evaluator.evaluate(result, gold)

    return results


def format_phoenix_experiment_row(
    results: dict[str, EvaluationResult],
    problem_id: str,
    baseline: str,
) -> dict:
    """
    Format evaluation results for Phoenix experiments API.

    Returns a dict compatible with Phoenix's experiment row format.
    """
    row = {
        "problem_id": problem_id,
        "baseline": baseline,
    }
    for name, result in results.items():
        row[f"score_{name}"] = result.score
        row[f"passed_{name}"] = result.passed
    return row
