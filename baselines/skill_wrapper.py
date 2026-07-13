"""
Baseline D — NL2GPUsolver Skill Wrapper (instrumented).

Wraps the skill with full AgentLoop tracing.
This is the instrumented version of the skill being evaluated.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class BaselineDResult:
    """Result from a Baseline D run."""
    problem_id: str
    nl_description: str
    gold: dict
    # Full result from skill wrapper
    raw_result: dict = field(default_factory=dict)
    # Evaluation
    objective_match: bool = False
    constraint_rate: float = 0.0
    status_match: bool = False
    first_attempt_success: bool = False
    # Aggregate
    total_tokens: int = 0
    total_cost: float = 0.0
    elapsed_s: float = 0.0
    error: str = ""

    @property
    def solved(self) -> bool:
        return self.objective_match and self.constraint_rate >= 0.99

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": "D",
            "problem_id": self.problem_id,
            "raw_result": {
                "spec": str(self.raw_result.get("spec", {}))[:200],
                "verification": self.raw_result.get("verification", {}),
                "attempts": self.raw_result.get("attempts", 0),
            },
            "objective_match": self.objective_match,
            "constraint_rate": self.constraint_rate,
            "status_match": self.status_match,
            "first_attempt_success": self.first_attempt_success,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.total_cost, 6),
            "elapsed_s": self.elapsed_s,
            "solved": self.solved,
            "error": self.error,
        }


def run_baseline_d(
    nl_description: str,
    gold: dict,
    problem_id: str = "",
    use_experience: bool = False,
    model: str = "gpt-4o",
) -> BaselineDResult:
    """
    Run Baseline D — NL2GPUsolver skill with AgentLoop tracing.

    This uses the SkillWrapper from tracer/skill_wrapper.py.

    Args:
        nl_description: The natural language problem description
        gold:           Ground truth for evaluation
        problem_id:     Problem identifier
        use_experience: If True, use Experience Library context injection
        model:          LLM model to use

    Returns:
        BaselineDResult with full evaluation
    """
    result = BaselineDResult(
        problem_id=problem_id,
        nl_description=nl_description,
        gold=gold,
    )

    t0 = time.time()

    try:
        from tracer.skill_wrapper import SkillWrapper

        wrapper = SkillWrapper(
            baseline="D",
            problem_id=problem_id,
            use_experience=use_experience,
            model=model,
        )

        raw = wrapper.solve(nl_description, gold)
        result.raw_result = raw

        agg = raw.get("aggregate", {})
        verification = raw.get("verification", {})
        final = raw.get("final", {})

        # Evaluation
        agent_obj = final.get("objective")
        gold_obj = gold.get("objective")

        if agent_obj is not None and gold_obj is not None:
            if gold_obj != 0:
                diff = abs(agent_obj - gold_obj) / abs(gold_obj)
                result.objective_match = diff < 1e-3
            else:
                result.objective_match = abs(agent_obj) < 1e-6
        else:
            result.objective_match = False

        result.constraint_rate = verification.get("constraint_rate", 0.0)
        result.status_match = final.get("status") == gold.get("status", "unknown")
        result.first_attempt_success = raw.get("attempts", 99) == 1
        result.total_tokens = agg.get("total_tokens", 0)
        result.total_cost = agg.get("total_cost_usd", 0.0)

    except Exception as e:
        result.error = str(e)
        import traceback
        result.raw_result = {"error": str(e), "traceback": traceback.format_exc()}

    result.elapsed_s = time.time() - t0
    return result
