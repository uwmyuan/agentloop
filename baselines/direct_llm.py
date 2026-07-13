"""
Baseline B — Direct LLM API Call.

Zero instrumentation. A single LLM call to solve the problem end-to-end.
No tools, no code execution, no skill context.

This establishes the absolute floor: what can a raw LLM do without any
optimization infrastructure?
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

SYSTEM_PROMPT = """You are an expert optimization solver. Given a problem description,
respond with ONLY a JSON object in this exact format:
{
  "status": "optimal|infeasible|unbounded|unknown",
  "objective": <number or null>,
  "solution": <list of numbers or empty list>,
  "method": "direct_llm",
  "reasoning": "<brief explanation>"
}
Do not include any text outside the JSON object."""


@dataclass
class BaselineBResult:
    """Result from a Baseline B run."""
    problem_id: str
    nl_description: str
    gold: dict
    # Response
    llm_response: str = ""
    parsed_response: dict = field(default_factory=dict)
    # Metrics
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # Evaluation
    objective_match: bool = False
    constraint_rate: float = 0.0
    status_match: bool = False

    @property
    def solved(self) -> bool:
        return self.objective_match and self.constraint_rate >= 0.99

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": "B",
            "problem_id": self.problem_id,
            "nl_description": self.nl_description,
            "llm_response": self.llm_response[:500],
            "parsed_response": self.parsed_response,
            "elapsed_s": self.elapsed_s,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "objective_match": self.objective_match,
            "constraint_rate": self.constraint_rate,
            "status_match": self.status_match,
            "solved": self.solved,
        }


def run_baseline_b(
    nl_description: str,
    gold: dict,
    problem_id: str = "",
    model: str = "gpt-4o",
) -> BaselineBResult:
    """
    Run Baseline B — direct LLM with no tooling.

    Args:
        nl_description: The natural language problem description
        gold:           Ground truth for evaluation
        problem_id:     Problem identifier
        model:          LLM model to use

    Returns:
        BaselineBResult with parsed response and evaluation metrics
    """
    from openai import OpenAI
    import numpy as np

    client = OpenAI()
    t0 = time.time()

    result = BaselineBResult(
        problem_id=problem_id,
        nl_description=nl_description,
        gold=gold,
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": nl_description},
            ],
            temperature=0.0,
        )
        result.elapsed_s = time.time() - t0

        usage = response.usage
        result.input_tokens = getattr(usage, "input_tokens", 0) or 0
        result.output_tokens = getattr(usage, "output_tokens", 0) or 0
        result.cost_usd = getattr(usage, "estimated_cost", 0.0) or 0.0
        result.llm_response = response.choices[0].message.content or ""

        # Parse JSON response
        raw = result.llm_response.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            if len(parts) >= 3:
                raw = parts[1]
                raw = raw.lstrip("json\n")
        try:
            result.parsed_response = json.loads(raw)
        except json.JSONDecodeError:
            result.parsed_response = {"status": "unknown", "raw": raw}

        # Evaluate
        agent_obj = result.parsed_response.get("objective")
        gold_obj = gold.get("objective")
        if agent_obj is not None and gold_obj is not None and gold_obj != 0:
            diff = abs(agent_obj - gold_obj) / abs(gold_obj)
            result.objective_match = diff < 1e-3
        elif agent_obj is not None and gold_obj is not None and gold_obj == 0:
            result.objective_match = abs(agent_obj) < 1e-6

        result.status_match = (
            result.parsed_response.get("status", "unknown")
            == gold.get("status", "unknown")
        )

        # Constraint check
        solution = result.parsed_response.get("solution", [])
        constraints = gold.get("constraints", [])
        if solution and constraints:
            try:
                x = np.array(solution)
                sat = 0
                for coeffs, rhs, sense in constraints:
                    lhs = float(np.dot(np.array(coeffs), x))
                    if sense == "<=" and lhs <= rhs + 1e-6:
                        sat += 1
                    elif sense == ">=" and lhs >= rhs - 1e-6:
                        sat += 1
                    elif sense == "==" and abs(lhs - rhs) < 1e-6:
                        sat += 1
                result.constraint_rate = sat / len(constraints)
            except Exception:
                result.constraint_rate = 0.0
        else:
            result.constraint_rate = 1.0 if not constraints else 0.0

    except Exception as e:
        result.parsed_response = {"status": "error", "error": str(e)}
        result.elapsed_s = time.time() - t0

    return result
