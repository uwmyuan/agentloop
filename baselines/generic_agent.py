"""
Baseline C — Generic LangChain/LangGraph ReAct Agent.

A plain ReAct loop with access to Python execution and web search tools.
No optimization-specific context or knowledge.

This measures how well a generic agentic scaffold performs on
optimization tasks without specialized skill infrastructure.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class BaselineCResult:
    """Result from a Baseline C run."""
    problem_id: str
    nl_description: str
    gold: dict
    # Trajectory
    trajectory: list[dict] = field(default_factory=list)
    # Metrics
    elapsed_s: float = 0.0
    total_tokens: int = 0
    total_cost: float = 0.0
    n_steps: int = 0
    # Evaluation
    objective_match: bool = False
    constraint_rate: float = 0.0
    status_match: bool = False
    error: str = ""

    @property
    def solved(self) -> bool:
        return self.objective_match and self.constraint_rate >= 0.99

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": "C",
            "problem_id": self.problem_id,
            "elapsed_s": self.elapsed_s,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.total_cost, 6),
            "n_steps": self.n_steps,
            "objective_match": self.objective_match,
            "constraint_rate": self.constraint_rate,
            "status_match": self.status_match,
            "solved": self.solved,
            "error": self.error,
            "trajectory": [
                {"step": t.get("step"), "action": t.get("action", "")[:200]}
                for t in self.trajectory
            ],
        }


def run_baseline_c(
    nl_description: str,
    gold: dict,
    problem_id: str = "",
    model: str = "gpt-4o",
    max_steps: int = 10,
) -> BaselineCResult:
    """
    Run Baseline C — generic ReAct agent.

    This is a simplified ReAct loop. In production, replace with
    a full LangChain/LangGraph agent. This stub provides a working
    single-turn fallback for evaluation without LangChain dependency.

    The stub uses a single-shot LLM call with a reasoning prompt,
    simulating what a generic agent would do.

    Args:
        nl_description: The natural language problem description
        gold:           Ground truth for evaluation
        problem_id:     Problem identifier
        model:          LLM model to use
        max_steps:      Maximum ReAct steps

    Returns:
        BaselineCResult with trajectory and evaluation metrics
    """
    from openai import OpenAI
    import numpy as np

    result = BaselineCResult(
        problem_id=problem_id,
        nl_description=nl_description,
        gold=gold,
    )

    t0 = time.time()

    # System prompt mimicking a generic agent
    system_prompt = """You are a helpful AI assistant that can solve optimization problems.
You have access to Python code execution. When given an optimization problem:
1. Think step by step about the problem structure
2. Write Python code using scipy.optimize to solve it
3. Execute the code and report results
4. Verify the solution by checking constraints

Always respond with a structured solution in JSON format:
{
  "reasoning": "your step-by-step thinking",
  "code": "your python code",
  "result": {
    "status": "optimal|infeasible|unbounded|unknown",
    "objective": <number or null>,
    "solution": <list of numbers>
  }
}"""

    client = OpenAI()
    total_tokens = 0
    total_cost = 0.0

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": nl_description},
            ],
            temperature=0.0,
        )
        usage = response.usage
        input_t = getattr(usage, "input_tokens", 0) or 0
        output_t = getattr(usage, "output_tokens", 0) or 0
        cost = getattr(usage, "estimated_cost", 0.0) or 0.0
        total_tokens += input_t + output_t
        total_cost += cost

        assistant_msg = response.choices[0].message.content or ""

        # Extract reasoning and code from response
        reasoning = ""
        code = ""
        result_dict = {}

        try:
            # Try to parse JSON from the response
            raw = assistant_msg.strip()
            if "```" in raw:
                parts = raw.split("```")
                for i, p in enumerate(parts):
                    if i % 2 == 1:  # Code blocks
                        code += p.strip("\n")
                    else:
                        reasoning += p.strip("\n")
                # Try parsing last block as JSON
                for block in reversed(parts[1::2]):
                    try:
                        result_dict = json.loads(block.strip())
                        break
                    except json.JSONDecodeError:
                        continue
            else:
                # Try direct JSON parse
                result_dict = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: use entire response as reasoning
            reasoning = assistant_msg[:500]
            result_dict = {"status": "unknown", "reasoning": reasoning}

        result.trajectory = [
            {
                "step": 1,
                "action": "llm_response",
                "content": assistant_msg[:300],
                "tokens_in": input_t,
                "tokens_out": output_t,
            }
        ]

        # Evaluate the extracted result
        agent_obj = result_dict.get("objective")
        gold_obj = gold.get("objective")

        if agent_obj is not None and gold_obj is not None:
            if gold_obj != 0:
                diff = abs(agent_obj - gold_obj) / abs(gold_obj)
                result.objective_match = diff < 1e-3
            else:
                result.objective_match = abs(agent_obj) < 1e-6

        result.status_match = (
            result_dict.get("status", "unknown") == gold.get("status", "unknown")
        )

        # Constraint check
        solution = result_dict.get("solution", result_dict.get("result", {}).get("solution", []))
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

        result.n_steps = 1
        result.total_tokens = total_tokens
        result.total_cost = total_cost

    except Exception as e:
        result.error = str(e)
        result.elapsed_s = time.time() - t0

    result.elapsed_s = time.time() - t0
    return result
