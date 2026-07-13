"""
AgentLoop Baselines Module.

Implements the 4 baseline methods from the AgentLoop evaluation framework:
    Baseline B  →  Direct LLM API call (no skill, no tooling)
    Baseline C  →  Generic LangChain/LangGraph ReAct agent
    Baseline D  →  NL2GPUsolver skill (current implementation)
    Baseline E  →  NL2GPUsolver + Experience Library context injection

Each baseline produces a result dict compatible with the AgentLoop evaluators.
"""

from baselines.run_baseline import run_all_baselines, run_single_baseline

__all__ = [
    "run_all_baselines",
    "run_single_baseline",
]
