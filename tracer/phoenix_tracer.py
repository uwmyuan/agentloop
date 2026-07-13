"""
Arize Phoenix tracer for deep span-level evaluation.

Phoenix runs alongside Langfuse, capturing the same LLM calls but with
deeper span-level analysis including cost tracking and evaluation spans.

This module provides the Phoenix-specific instrumentation layer.
Dual-write is handled by unified_tracer.py.
"""

from __future__ import annotations

import os
from typing import Any, Optional

_phoenix_initialized = False


def _ensure_phoenix():
    """Ensure Phoenix is initialized (lazy import)."""
    global _phoenix_initialized
    if _phoenix_initialized:
        return True

    try:
        import phoenix as px
        from phoenix.otel import register
        from openinference.semconv.resource import ResourceAttributes

        # Configure Phoenix collector endpoint
        endpoint = os.environ.get(
            "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"
        )
        os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = endpoint

        # Register OTEL tracer
        register(
            project_name="nl2gpu-solver",
            auto_instrument=False,  # Manual per-span instrumentation
        )

        # Set resource attributes for filtering
        resource_attrs = {
            ResourceAttributes.PROJECT_NAME: "nl2gpu-solver",
            ResourceAttributes.AGENTLOOP_VERSION: "1.0.0",
        }

        _phoenix_initialized = True
        return True
    except ImportError:
        return False


class PhoenixTracedSolver:
    """
    Phoenix-instrumented solver for deep evaluation.

    This class provides Phoenix-specific span attributes and evaluation
    annotations that complement Langfuse's trace-level view with
    Phoenix's span-level cost and evaluation granularity.

    Phoenix evaluation itself is handled by evals/phoenix_evaluators.py
    via the Phoenix experiments API.
    """

    def __init__(self, baseline: str = "D", problem_id: str = ""):
        self.baseline = baseline
        self.problem_id = problem_id
        self._available = _ensure_phoenix()

    def span_attrs(self, phase: str, metadata: dict[str, Any]) -> dict[str, Any]:
        """
        Build Phoenix span attributes for a given phase.

        Phoenix uses OpenInference span attributes conventions.
        These attributes are stored on the Phoenix span for
        later evaluation and filtering.

        Args:
            phase:    Phase name (1_intent_parsing, 2_code_generation, etc.)
            metadata: Dict of metadata from the solver

        Returns:
            Dict of span attributes compatible with OpenInference conventions
        """
        base = {
            "agentloop.phase": phase,
            "agentloop.baseline": self.baseline,
            "agentloop.problem_id": self.problem_id,
        }

        if phase == "1_intent_parsing":
            base.update({
                "agentloop.spec_problem_type": metadata.get("problem_type", ""),
                "agentloop.n_variables": metadata.get("n_variables", 0),
                "agentloop.n_constraints": metadata.get("n_constraints", 0),
            })

        elif phase == "2_code_generation":
            base.update({
                "agentloop.code_lines": metadata.get("code_lines", 0),
                "agentloop.has_scipy": metadata.get("has_scipy", False),
                "agentloop.has_cuopt": metadata.get("has_cuopt", False),
            })

        elif phase.startswith("execution_attempt"):
            base.update({
                "agentloop.exit_code": metadata.get("exit_code", -1),
                "agentloop.error_category": metadata.get("error_category", "none"),
                "agentloop.elapsed_s": metadata.get("elapsed_s", 0.0),
            })

        elif phase.startswith("refinement"):
            base.update({
                "agentloop.fix_applied": metadata.get("fix_applied", ""),
                "agentloop.error_category": metadata.get("error_category", ""),
            })

        elif phase == "6_verification":
            base.update({
                "agentloop.verification_passed": metadata.get("passed", False),
                "agentloop.constraint_rate": metadata.get("constraint_rate", 0.0),
            })

        return base

    def evaluate_span(
        self,
        span_name: str,
        input_data: Any,
        output_data: Any,
        span_attributes: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Record a span evaluation result for later Phoenix experiment scoring.

        This does NOT run the Phoenix experiments API (that's done by
        evals/phoenix_evaluators.py). This just prepares evaluation
        metadata that will be associated with the span.

        Returns:
            Dict of evaluation results keyed by evaluator name
        """
        if not self._available:
            return {}

        # Evaluation results are stored as span attributes in Phoenix
        eval_attrs = {
            f"eval.{name}": value
            for name, value in span_attributes.items()
            if name.startswith("agentloop.eval_")
        }
        return eval_attrs
