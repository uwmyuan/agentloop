"""
Skill Wrapper — integrates unified tracing with the NL2GPUsolver skill.

This is the main entry point for the CI/CD pipeline.
It wraps the skill with full AgentLoop instrumentation:
    - Unified dual-write tracing (Langfuse + Phoenix)
    - Shadow Git for code change tracking
    - Experience Library context injection (optional)
    - ATIF export for AgentLens compatibility
"""

from __future__ import annotations

import json
import time
import os
from pathlib import Path
from typing import Any, Optional

from tracer.unified_tracer import (
    UnifiedSpan,
    unified_trace,
    start_root_span,
    end_root_span,
    span,
)
from tracer.langfuse_tracer import TracedSolver
from tracer.shadow_git_tracker import ShadowGit


class SkillWrapper:
    """
    Wraps the NL2GPUsolver skill with full AgentLoop instrumentation.

    This is the primary harness that the CI/CD pipeline calls to evaluate
    the skill on a test problem.

    Usage:
        wrapper = SkillWrapper(baseline="D", problem_id="lp_trivial")
        result = wrapper.solve(
            nl_description="Minimize x + 2y subject to ...",
            gold={"objective": 4.0, "status": "optimal", "category": "LP"},
        )
    """

    def __init__(
        self,
        baseline: str = "D",
        problem_id: str = "",
        use_experience: bool = True,
        work_dir: Optional[str] = None,
        model: str = "gpt-4o",
    ):
        self.baseline = baseline
        self.problem_id = problem_id
        self.use_experience = use_experience
        self.work_dir = work_dir or f"./workspaces/{problem_id}_{baseline}"
        self.model = model

        # Lazy-initialized sub-components
        self._injector: Optional[Any] = None
        self._shadow: Optional[ShadowGit] = None
        self._solver: Optional[TracedSolver] = None

    # ─────────────────────────────────────────────────────────────────────
    # Public solve API
    # ─────────────────────────────────────────────────────────────────────

    def solve(self, nl_description: str, gold: dict) -> dict:
        """
        Solve a problem with full AgentLoop instrumentation.

        Args:
            nl_description: Natural language problem description
            gold:          Ground-truth expected output

        Returns:
            Full result dict including:
                - spec, code, final, verification (solver output)
                - aggregate (token/time counts)
                - evaluation (Tier 1-5 metrics)
                - shadow_diff (per-step code changes, if enabled)
        """
        category = gold.get("category", "LP")
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)

        # ── Experience injection (optional) ───────────────────────────────
        augmented_prompt = ""
        if self.use_experience:
            try:
                from experience.context_injector import ContextInjector
                injector = ContextInjector()
                augmented_prompt = injector.build_augmented_prompt(
                    base_prompt="You are an optimization expert.",
                    problem_category=category,
                )
            except Exception:
                pass  # Experience library not available — proceed without it

        # ── Shadow git for code change tracking ───────────────────────────
        self._shadow = ShadowGit(self.work_dir)

        # ── Traced solver ─────────────────────────────────────────────────
        self._solver = TracedSolver(
            baseline=self.baseline,
            problem_id=self.problem_id,
            model=self.model,
        )

        # ── Root span (trace-level metadata) ──────────────────────────────
        root_meta = {
            "baseline": self.baseline,
            "problem_id": self.problem_id,
            "category": category,
            "difficulty": gold.get("difficulty", "unknown"),
            "distribution": gold.get("distribution", "in-distribution"),
            "use_experience": self.use_experience,
            "has_augmented_prompt": bool(augmented_prompt),
            "work_dir": self.work_dir,
        }
        tags = [self.baseline, category]

        start_root_span(
            name=f"solve_{self.baseline}_{self.problem_id}",
            session_id=f"{self.baseline}_{self.problem_id}_{int(time.time())}",
            metadata=root_meta,
            tags=tags,
        )

        try:
            self._shadow.snapshot("initial")

            # ── Phase 1: Intent parsing ──────────────────────────────────
            with span("intent_parsing", phase="1") as sp:
                spec = self._solver._intent_parsing(nl_description)
                sp.update(
                    output=spec,
                    metadata={
                        "phase": "1_intent_parsing",
                        "problem_type": spec.get("problem_type", "unknown"),
                        "n_variables": spec.get("n_variables", 0),
                    },
                )
            self._shadow.snapshot("after_intent_parsing")

            # ── Phase 2: Code generation ───────────────────────────────────
            with span("code_generation", phase="2") as sp:
                code = self._solver._code_generation(spec)
                sp.update(
                    output=code[:500],
                    metadata={
                        "phase": "2_code_generation",
                        "code_lines": code.count("\n") + 1,
                        "has_scipy": "scipy" in code,
                        "has_cuopt": "cuopt" in code,
                    },
                )
            self._shadow.snapshot("after_code_generation")

            # ── Phase 3: Validation ────────────────────────────────────────
            with span("validation", phase="3") as sp:
                validation = self._solver._validate(code)
                sp.update(output=validation)
            self._shadow.snapshot("after_validation")

            # ── Phase 4-5: Execution + refinement ──────────────────────────
            result: dict[str, Any] = {"spec": spec, "code": code}
            with span("execution_loop", phase="4_5") as sp:
                result = self._solver._execute_and_refine(code, result)
                n_attempts = result.get("attempts", 0)
                for i in range(1, n_attempts + 1):
                    self._shadow.snapshot(f"after_attempt_{i}")
                final_output = result.get("final", {})
                sp.update(
                    output=final_output,
                    metadata={
                        "phase": "4_5_execution",
                        "attempts": n_attempts,
                        "final_status": final_output.get("status", "unknown"),
                    },
                )

            # ── Phase 6: Verification ─────────────────────────────────────
            with span("verification", phase="6") as sp:
                verification = self._solver._verify(result, gold)
                sp.update(
                    output=verification,
                    metadata={
                        "phase": "6_verification",
                        "passed": verification.get("all_passed", False),
                        "constraint_rate": verification.get("constraint_rate", 0.0),
                    },
                )
            self._shadow.snapshot("after_verification")

            # ── Phase 7: Score the trace ────────────────────────────────────
            final = result.get("final", {})
            obj_match = (
                abs(
                    final.get("objective", float("inf"))
                    - gold.get("objective", 0)
                )
                < 1e-3
            )
            agg = self._solver._aggregate()

            # Score via root span
            try:
                from tracer.unified_tracer import _root_span
                if _root_span is not None:
                    _root_span.score("objective_accuracy", 1.0 if obj_match else 0.0)
                    _root_span.score(
                        "first_attempt_success",
                        1.0 if result.get("attempts", 99) == 1 else 0.0,
                    )
                    _root_span.score(
                        "constraint_satisfaction",
                        verification.get("constraint_rate", 0.0),
                    )
            except Exception:
                pass

            # ── Shadow git changelog ───────────────────────────────────────
            shadow_diff: dict[str, Any] = {}
            if self._shadow is not None:
                try:
                    changelog = self._shadow.per_step_changelog()
                    shadow_diff = {
                        "total_commits": self._shadow.commit_count(),
                        "changes": [asdict(c) for c in changelog],
                    }
                    if len(changelog) >= 2:
                        last_hash = changelog[-1].commit
                        first_hash = changelog[0].commit
                        shadow_diff["full_diff"] = self._shadow.diff_between(
                            first_hash, last_hash
                        )
                except Exception:
                    pass

            return {
                # Solver output
                "spec": spec,
                "code": code,
                "final": final,
                "verification": verification,
                "attempts": result.get("attempts", 0),
                "validation": validation,
                # Aggregate metrics
                "aggregate": agg,
                # Evaluation
                "evaluation": self._solver._evaluate(result, gold),
                # Phases (full trajectory)
                "phases": self._solver.phases,
                # Shadow git
                "shadow_diff": shadow_diff,
            }

        finally:
            end_root_span()

    # ─────────────────────────────────────────────────────────────────────
    # ATIF Export
    # ─────────────────────────────────────────────────────────────────────

    def export_atif(self, result: dict, output_path: str) -> str:
        """
        Export the solve result to ATIF v1.6 JSON format.

        Args:
            result:      The result dict from solve()
            output_path: Path to write the ATIF JSON file

        Returns:
            The output_path that was written
        """
        from tracer.langfuse_to_atif import Trajectory, Step, FinalMetrics, ToolCall

        import datetime as dt
        trajectory = Trajectory(
            trajectory_id=f"{self.baseline}_{self.problem_id}",
            session_id=f"{self.baseline}_{self.problem_id}",
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            engine="nl2gpu-skill-wrapper",
            extra={
                "baseline": self.baseline,
                "problem_id": self.problem_id,
                "category": result.get("spec", {}).get("problem_type", "unknown"),
            },
        )

        # Convert phases to ATIF steps
        for phase in result.get("phases", []):
            step = Step(
                step_id=phase.get("phase", "unknown"),
                source="system" if "attempt" in phase.get("phase", "") else "agent",
                message="",
                tool_calls=[
                    ToolCall(
                        tool_name=phase.get("phase", "unknown"),
                        arguments=phase.get("input", {}),
                        result=phase.get("output"),
                        duration_ms=round(phase.get("elapsed_s", 0) * 1000, 1)
                        if phase.get("elapsed_s")
                        else None,
                    )
                ]
                if phase.get("phase") in ("intent_parsing", "code_generation")
                else [],
                observation=phase.get("stdout") or phase.get("stderr") or "",
                metrics={
                    k: v
                    for k, v in phase.items()
                    if k in ("tokens_in", "tokens_out", "elapsed_s")
                },
            )
            trajectory.steps.append(step)

        agg = result.get("aggregate", {})
        trajectory.final_metrics = FinalMetrics(
            total_input_tokens=agg.get("total_input_tokens", 0),
            total_output_tokens=agg.get("total_output_tokens", 0),
            total_cost=agg.get("total_cost_usd", 0.0),
            step_count=len(trajectory.steps),
            wall_clock_s=agg.get("wall_clock_s"),
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(trajectory.__dict__, f, indent=2, default=str, ensure_ascii=False)

        return output_path


def asdict(obj):
    """Recursively convert dataclass to dict (compatible helper)."""
    import dataclasses
    if dataclasses.is_dataclass(obj):
        result = {}
        for k, v in dataclasses.asdict(obj).items():
            result[k] = asdict(v)
        return result
    elif isinstance(obj, dict):
        return {k: asdict(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [asdict(v) for v in obj]
    else:
        return obj
