"""
Langfuse-specific tracer for NL2GPUsolver.

Wraps each skill phase as a traced observation span.
Integrates with the UnifiedSpan for dual-backend writes.

Key features:
    - Per-phase span naming (intent_parsing, code_generation, etc.)
    - Token and latency metadata on every generation
    - Automatic score attachment on trace completion
    - Session grouping for problem-level filtering
"""

from __future__ import annotations

import os
import time
import json
import subprocess
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

# Langfuse client — lazy import so the module loads even if Langfuse is unavailable
_langfuse = None

def _get_lf():
    global _langfuse
    if _langfuse is None:
        try:
            from langfuse import get_client
            _langfuse = get_client()
        except ImportError:
            raise ImportError(
                "langfuse is not installed. Run: pip install langfuse"
            )
    return _langfuse


# ─────────────────────────────────────────────────────────────────────────────
# Score thresholds (for CI/CD regression gate)
# ─────────────────────────────────────────────────────────────────────────────

THRESHOLDS = {
    "objective_accuracy":       0.90,
    "formulation_correctness":  0.85,
    "first_attempt_success":    0.60,
    "ood_success_rate":         0.50,
}


# ─────────────────────────────────────────────────────────────────────────────
# TracedSolver — wraps the NL2GPUsolver skill with Langfuse tracing
# ─────────────────────────────────────────────────────────────────────────────

class TracedSolver:
    """
    Wrap the NL2GPUsolver skill with Langfuse tracing.

    Each of the 7 phases becomes a named span in the Langfuse trace,
    enabling phase-level latency analysis, token accounting, and
    per-phase error classification.

    Example:
        solver = TracedSolver(baseline="D", problem_id="lp_trivial")
        result = solver.solve(
            nl_description="Minimize x + 2y subject to ...",
            gold={"objective": 4.0, "status": "optimal"},
        )
    """

    def __init__(
        self,
        baseline: str = "D",
        problem_id: str = "",
        model: str = "gpt-4o",
    ):
        self.baseline = baseline
        self.problem_id = problem_id
        self.model = model
        self.session_id = f"{baseline}_{problem_id}_{int(time.time())}"

        # Accumulators for aggregate reporting
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cost: float = 0.0
        self.llm_call_count: int = 0

        # Accumulators for evaluation
        self.attempts: int = 0
        self.phases: list[dict] = []

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def solve(self, nl_description: str, gold: dict) -> dict:
        """
        Full solve pipeline — one trace per problem attempt.

        Args:
            nl_description: Natural language problem description
            gold:          Ground-truth expected output
                           (objective, status, solution, constraints, etc.)

        Returns:
            dict with keys: spec, code, final, verification, attempts,
                            aggregate, evaluation, phases
        """
        from tracer.unified_tracer import span, start_root_span, end_root_span

        # ── Root span ────────────────────────────────────────────────────────
        root_meta = {
            "baseline": self.baseline,
            "problem_id": self.problem_id,
            "category": gold.get("category", "unknown"),
            "difficulty": gold.get("difficulty", "unknown"),
            "distribution": gold.get("distribution", "in-distribution"),
            "model": self.model,
        }
        tags = [self.baseline, gold.get("category", "unknown")]

        start_root_span(
            name=f"solve_{self.baseline}_{self.problem_id}",
            session_id=self.session_id,
            metadata=root_meta,
            tags=tags,
        )

        try:
            result: dict[str, Any] = {}

            # Phase 1: Intent parsing
            with span("intent_parsing", phase="1") as sp:
                spec = self._intent_parsing(nl_description)
                result["spec"] = spec
                sp.update(output=spec, metadata={
                    "phase": "1_intent_parsing",
                    "problem_type": spec.get("problem_type", "unknown"),
                    "n_variables": spec.get("n_variables", 0),
                    "n_constraints": spec.get("n_constraints", 0),
                })

            # Phase 2: Code generation
            with span("code_generation", phase="2") as sp:
                code = self._code_generation(spec)
                result["code"] = code
                sp.update(output=code[:500], metadata={
                    "phase": "2_code_generation",
                    "code_lines": code.count("\n") + 1,
                    "has_scipy": "scipy" in code,
                    "has_cuopt": "cuopt" in code,
                })

            # Phase 3: Pre-execution validation
            with span("validation", phase="3") as sp:
                validation = self._validate(code)
                result["validation"] = validation
                sp.update(output=validation)

            # Phase 4-5: Execution + refinement loop
            with span("execution_loop", phase="4_5") as sp:
                result = self._execute_and_refine(code, result)
                sp.update(output=result.get("final", {}))

            # Phase 6: Post-hoc verification
            with span("verification", phase="6") as sp:
                verification = self._verify(result, gold)
                result["verification"] = verification
                sp.update(output=verification)

            # Phase 7: Score the trace
            self._score_trace(result, gold)
            result["phases"] = self.phases
            result["aggregate"] = self._aggregate()
            result["evaluation"] = self._evaluate(result, gold)

            return result

        finally:
            end_root_span()

    # ─────────────────────────────────────────────────────────────────────
    # Phase implementations
    # ─────────────────────────────────────────────────────────────────────

    def _intent_parsing(self, nl_description: str) -> dict:
        """Phase 1: Parse NL → structured spec dict."""
        from openai import OpenAI
        client = OpenAI()

        system_prompt = (
            "You are an optimization modeling expert. Parse the following "
            "natural language optimization problem into a structured JSON spec. "
            "Return ONLY a JSON object with keys: problem_type (LP|MILP|VRP|TSP|...), "
            "sense (minimize|maximize), n_variables, n_constraints, variable_types "
            "(list of continuous|binary|integer), constraint_senses (list), "
            "objective_coeffs (list), constraint_coeffs (2D list), rhs (list)."
        )

        self.llm_call_count += 1
        t0 = time.time()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": nl_description},
                ],
                temperature=0.0,
            )
            elapsed = time.time() - t0
            self._record_llm_usage(response, elapsed, phase="intent_parsing")

            content = response.choices[0].message.content or "{}"
            # Strip markdown code fences if present
            content = content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            spec = json.loads(content)
            return spec
        except json.JSONDecodeError:
            return {"problem_type": "unknown", "error": "parse_failed", "raw": content}
        except Exception as e:
            return {"problem_type": "error", "error": str(e)}

    def _code_generation(self, spec: dict) -> str:
        """Phase 2: Generate solver code from spec."""
        from openai import OpenAI
        client = OpenAI()

        system_prompt = (
            "You are an expert Python optimization solver programmer. "
            "Generate complete, runnable Python code to solve the given problem. "
            "Use scipy.optimize.linprog for LP, scipy.optimize.milp for MILP. "
            "Format the output as a JSON dict with keys: status, objective, solution. "
            "Wrap numpy arrays with a custom NumpyEncoder for JSON serialization."
        )

        self.llm_call_count += 1
        t0 = time.time()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(spec, indent=2)},
                ],
                temperature=0.0,
            )
            elapsed = time.time() - t0
            self._record_llm_usage(response, elapsed, phase="code_generation")
            return response.choices[0].message.content or ""
        except Exception as e:
            return f"# Error: {e}"

    def _validate(self, code: str) -> dict:
        """Phase 3: Static AST validation before execution."""
        import ast, tempfile, os
        self.phases.append({"phase": "validation", "code": code})
        try:
            ast.parse(code)
            return {"passed": True, "errors": [], "warnings": []}
        except SyntaxError as e:
            return {"passed": False, "errors": [f"SyntaxError: {e}"], "warnings": []}

    def _execute_and_refine(
        self,
        code: str,
        result: dict,
        max_attempts: int = 3,
    ) -> dict:
        """
        Phase 4-5: Execute code, classify errors, refine if needed.

        Returns updated result dict with `final` and `attempts` keys.
        """
        self.attempts = 0
        current_code = code
        all_errors: list[dict] = []

        for attempt in range(1, max_attempts + 2):
            self.attempts = attempt
            exec_result = self._run_solver(current_code)
            error_cat = self._classify_error(exec_result.get("stderr", ""))

            phase_record = {
                "phase": f"execution_attempt_{attempt}",
                "exit_code": exec_result.get("exit_code"),
                "error_category": error_cat,
                "elapsed_s": exec_result.get("elapsed_s", 0),
                "stdout": exec_result.get("stdout", ""),
                "stderr": exec_result.get("stderr", ""),
            }
            self.phases.append(phase_record)
            all_errors.append(phase_record)

            if exec_result.get("exit_code") == 0:
                result["final"] = exec_result
                result["attempts"] = attempt
                return result

            if attempt > max_attempts:
                result["final"] = {
                    "status": "max_refinements_exceeded",
                    "objective": None,
                    "error": exec_result.get("stderr", ""),
                }
                result["attempts"] = attempt
                return result

            # Refine
            refine_result = self._refine(current_code, exec_result.get("stderr", ""))
            current_code = refine_result.get("code", current_code)
            refinement_record = {
                "phase": f"refinement_{attempt}",
                "error_category": error_cat,
                "fix_applied": refine_result.get("fix_applied", "unknown"),
                "llm_calls": refine_result.get("llm_calls", 0),
            }
            self.phases.append(refinement_record)

        result["final"] = exec_result
        result["attempts"] = self.attempts
        return result

    def _run_solver(self, code: str) -> dict:
        """Execute solver code in a subprocess, return structured result."""
        import tempfile, subprocess, json, os

        # Write code to a temp file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            tmp_path = f.name

        try:
            t0 = time.time()
            result = subprocess.run(
                ["python", tmp_path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            elapsed = time.time() - t0

            # Try to parse JSON from stdout
            final_result = {}
            try:
                # Extract last JSON block from stdout
                lines = result.stdout.strip().split("\n")
                for line in reversed(lines):
                    line = line.strip()
                    if line.startswith("{"):
                        final_result = json.loads(line)
                        break
            except json.JSONDecodeError:
                pass

            return {
                "exit_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "elapsed_s": round(elapsed, 3),
                **final_result,
            }
        except subprocess.TimeoutExpired:
            return {"exit_code": -1, "stderr": "Timeout after 60s", "elapsed_s": 60.0}
        except Exception as e:
            return {"exit_code": -2, "stderr": str(e), "elapsed_s": 0.0}
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def _refine(self, code: str, error_msg: str) -> dict:
        """Generate fixed code given an error message."""
        from openai import OpenAI
        client = OpenAI()

        self.llm_call_count += 1
        t0 = time.time()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert Python programmer. "
                            "The following code failed with the given error. "
                            "Fix the code and return ONLY the corrected Python code."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Error:\n{error_msg}\n\nCode:\n{code}",
                    },
                ],
                temperature=0.0,
            )
            elapsed = time.time() - t0
            self._record_llm_usage(response, elapsed, phase="refinement")

            fixed_code = response.choices[0].message.content or code
            # Strip markdown fences
            fixed_code = fixed_code.strip()
            if fixed_code.startswith("```"):
                lines = fixed_code.split("```")[1::2]
                fixed_code = "\n".join(
                    line.lstrip("python')"[:7]) if i == 0 else line
                    for i, line in enumerate(lines)
                )

            return {"code": fixed_code, "fix_applied": "regenerate_with_error_context", "llm_calls": 1}
        except Exception as e:
            return {"code": code, "fix_applied": f"error: {e}"}

    def _verify(self, result: dict, gold: dict) -> dict:
        """
        Phase 6: Independent post-hoc constraint verification.

        Never trust the agent's self-reported status.
        Plug the solution back into constraints independently.
        """
        import numpy as np

        solution = result.get("final", {}).get("solution", [])
        constraints = gold.get("constraints", [])
        objective_coeffs = gold.get("objective_coeffs", [])

        if not solution or not constraints:
            return {"all_passed": False, "constraint_rate": 0.0, "notes": "no_constraints"}

        x = np.array(solution)
        satisfied = 0
        for i, (coeffs, rhs, sense) in enumerate(constraints):
            lhs = float(np.dot(np.array(coeffs), x))
            if sense == "<=":
                ok = lhs <= rhs + 1e-6
            elif sense == ">=":
                ok = lhs >= rhs - 1e-6
            elif sense == "==":
                ok = abs(lhs - rhs) < 1e-6
            else:
                ok = True
            if ok:
                satisfied += 1

        rate = satisfied / len(constraints) if constraints else 0.0
        agent_obj = result.get("final", {}).get("objective")
        gold_obj = gold.get("objective")

        obj_match = (
            agent_obj is not None
            and gold_obj is not None
            and abs(agent_obj - gold_obj) / (abs(gold_obj) + 1e-10) < 1e-3
        )

        return {
            "all_passed": rate == 1.0 and obj_match,
            "constraint_rate": rate,
            "satisfied_constraints": satisfied,
            "total_constraints": len(constraints),
            "objective_match": obj_match,
            "agent_objective": agent_obj,
            "gold_objective": gold_obj,
        }

    # ─────────────────────────────────────────────────────────────────────
    # Scoring
    # ─────────────────────────────────────────────────────────────────────

    def _score_trace(self, result: dict, gold: dict) -> None:
        """Attach evaluation scores to the Langfuse trace."""
        from tracer.unified_tracer import _get_langfuse_client

        lf = _get_langfuse_client()
        if lf is None:
            return

        final = result.get("final", {})
        agent_obj = final.get("objective")
        gold_obj = gold.get("objective")

        # Tier 1: Correctness
        if agent_obj is not None and gold_obj is not None:
            obj_match = abs(agent_obj - gold_obj) / (abs(gold_obj) + 1e-10) < 1e-3
            lf.score(
                name="objective_accuracy",
                value=1.0 if obj_match else 0.0,
                comment=f"agent={agent_obj}, gold={gold_obj}",
            )
        else:
            lf.score(name="objective_accuracy", value=0.0, comment="no_objective")

        status_match = final.get("status") == gold.get("status")
        lf.score(name="status_match", value=1.0 if status_match else 0.0)

        verification = result.get("verification", {})
        lf.score(
            name="constraint_satisfaction",
            value=verification.get("constraint_rate", 0.0),
        )

        # Tier 2: Efficiency
        lf.score(
            name="first_attempt_success",
            value=1.0 if result.get("attempts", 99) == 1 else 0.0,
        )
        lf.score(
            name="total_llm_calls",
            value=float(self.llm_call_count),
        )
        lf.score(
            name="total_tokens",
            value=float(self.total_input_tokens + self.total_output_tokens),
        )
        lf.score(
            name="total_cost_usd",
            value=self.total_cost,
        )

    def _record_llm_usage(
        self,
        response: Any,
        elapsed: float,
        phase: str,
    ) -> None:
        """Extract and accumulate token usage from an LLM response."""
        try:
            usage = response.usage
            input_toks = getattr(usage, "input_tokens", 0) or 0
            output_toks = getattr(usage, "output_tokens", 0) or 0
            cost = getattr(usage, "estimated_cost", 0.0) or 0.0
            self.total_input_tokens += input_toks
            self.total_output_tokens += output_toks
            self.total_cost += cost
            self.phases.append({
                "phase": phase,
                "tokens_in": input_toks,
                "tokens_out": output_toks,
                "elapsed_s": round(elapsed, 3),
            })
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────

    ERROR_CATEGORIES = {
        "shape mismatch": "dimension_mismatch",
        "dimension mismatch": "dimension_mismatch",
        "syntaxerror": "syntax_error",
        "syntax error": "syntax_error",
        "indentationerror": "syntax_error",
        "importerror": "import_error",
        "modulenotfound": "import_error",
        "no module": "import_error",
        "attributeerror": "api_error",
        "typeerror": "type_error",
        "valueerror": "value_error",
        "timeout": "timeout",
        "timed out": "timeout",
        "unbounded": "unbounded",
        "infeasible": "infeasible",
        "status": "status_mismatch",
    }

    def _classify_error(self, stderr: str) -> str:
        """Classify an error message into a known category."""
        lower = stderr.lower()
        for pattern, category in self.ERROR_CATEGORIES.items():
            if pattern in lower:
                return category
        return "unknown_error"

    def _aggregate(self) -> dict:
        """Build the aggregate metrics dict."""
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": round(self.total_cost, 6),
            "total_llm_calls": self.llm_call_count,
            "compilation_attempts": self.attempts,
            "refinement_iterations": max(0, self.attempts - 1),
            "wall_clock_s": round(
                sum(p.get("elapsed_s", 0) for p in self.phases if "attempt" in p.get("phase", "")),
                3,
            ),
        }

    def _evaluate(self, result: dict, gold: dict) -> dict:
        """Compute evaluation metrics for this run."""
        final = result.get("final", {})
        agent_obj = final.get("objective")
        gold_obj = gold.get("objective")
        verification = result.get("verification", {})

        obj_error = (
            abs(agent_obj - gold_obj) / (abs(gold_obj) + 1e-10)
            if agent_obj is not None and gold_obj is not None
            else 1.0
        )

        return {
            "objective_error": round(obj_error, 6),
            "status_match": final.get("status") == gold.get("status"),
            "constraint_satisfaction_rate": verification.get("constraint_rate", 0.0),
            "first_attempt_success": result.get("attempts", 99) == 1,
            "solved_correctly": verification.get("all_passed", False),
        }
