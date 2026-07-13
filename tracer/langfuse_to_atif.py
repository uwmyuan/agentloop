"""
Langfuse → ATIF (Agent Trajectory Interchange Format) converter.

ATIF v1.6 is the standardized trajectory format maintained by the Harbor
framework. AgentLens outputs ATIF natively; this module converts Langfuse
traces to the same format for unified analysis.

Reference: https://github.com/harbor-framework/harbor (ATIF specification)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional
from dataclasses import dataclass, field, asdict


# ─────────────────────────────────────────────────────────────────────────────
# ATIF v1.6 Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    """A single tool call within a step."""
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    duration_ms: Optional[float] = None


@dataclass
class Step:
    """
    A single step in the agent trajectory.

    Corresponds to one span/observation in Langfuse.
    """
    step_id: str
    source: str  # "agent" | "user" | "system"
    message: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    observation: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class FinalMetrics:
    """Aggregate metrics for the full trajectory."""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost: float = 0.0
    step_count: int = 0
    wall_clock_s: Optional[float] = None


@dataclass
class Trajectory:
    """
    Root ATIF v1.6 trajectory object.

    This is the canonical interchange format for agent trajectories,
    compatible with AgentLens, Harbor, and other ATIF-compliant tools.
    """
    schema_version: str = "ATIF-v1.6"
    trajectory_id: str = ""
    session_id: str = ""
    created_at: str = ""  # ISO 8601
    engine: str = "nl2gpu-solver"
    extra: dict[str, Any] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    final_metrics: Optional[FinalMetrics] = None


# ─────────────────────────────────────────────────────────────────────────────
# Source → ATIF Classification
# ─────────────────────────────────────────────────────────────────────────────

def _classify_source(obs: dict) -> str:
    """Classify a Langfuse observation as an ATIF source."""
    phase = obs.get("metadata", {}).get("phase", "")
    obs_type = obs.get("type", "")

    if phase.startswith("execution_attempt") or phase == "validation":
        return "system"
    elif phase.startswith("refinement"):
        return "agent"
    elif obs_type == "generation":
        return "agent"
    elif obs.get("input"):
        return "user"
    return "system"


def _extract_observation(obs: dict) -> Any:
    """Extract the observation/result from a Langfuse observation."""
    output = obs.get("output")
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return {"raw": output[:500]}
    return output


def _extract_tool_calls(obs: dict) -> list[ToolCall]:
    """Extract tool calls from observation metadata."""
    calls: list[ToolCall] = []
    meta = obs.get("metadata", {})
    phase = meta.get("phase", "")

    if phase == "execution_attempt":
        calls.append(ToolCall(
            tool_name="run_solver",
            arguments=obs.get("input", {}),
            result=obs.get("output"),
            duration_ms=round(meta.get("elapsed_s", 0) * 1000, 1),
        ))
    elif phase == "code_generation":
        calls.append(ToolCall(
            tool_name="generate_code",
            arguments=obs.get("input", {}),
            result=obs.get("output"),
            duration_ms=round(meta.get("elapsed_s", 0) * 1000, 1),
        ))
    elif phase == "intent_parsing":
        calls.append(ToolCall(
            tool_name="parse_intent",
            arguments=obs.get("input", {}),
            result=obs.get("output"),
            duration_ms=round(meta.get("elapsed_s", 0) * 1000, 1),
        ))

    return calls


def _extract_metrics(obs: dict) -> dict[str, Any]:
    """Extract metrics from a Langfuse observation."""
    metrics: dict[str, Any] = {}
    try:
        usage = obs.get("usage", {})
        if usage:
            metrics["input_tokens"] = usage.get("input_tokens", 0) or 0
            metrics["output_tokens"] = usage.get("output_tokens", 0) or 0
            metrics["total_tokens"] = (
                metrics["input_tokens"] + metrics["output_tokens"]
            )
            cost = usage.get("estimated_cost", 0.0) or 0.0
            if cost:
                metrics["cost_usd"] = cost
        elapsed = obs.get("metadata", {}).get("elapsed_s")
        if elapsed:
            metrics["latency_s"] = elapsed
    except Exception:
        pass
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main Converter
# ─────────────────────────────────────────────────────────────────────────────

def langfuse_trace_to_atif(
    trace: dict,
    observations: Optional[list[dict]] = None,
) -> dict:
    """
    Convert a Langfuse trace (and its observations) to ATIF v1.6 format.

    Args:
        trace:        Langfuse trace dict (from langfuse.fetch_trace or API)
        observations: Optional list of observation dicts.
                      If not provided, attempts to extract from trace.

    Returns:
        ATIF v1.6 trajectory dict (JSON-serializable)
    """
    meta = trace.get("metadata", {})

    created_at_str = trace.get("timestamp", "")
    if isinstance(created_at_str, str):
        try:
            dt = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
            created_at_str = dt.isoformat()
        except (ValueError, AttributeError):
            created_at_str = datetime.now(timezone.utc).isoformat()

    trajectory = Trajectory(
        trajectory_id=trace.get("id", "unknown"),
        session_id=trace.get("session_id", meta.get("session_id", "")),
        created_at=created_at_str,
        engine="nl2gpu-solver",
        extra={
            "baseline": meta.get("baseline", "unknown"),
            "problem_id": meta.get("problem_id", "unknown"),
            "category": meta.get("category", "unknown"),
            "difficulty": meta.get("difficulty", "unknown"),
            "distribution": meta.get("distribution", "in-distribution"),
            "model": meta.get("model", "unknown"),
        },
    )

    obs_list = observations or trace.get("observations", [])
    for obs in obs_list:
        step = Step(
            step_id=obs.get("id", str(hash(str(obs)))),
            source=_classify_source(obs),
            message=_extract_message(obs),
            reasoning_content=obs.get("metadata", {}).get("reasoning", ""),
            tool_calls=_extract_tool_calls(obs),
            observation=_extract_observation(obs),
            metrics=_extract_metrics(obs),
        )
        trajectory.steps.append(step)

    # Compute final metrics
    total_in = sum(
        s.metrics.get("input_tokens", 0)
        for s in trajectory.steps
    )
    total_out = sum(
        s.metrics.get("output_tokens", 0)
        for s in trajectory.steps
    )
    total_cost = sum(
        s.metrics.get("cost_usd", 0.0)
        for s in trajectory.steps
    )
    total_wall = sum(
        s.metrics.get("latency_s", 0.0)
        for s in trajectory.steps
    )

    trajectory.final_metrics = FinalMetrics(
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost=total_cost,
        step_count=len(trajectory.steps),
        wall_clock_s=round(total_wall, 3),
    )

    return asdict(trajectory)


def _extract_message(obs: dict) -> str:
    """Extract the user-visible message from a Langfuse observation."""
    inp = obs.get("input", {})
    if isinstance(inp, dict):
        messages = inp.get("messages", [])
        if messages and isinstance(messages[-1], dict):
            content = messages[-1].get("content", "")
            if isinstance(content, str):
                return content[:1000]
    if isinstance(inp, str):
        return inp[:1000]
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Batch Exporter
# ─────────────────────────────────────────────────────────────────────────────

def export_traces_to_atif(
    traces: list[dict],
    output_dir: str = "./atif_exports",
    include_observations: bool = True,
) -> list[str]:
    """
    Export multiple Langfuse traces to individual ATIF JSON files.

    Args:
        traces:              List of Langfuse trace dicts
        output_dir:           Directory to write ATIF JSON files
        include_observations: If True, fetches observations for each trace

    Returns:
        List of written file paths
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    written: list[str] = []
    for trace in traces:
        meta = trace.get("metadata", {})
        baseline = meta.get("baseline", "X")
        problem_id = meta.get("problem_id", "unknown")
        filename = f"{output_dir}/{baseline}_{problem_id}.json"

        atif = langfuse_trace_to_atif(
            trace,
            observations=trace.get("observations") if include_observations else None,
        )

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(atif, f, indent=2, ensure_ascii=False)

        written.append(filename)

    return written


def load_atif_trajectory(filepath: str) -> Trajectory:
    """Load an ATIF trajectory from a JSON file."""
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)
    return Trajectory(**data)
