"""
AgentLoop tracer module.
Provides unified tracing across Langfuse and Arize Phoenix.

Layers:
    Layer 1+3  →  unified_tracer.py   (dual-write to both backends)
    Layer 1     →  langfuse_tracer.py  (Langfuse-specific instrumentation)
    Layer 3     →  phoenix_tracer.py   (Phoenix-specific instrumentation)
    Layer 2     →  langfuse_to_atif.py (ATIF format conversion)
    Layer 2     →  shadow_git_tracker.py (file change tracking)
    Integration →  skill_wrapper.py   (wraps NL2GPUsolver skill)
    Data        →  setup_datasets.py  (populate Langfuse/Phoenix datasets)
"""

from tracer.unified_tracer import UnifiedSpan, unified_trace
from tracer.langfuse_tracer import TracedSolver
from tracer.shadow_git_tracker import ShadowGit

__all__ = [
    "UnifiedSpan",
    "unified_trace",
    "TracedSolver",
    "ShadowGit",
]
