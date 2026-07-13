"""
Unified Tracer — dual-write to Langfuse and Arize Phoenix simultaneously.

This is the integration layer that makes both observability backends work together:
    Langfuse  →  "The Dashboard"  →  Real-time traces, sessions, CI/CD gates
    Phoenix   →  "The Lab"        →  Deep evaluation, span analysis, cost tracking

Both backends are written in parallel; neither depends on the other.
"""

from __future__ import annotations

import os
import time
import functools
from contextlib import contextmanager
from typing import Any, Optional
from dataclasses import dataclass, field
import threading

# ── Langfuse ─────────────────────────────────────────────────────────────────
_langfuse_client: Optional[Any] = None

def _get_langfuse_client():
    """Lazy-initialize Langfuse client."""
    global _langfuse_client
    if _langfuse_client is None:
        try:
            from langfuse import get_client
            _langfuse_client = get_client()
        except Exception as e:
            import warnings
            warnings.warn(f"Langfuse not available: {e}")
            _langfuse_client = None
    return _langfuse_client


# ── Phoenix ───────────────────────────────────────────────────────────────────
_phoenix_tracer: Optional[Any] = None

def _get_phoenix_tracer():
    """Lazy-initialize Phoenix OTEL tracer."""
    global _phoenix_tracer
    if _phoenix_tracer is None:
        try:
            from phoenix.otel import register
            os.environ.setdefault("PHOENIX_COLLECTOR_ENDPOINT",
                                  os.getenv("PHOENIX_COLLECTOR_ENDPOINT",
                                            "http://localhost:6006"))
            tracer = register(
                project_name="nl2gpu-solver",
                auto_instrument=False,  # We instrument manually per phase
            )
            _phoenix_tracer = tracer.get_tracer(__name__)
        except Exception as e:
            import warnings
            warnings.warn(f"Phoenix not available: {e}")
            _phoenix_tracer = None
    return _phoenix_tracer


# ─────────────────────────────────────────────────────────────────────────────
# UnifiedSpan — one span, two backends
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class UnifiedSpan:
    """
    A span that writes to both Langfuse and Phoenix simultaneously.

    Usage:
        with UnifiedSpan(name="my_phase", metadata={"key": "value"}) as span:
            result = do_work()
            span.update(output=result)
            span.score("accuracy", 1.0)

    Context manager protocol for clean start/end.
    """
    name: str
    phase: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    _lf_obs: Optional[Any] = field(default=None, repr=False)
    _phx_span: Optional[Any] = field(default=None, repr=False)
    _start_time: float = field(default=0.0, repr=False)
    _parent: Optional["UnifiedSpan"] = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __enter__(self) -> "UnifiedSpan":
        self._start_time = time.time()

        # ── Langfuse ──────────────────────────────────────────────────────
        lf = _get_langfuse_client()
        if lf is not None:
            try:
                self._lf_obs = lf.start_as_current_observation(
                    as_type="span",
                    name=self.name,
                )
                if self.metadata:
                    self._lf_obs.update(metadata=self.metadata)
            except Exception as e:
                import warnings
                warnings.warn(f"Langfuse span start failed: {e}")

        # ── Phoenix ───────────────────────────────────────────────────────
        phx = _get_phoenix_tracer()
        if phx is not None:
            try:
                self._phx_span = phx.start_span(self.name)
                for k, v in self.metadata.items():
                    self._phx_span.set_attribute(k, v)
                if self.phase:
                    self._phx_span.set_attribute("agentloop.phase", self.phase)
            except Exception as e:
                import warnings
                warnings.warn(f"Phoenix span start failed: {e}")

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._closed = True

        elapsed = time.time() - self._start_time

        # ── Langfuse ───────────────────────────────────────────────────────
        if self._lf_obs is not None:
            try:
                meta = dict(self.metadata)
                meta["elapsed_s"] = round(elapsed, 3)
                if exc_type is not None:
                    meta["error"] = f"{exc_type.__name__}: {exc_val}"
                self._lf_obs.update(metadata=meta)
            except Exception:
                pass

        # ── Phoenix ───────────────────────────────────────────────────────
        if self._phx_span is not None:
            try:
                self._phx_span.set_attribute("elapsed_s", round(elapsed, 3))
                if exc_type is not None:
                    self._phx_span.set_attribute("error", True)
                    self._phx_span.set_attribute("error.type", exc_type.__name__)
                    self._phx_span.set_attribute("error.message", str(exc_val))
                self._phx_span.end()
            except Exception:
                pass

        return False  # Do not suppress exceptions

    def update(
        self,
        output: Any = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Update span with output and/or additional metadata.

        Args:
            output:  The result/output of this span (truncated to 2000 chars)
            metadata: Additional key-value metadata to merge in
        """
        merged = dict(self.metadata)
        if metadata:
            merged.update(metadata)

        output_str = str(output)[:2000] if output is not None else None

        # ── Langfuse ───────────────────────────────────────────────────────
        if self._lf_obs is not None:
            try:
                lf_meta = dict(merged)
                if output_str:
                    lf_meta["_output_preview"] = output_str
                self._lf_obs.update(metadata=lf_meta)
            except Exception:
                pass

        # ── Phoenix ───────────────────────────────────────────────────────
        if self._phx_span is not None:
            try:
                for k, v in merged.items():
                    self._phx_span.set_attribute(k, v)
                if output_str:
                    self._phx_span.set_attribute("output.preview", output_str)
            except Exception:
                pass

    def score(
        self,
        name: str,
        value: float,
        comment: str = "",
    ) -> None:
        """
        Attach an evaluation score to the Langfuse trace.

        Phoenix scoring is done via experiments API, not at span level.

        Args:
            name:    Score name (e.g. "objective_accuracy", "first_attempt_success")
            value:   Numeric score (0.0–1.0 or integer)
            comment: Optional human-readable note
        """
        if self._lf_obs is not None:
            try:
                self._lf_obs.update(
                    metadata={
                        f"score_{name}": value,
                        f"comment_{name}": comment,
                    }
                )
                # Also use langfuse.score on the current trace if available
                lf = _get_langfuse_client()
                if lf is not None:
                    lf.score(name=name, value=value, comment=comment)
            except Exception as e:
                import warnings
                warnings.warn(f"Langfuse score failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Decorator
# ─────────────────────────────────────────────────────────────────────────────

def unified_trace(name: str, phase: str = ""):
    """
    Decorator for unified tracing of a function.

    Usage:
        @unified_trace(name="parse_intent", phase="1")
        def parse_intent(text: str) -> dict:
            ...

    The decorated function's result is automatically captured as output.
    Exceptions are recorded as error metadata.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            meta = {
                "function": func.__qualname__,
                "module": func.__module__,
            }
            with UnifiedSpan(name=name, phase=phase, metadata=meta) as span:
                try:
                    result = func(*args, **kwargs)
                    span.update(output=result)
                    return result
                except Exception:
                    raise  # Re-raise so __exit__ can record the error
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Context manager helper
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def span(name: str, phase: str = "", metadata: Optional[dict[str, Any]] = None):
    """
    Shorthand context manager for a unified span.

    Usage:
        with span("my_phase", metadata={"key": "value"}):
            result = do_work()
    """
    meta = metadata or {}
    with UnifiedSpan(name=name, phase=phase, metadata=meta) as s:
        yield s


# ─────────────────────────────────────────────────────────────────────────────
# Root span management (for setting up trace-level metadata)
# ─────────────────────────────────────────────────────────────────────────────

_root_span: Optional[UnifiedSpan] = None


def start_root_span(
    name: str,
    session_id: str = "",
    metadata: Optional[dict[str, Any]] = None,
    tags: Optional[list[str]] = None,
) -> UnifiedSpan:
    """
    Start the top-level root span for a complete solve run.

    This should be called once per problem attempt, wrapping the entire
    NL2GPUsolver pipeline.

    Args:
        name:        Trace name (e.g. "D_lp_trivial_run1")
        session_id:  Session identifier for grouping in Langfuse
        metadata:    Trace-level metadata (problem_id, baseline, category, etc.)
        tags:        Tags for filtering in Langfuse UI

    Returns:
        The root UnifiedSpan (also stored as the active root for nested spans)
    """
    global _root_span
    meta = dict(metadata or {})
    meta["session_id"] = session_id

    root = UnifiedSpan(name=name, phase="root", metadata=meta)
    root.__enter__()

    # Update Langfuse trace metadata
    lf = _get_langfuse_client()
    if lf is not None:
        try:
            lf.update_current_trace(
                name=name,
                session_id=session_id,
                metadata=meta,
                tags=tags or [],
            )
        except Exception:
            pass

    _root_span = root
    return root


def end_root_span() -> None:
    """End the current root span."""
    global _root_span
    if _root_span is not None:
        _root_span.__exit__(None, None, None)
        _root_span = None


def get_root_span() -> Optional[UnifiedSpan]:
    """Get the current root span (for nested span creation)."""
    return _root_span
