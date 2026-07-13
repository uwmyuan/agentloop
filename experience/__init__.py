"""
Experience Library — automatically extract and inject reusable patterns.

From AgentLoop: "从高质量 Trajectory 中自动提取成功模式,
构建可复用经验片段, 动态注入上下文"

This module provides:
    - Pattern mining: extract reusable patterns from solved trajectories
    - Context injection: inject relevant patterns into new problems
    - Experience DB: SQLite-backed store of verified experience fragments
"""

from experience.pattern_miner import PatternMiner
from experience.context_injector import ContextInjector

__all__ = ["PatternMiner", "ContextInjector"]
