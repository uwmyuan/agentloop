"""
Context Injector — inject experience library patterns into solver prompts.

From AgentLoop: "动态注入上下文" — dynamically inject relevant
experience patterns into the solver's context window.

This transforms the base NL2GPUsolver skill from a static prompt
into a context-aware system that leverages solved-problem experience.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from experience.pattern_miner import PatternMiner, ExperiencePattern


DEFAULT_PROMPT_PREFIX = """You are an expert optimization solver. Follow these proven patterns:

"""

DEFAULT_PROMPT_SUFFIX = """

Guidelines:
- For LP problems: use scipy.optimize.linprog
- For MILP (binary/integer): use scipy.optimize.milp
- Always verify your solution by plugging it back into constraints
- If the problem is infeasible, report status='infeasible'
- If unbounded, report status='unbounded'
- Return JSON: {"status": "...", "objective": ..., "solution": [...]}
"""


class ContextInjector:
    """
    Build augmented prompts by injecting relevant experience patterns.

    Usage:
        injector = ContextInjector()
        augmented = injector.build_augmented_prompt(
            base_prompt="You are an optimization expert...",
            problem_category="MILP",
            problem_signals=["binary variables", "knapsack"],
        )
    """

    def __init__(self, db_path: str = "./experience/experience.db"):
        self.miner = PatternMiner(db_path=db_path)
        self._pattern_cache: dict[str, list[ExperiencePattern]] = {}

    def get_relevant_patterns(
        self,
        problem_category: str,
        difficulty: str = "",
        signals: Optional[list[str]] = None,
        limit: int = 5,
    ) -> list[ExperiencePattern]:
        """
        Get the most relevant patterns for a given problem.

        Strategy:
            1. Try exact category match
            2. Fall back to signal-based match
            3. Filter by difficulty
        """
        cache_key = f"{problem_category}|{difficulty}|{','.join(signals or [])}"
        if cache_key in self._pattern_cache:
            return self._pattern_cache[cache_key]

        # Try exact category + difficulty match first
        patterns = self.miner.get_patterns(
            category=problem_category,
            difficulty=difficulty,
            limit=limit,
            min_confidence=0.6,
        )

        # If not enough, broaden search
        if len(patterns) < limit:
            extra = self.miner.get_patterns(
                category=problem_category,
                limit=limit - len(patterns),
                min_confidence=0.4,
            )
            seen_ids = {p.id for p in patterns}
            patterns.extend(p for p in extra if p.id not in seen_ids)

        # Try signal-based match
        if signals and len(patterns) < limit:
            for sig in signals:
                if len(patterns) >= limit:
                    break
                extra = self.miner.get_patterns(
                    signal=sig,
                    limit=limit - len(patterns),
                    min_confidence=0.5,
                )
                seen_ids = {p.id for p in patterns}
                patterns.extend(p for p in extra if p.id not in seen_ids)

        self._pattern_cache[cache_key] = patterns
        return patterns

    def patterns_to_text(
        self,
        patterns: list[ExperiencePattern],
        max_snippets: int = 3,
    ) -> str:
        """
        Convert patterns to a readable text block for prompt injection.

        Format:
            ## Relevant Experience

            **Pattern: [signal]**
            Insight: [insight]
            Code hint: [code_snippet]

            ...
        """
        if not patterns:
            return ""

        lines = ["## Relevant Experience\n"]
        for p in patterns[:max_snippets]:
            lines.append(f"**Signal: {p.signal}**  (confidence={p.confidence:.0%})")
            lines.append(f"Insight: {p.insight}")
            if p.code_snippet:
                snippet = p.code_snippet[:150].replace("\n", " ")
                lines.append(f"Hint: {snippet}...")
            lines.append("")

        return "\n".join(lines)

    def build_augmented_prompt(
        self,
        base_prompt: str,
        problem_category: str = "",
        problem_signals: Optional[list[str]] = None,
        difficulty: str = "",
        max_patterns: int = 3,
    ) -> str:
        """
        Build a full prompt with injected experience patterns.

        Args:
            base_prompt:      The original system/base prompt
            problem_category: Problem type (LP, MILP, etc.)
            problem_signals:  Detected keywords (["minimize", "binary"])
            difficulty:        Problem difficulty (easy/medium/hard)
            max_patterns:      Maximum number of patterns to inject

        Returns:
            Augmented prompt string
        """
        patterns = self.get_relevant_patterns(
            problem_category=problem_category,
            difficulty=difficulty,
            signals=problem_signals,
            limit=max_patterns,
        )

        pattern_text = self.patterns_to_text(patterns, max_snippets=max_patterns)

        if not pattern_text:
            return base_prompt

        # Inject between base prompt and suffix guidelines
        return base_prompt + "\n\n" + pattern_text + "\n" + DEFAULT_PROMPT_SUFFIX

    def build_completion_prompt(
        self,
        nl_description: str,
        problem_category: str = "",
        problem_signals: Optional[list[str]] = None,
        difficulty: str = "",
    ) -> list[dict[str, str]]:
        """
        Build a multi-turn message list for few-shot prompting.

        Uses similar solved problems as examples in the message history.

        Returns:
            List of message dicts for a chat completion call
        """
        patterns = self.get_relevant_patterns(
            problem_category=problem_category,
            difficulty=difficulty,
            signals=problem_signals,
            limit=2,
        )

        messages: list[dict[str, str]] = []

        # System message with experience
        system = DEFAULT_PROMPT_PREFIX + DEFAULT_PROMPT_SUFFIX
        pattern_text = self.patterns_to_text(patterns, max_snippets=2)
        if pattern_text:
            system = system.replace(
                "## Relevant Experience\n\n",
                pattern_text + "\n",
            )
        messages.append({"role": "system", "content": system})

        # Add similar solved problems as few-shot examples
        for p in patterns[:1]:
            if p.reasoning and p.code_snippet:
                # Add an example exchange
                messages.append({
                    "role": "user",
                    "content": f"Similar problem: {p.signal}",
                })
                messages.append({
                    "role": "assistant",
                    "content": f"Reasoning: {p.reasoning[:200]}\n\nCode: {p.code_snippet[:200]}",
                })

        messages.append({"role": "user", "content": nl_description})
        return messages

    def clear_cache(self) -> None:
        """Clear the pattern retrieval cache."""
        self._pattern_cache.clear()
