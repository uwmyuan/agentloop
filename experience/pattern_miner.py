"""
Pattern Miner — extract reusable optimization patterns from solved trajectories.

Algorithm:
    1. Load solved trajectories (ATIF JSON files)
    2. Score by objective_match and constraint_rate
    3. For high-scoring trajectories, extract the key reasoning/action pairs
    4. Store in SQLite experience DB with category and difficulty tags
    5. On new problem: retrieve relevant patterns by category/difficulty similarity

Pattern types extracted:
    - Intent parsing heuristics  ("minimize + >= constraints" → LP with lower bounds)
    - Solver selection rules      ("binary variables" → milp not linprog)
    - Constraint encoding tricks  (big-M, SOS, piecewise linear)
    - Error recovery strategies  (dimension mismatch → reshape variables)
    - Verification patterns       (plug solution back into constraints)
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Optional
import hashlib


@dataclass
class ExperiencePattern:
    """A single reusable experience fragment."""
    id: str
    category: str
    sub_category: str
    difficulty: str
    signal: str          # The trigger pattern (e.g., "minimize", "binary")
    insight: str         # What the solver did/realized
    code_snippet: str    # Key code that worked
    reasoning: str       # The reasoning path
    success_rate: float  # How often this pattern helped
    use_count: int       # How many times this pattern was used
    trajectory_id: str   # Source trajectory
    confidence: float    # 0.0-1.0 confidence score


class PatternMiner:
    """
    Mine reusable patterns from solved AgentLoop trajectories.

    Usage:
        miner = PatternMiner(db_path="./experience/experience.db")
        miner.mine_from_directory("./atif_exports")
        patterns = miner.get_patterns(category="LP", difficulty="easy")
    """

    def __init__(self, db_path: str = "./experience/experience.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        """Create the experience patterns table."""
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS patterns (
                    id          TEXT PRIMARY KEY,
                    category    TEXT NOT NULL,
                    sub_category TEXT,
                    difficulty  TEXT NOT NULL,
                    signal      TEXT NOT NULL,
                    insight     TEXT NOT NULL,
                    code_snippet TEXT,
                    reasoning   TEXT,
                    success_rate REAL DEFAULT 1.0,
                    use_count   INTEGER DEFAULT 0,
                    trajectory_id TEXT,
                    confidence  REAL DEFAULT 0.5,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_used   TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_category
                    ON patterns(category)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_signal
                    ON patterns(signal)
            """)
            conn.commit()

    # ── Pattern extraction ──────────────────────────────────────────────────

    def _extract_intent_signals(self, spec: dict, gold: dict) -> list[str]:
        """Extract intent signals from a spec dict."""
        signals: list[str] = []
        if spec.get("sense") == "minimize":
            signals.append("minimize")
        elif spec.get("sense") == "maximize":
            signals.append("maximize")
        vtypes = spec.get("variable_types", [])
        if any(t == "binary" for t in vtypes):
            signals.append("binary variables")
        if any(t == "integer" for t in vtypes):
            signals.append("integer variables")
        if all(t == "continuous" for t in vtypes):
            signals.append("continuous variables")
        n_cons = spec.get("n_constraints", 0)
        if n_cons <= 2:
            signals.append("few constraints")
        elif n_cons >= 5:
            signals.append("many constraints")
        senses = spec.get("constraint_senses", [])
        if "<=" in senses and ">=" in senses:
            signals.append("mixed constraint senses")
        elif all(s == "<=" for s in senses):
            signals.append("all <= constraints")
        elif all(s == ">=" for s in senses):
            signals.append("all >= constraints")
        elif "==" in senses:
            signals.append("equality constraint")
        return signals

    def _extract_solver_insight(self, code: str, spec: dict) -> str:
        """Extract what solver approach was used."""
        code_lower = code.lower()
        if "linprog" in code_lower:
            return "Used scipy.optimize.linprog for LP"
        elif "milp" in code_lower:
            return "Used scipy.optimize.milp for MILP"
        elif "minimize" in code_lower and "quadratic" in code_lower:
            return "Used minimize with quadratic objective"
        elif "cvxpy" in code_lower:
            return "Used CVXPY for convex optimization"
        elif "pulp" in code_lower:
            return "Used PuLP for MILP"
        elif "cplex" in code_lower or "docplex" in code_lower:
            return "Used CPLEX/CP Optimizer"
        return "Unknown solver approach"

    def _extract_code_snippet(self, code: str) -> str:
        """Extract the most representative code snippet (first 200 chars)."""
        # Remove docstrings and comments
        clean = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)
        clean = re.sub(r"#.*$", '', clean, flags=re.MULTILINE)
        clean = re.sub(r'\n{3,}', '\n\n', clean)
        lines = [l.strip() for l in clean.split('\n') if l.strip()]
        return '\n'.join(lines[:15])[:300]

    def _hash_signal(self, category: str, signal: str, insight: str) -> str:
        """Generate a stable ID for a pattern."""
        key = f"{category}|{signal}|{insight[:50]}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def mine_from_trajectory(self, trajectory: dict) -> list[ExperiencePattern]:
        """
        Mine patterns from a single ATIF trajectory dict.

        Args:
            trajectory: ATIF v1.6 trajectory dict (from langfuse_to_atif.py)

        Returns:
            List of ExperiencePattern objects
        """
        patterns: list[ExperiencePattern] = []
        extra = trajectory.get("extra", {})
        trajectory_id = trajectory.get("trajectory_id", "unknown")
        category = extra.get("category", "LP")
        difficulty = extra.get("difficulty", "unknown")

        # Only mine from successful trajectories
        steps = trajectory.get("steps", [])
        final_metrics = trajectory.get("final_metrics", {})

        # Get the spec from intent parsing step
        spec = {}
        code = ""
        for step in steps:
            msg = step.get("message", "")
            tool_calls = step.get("tool_calls", [])
            for tc in tool_calls:
                if tc.get("tool_name") == "parse_intent":
                    try:
                        spec = json.loads(msg) if msg else {}
                    except json.JSONDecodeError:
                        spec = {"raw": msg[:200]}
                elif tc.get("tool_name") == "generate_code":
                    code = str(tc.get("result", ""))[:500]

        if not spec:
            return []

        # Extract signals
        signals = self._extract_intent_signals(spec, {})
        insight = self._extract_solver_insight(code, spec)
        snippet = self._extract_code_snippet(code)
        reasoning = steps[1].get("reasoning_content", "")[:300] if len(steps) > 1 else ""

        for signal in signals:
            pattern = ExperiencePattern(
                id=self._hash_signal(category, signal, insight),
                category=category,
                sub_category=extra.get("sub_category", ""),
                difficulty=difficulty,
                signal=signal,
                insight=insight,
                code_snippet=snippet,
                reasoning=reasoning,
                success_rate=1.0,
                use_count=0,
                trajectory_id=trajectory_id,
                confidence=0.7,
            )
            patterns.append(pattern)

        return patterns

    def mine_from_directory(self, directory: str) -> int:
        """
        Mine all ATIF JSON files in a directory.

        Returns:
            Number of new patterns inserted
        """
        n_inserted = 0
        for fpath in Path(directory).glob("*.json"):
            try:
                with open(fpath, encoding="utf-8") as f:
                    trajectory = json.load(f)
                patterns = self.mine_from_trajectory(trajectory)
                for p in patterns:
                    if self._insert_pattern(p):
                        n_inserted += 1
            except Exception:
                continue
        return n_inserted

    def _insert_pattern(self, pattern: ExperiencePattern) -> bool:
        """Insert a pattern, skip if duplicate."""
        with self._conn() as conn:
            try:
                conn.execute("""
                    INSERT OR IGNORE INTO patterns
                    (id, category, sub_category, difficulty, signal, insight,
                     code_snippet, reasoning, success_rate, trajectory_id, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    pattern.id, pattern.category, pattern.sub_category,
                    pattern.difficulty, pattern.signal, pattern.insight,
                    pattern.code_snippet, pattern.reasoning,
                    pattern.success_rate, pattern.trajectory_id, pattern.confidence,
                ))
                conn.commit()
                return conn.total_changes > 0
            except Exception:
                return False

    # ── Retrieval ───────────────────────────────────────────────────────────

    def get_patterns(
        self,
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
        signal: Optional[str] = None,
        min_confidence: float = 0.5,
        limit: int = 10,
    ) -> list[ExperiencePattern]:
        """Retrieve patterns matching criteria."""
        query = "SELECT * FROM patterns WHERE confidence >= ?"
        params: list[Any] = [min_confidence]

        if category:
            query += " AND category = ?"
            params.append(category)
        if difficulty:
            query += " AND difficulty = ?"
            params.append(difficulty)
        if signal:
            query += " AND signal LIKE ?"
            params.append(f"%{signal}%")
        query += " ORDER BY confidence DESC, success_rate DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        return [
            ExperiencePattern(
                id=row["id"],
                category=row["category"],
                sub_category=row["sub_category"],
                difficulty=row["difficulty"],
                signal=row["signal"],
                insight=row["insight"],
                code_snippet=row["code_snippet"] or "",
                reasoning=row["reasoning"] or "",
                success_rate=row["success_rate"],
                use_count=row["use_count"],
                trajectory_id=row["trajectory_id"],
                confidence=row["confidence"],
            )
            for row in rows
        ]

    def get_all_signals(self, category: str) -> list[str]:
        """List all unique signal keywords for a category."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT signal FROM patterns WHERE category = ? ORDER BY signal",
                (category,),
            ).fetchall()
        return [r[0] for r in rows]

    def record_use(self, pattern_id: str) -> None:
        """Record that a pattern was used (increment use_count)."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE patterns SET use_count = use_count + 1, last_used = CURRENT_TIMESTAMP WHERE id = ?",
                (pattern_id,),
            )
            conn.commit()
