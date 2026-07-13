"""
AgentLoop Evaluation Framework for NL2GPUsolver.

A comprehensive 5-tier evaluation system inspired by Alibaba's AgentLoop,
implemented locally without cloud dependencies.

Architecture:
    tracer/          →  Unified tracing layer (Langfuse + Phoenix)
    baselines/       →  Baseline runners (B, C, D, E)
    test_data/       →  In-distribution and OOD test sets
    evals/           →  Phoenix evaluators (Tier 1-5)
    experience/      →  Pattern mining and context injection
    ci_cd/           →  Local + regression gates
    analysis/        →  Statistical tests and reporting

Quick Start:
    # Run baseline D on ID test set (limit 5 for testing)
    python baselines/run_baseline.py --baseline D --limit 5

    # Run all baselines on all problems
    python baselines/run_baseline.py --baseline all --test-set both

    # Run CI/CD gate locally
    python ci_cd/local_gate.py --baseline D

    # Generate report
    python analysis/generate_report.py --format all
"""

__version__ = "1.0.0"
__agentloop_version__ = "local-v1"
