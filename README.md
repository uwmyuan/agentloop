# AgentLoop Evaluation Framework — Local Implementation

> A complete 5-tier evaluation system for NL2GPUsolver skill, inspired by Alibaba's AgentLoop and implemented entirely locally with Langfuse + Phoenix.

## Architecture

```
agentloop/
├── tracer/              # Unified tracing layer
│   ├── unified_tracer.py       # Parallel Langfuse + Phoenix tracing
│   ├── langfuse_tracer.py      # 7-phase solver trace + ATIF export
│   ├── phoenix_tracer.py       # Phoenix span formatting
│   ├── shadow_git_tracker.py   # Invisible file-change tracking
│   ├── langfuse_to_atif.py     # ATIF v1.6 format conversion
│   ├── skill_wrapper.py        # All-tracer integration entry point
│   └── setup_datasets.py       # Dataset initialization
├── baselines/           # Baseline comparison suite
│   ├── direct_llm.py           # Baseline B — zero-shot LLM
│   ├── generic_agent.py         # Baseline C — generic ReAct agent
│   ├── skill_wrapper.py         # Baseline D — skill (instrumented)
│   └── run_baseline.py          # Multi-baseline runner with checkpoint
├── test_data/          # Test problem suites
│   ├── id_problems.json         # 25 in-distribution problems
│   └── ood_problems.json         # 15 out-of-distribution problems
├── evals/              # Phoenix evaluator layer
│   ├── __init__.py             # 8 evaluators + Tier 1-5 scoring
│   └── phoenix_evaluators.py   # Public API exports
├── experience/          # Experience library
│   ├── pattern_miner.py          # Extract patterns from solved trajectories
│   └── context_injector.py       # Inject patterns into new prompts
├── ci_cd/              # CI/CD gates
│   ├── local_gate.py            # Local pre-commit / pre-push gate
│   └── regression_gate.py        # Langfuse experiment comparison
├── analysis/            # Statistical analysis
│   ├── __init__.py             # Statistical tests + report generator
│   └── generate_report.py       # CSV + Markdown + JSON reports
├── docker-compose.agentloop.yml  # Langfuse + Phoenix orchestration
├── .env.example                 # Environment variable template
└── README.md                   # This file
```

## 5-Tier Evaluation System

| Tier | Category | Evaluators | Threshold |
|------|----------|------------|-----------|
| **1** | Correctness | `ObjectiveAccuracyEvaluator` + `ConstraintSatisfactionEvaluator` | Exact/ε-match; 100% satisfaction |
| **2** | First-attempt | `FirstAttemptSuccessEvaluator` + `StatusMatchEvaluator` | ≥60% first-try; status match |
| **3** | Efficiency | `EfficiencyEvaluator` (tokens, cost, time) | ≤5× baseline |
| **4** | Code quality | `CodeQualityEvaluator` + `ErrorCategoryEvaluator` | AST-valid; error-free |
| **5** | Craftedness | `CraftednessEvaluator` (intent→code signal alignment) | ≥50% alignment |

## 4 Baseline Comparison Protocol

| Baseline | Method | Purpose |
|----------|--------|---------|
| **B** | Direct LLM (zero-shot, no tooling) | Absolute floor |
| **C** | Generic ReAct agent (LangChain) | Generic scaffolding floor |
| **D** | NL2GPUsolver skill (no experience) | Current skill performance |
| **E** | NL2GPUsolver + Experience Library | Skill + memory improvement |

## Quick Start

### 1. Setup

```bash
cd evaluation/agentloop

# Start Langfuse + Phoenix
docker compose -f docker-compose.agentloop.yml up -d

# Copy and configure environment
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# Initialize Langfuse datasets
python tracer/setup_datasets.py

# Install dependencies
pip install openai langfuse-otel openinference-python
```

### 2. Run Evaluation

```bash
# Run all baselines on ID test set (quick test, 5 problems)
python baselines/run_baseline.py --baseline all --limit 5

# Run full evaluation
python baselines/run_baseline.py --baseline all --test-set both

# Run Baseline D with experience injection (Baseline E)
python baselines/run_baseline.py --baseline E --test-set id

# Resume from checkpoint
python baselines/run_baseline.py --baseline D --resume
```

### 3. Run CI/CD Gate

```bash
# Local gate (pre-commit hook safe)
python ci_cd/local_gate.py --baseline D --strict

# Regression gate (after skill changes)
python ci_cd/regression_gate.py --baseline D --baseline-file ./results/baseline_best.json
```

### 4. Generate Reports

```bash
# All formats
python analysis/generate_report.py --format all

# CSV table for spreadsheet analysis
python analysis/generate_report.py --format csv

# Markdown report for documentation
python analysis/generate_report.py --format md --include-individual
```

## Test Data

- **ID (In-Distribution)**: 25 problems covering LP (easy/medium), MILP (knapsack/assignment/integer), TSP, VRP, edge cases (infeasible/unbounded)
- **OOD (Out-of-Distribution)**: 15 problems covering transportation, lot-sizing, portfolio (QP), flow shop scheduling, set covering, facility location, ATSP, network flow, NLP, piecewise linear, robust LP

## Environment Variables

```bash
OPENAI_API_KEY=sk-...           # Required
OPENAI_MODEL=gpt-4o             # Optional (default: gpt-4o)
LANGFUSE_PUBLIC_KEY=...         # Optional (for Langfuse cloud)
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
PHOENIX_ENDPOINT=http://localhost:6006
AGENTLOOP_EXPERIENCE_DB=./experience/experience.db
```

## AgentLoop → Local ATIF Mapping

| AgentLoop Concept | Local Implementation |
|-------------------|---------------------|
| ATIF trace export | `langfuse_to_atif.py` (ATIF v1.6 format) |
| AgentLoop datasets | Langfuse + Phoenix dataset APIs |
| Auto-experience extraction | `experience/pattern_miner.py` |
| Dynamic context injection | `experience/context_injector.py` |
| Agent-as-a-Judge | `evals/__init__.py` Phoenix evaluators |
| CI/CD baseline gate | `ci_cd/local_gate.py` + `regression_gate.py` |

## File Count

```
tracer/         9 files
baselines/      4 files
test_data/      2 files
evals/          2 files
experience/     3 files (incl. __init__)
ci_cd/          3 files (incl. __init__)
analysis/       2 files
Root            3 files
─────────────────────────────
Total          28 files + README
```

## Notes

- **Baseline C** uses a simplified ReAct stub. For full LangChain/LangGraph evaluation, replace `baselines/generic_agent.py` with a real LangGraph agent.
- **Baseline E** requires running `experience/pattern_miner.py` on solved trajectories first to populate the experience DB.
- All baseline results are saved to `results/` with checkpoint support for resumable runs.
- Phoenix evaluators are threshold-configurable per-evaluator via `run_phoenix_evaluation()` `thresholds` parameter.
