# AGENTS.md — driftcl (Drift-Aware Continual Learning for Retail Demand Forecasting)

This is a final-year engineering project (team of 4). The authoritative design is
`docs/project_specification_v7.md`. Detailed rules live in `.agents/rules/`. Read them.

## What we are building
An MLOps pipeline that replays historical retail demand as a stream, detects *structural* drift on
seasonally-adjusted residuals, and retrains a shared-backbone / per-series-head PyTorch model with
online EWC + scoped Experience Replay. Compared against: static, full-retrain, naive-retrain,
LightGBM, and a per-series (no shared backbone) variant. The research stance is honest
characterization — a simple baseline winning is a valid result. NEVER tune or edit results to make
the main system "win".

## Stack
Python 3.11, PyTorch (>=2.1, `torch.func`), pandas/numpy, river (ADWIN, Page-Hinkley), statsmodels,
LightGBM, MLflow (SQLite backend), FastAPI, Streamlit, pytest, ruff, pyright. Package manager: `uv`.
Package layout: `src/driftcl/<area>/`.

## Commands
- Install: `uv sync --extra dev` (PyTorch CPU wheel is configured in pyproject.toml)
- Verify environment: `uv run python scripts/verify_env.py`
- Lint/format: `uv run ruff check . && uv run ruff format .`
- Types: `uv run pyright`
- Tests: `uv run pytest -q`
- MLflow UI: `uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000`

## Ground rules (short form — details in .agents/rules/)
1. Work in small vertical slices from `docs/BUILD_PLAN.md`. One milestone at a time.
2. Plan before coding; show the plan; wait for approval on anything touching >3 files.
3. Never fabricate numbers, citations, or results. If something was not run, say so.
4. Time order is sacred: no future leakage into features, references, scalers or validation.
5. Update `docs/PROJECT_STATE.md` at the end of every session (use the /session-handoff workflow).
6. Ask before: adding a dependency, changing the model architecture, changing metrics, deleting files,
   running anything destructive, or deviating from the spec. Record decisions in `docs/DECISIONS.md`.
7. Secrets never go in the repo. `.env` is git-ignored; `.env.example` is committed.

## Definition of done (every slice)
Code + tests pass + ruff/pyright clean + docs/PROJECT_STATE.md updated + a commit with a conventional
message. If a slice produces numbers, the exact command, config, seed and MLflow run id are recorded.
