---
trigger: always_on
description: Python and repo engineering standards. Always loaded.
---

# Engineering standards

## Python
- Python 3.11. Type hints on all public functions. `from __future__ import annotations` at top.
- Format and lint with ruff (config in pyproject.toml). Type-check with pyright. Do not disable rules
  inline without a one-line reason.
- Dataclasses or pydantic models for configs/records; no loose dicts crossing module boundaries.
- All tunable numbers (thresholds, cooldown days, lambda grid, buffer size, seeds, window sizes) live in
  `configs/*.yaml`, loaded once into a typed config object. No magic numbers in code.
- Logging via `logging`, not `print`, outside scripts. No bare `except:`.
- Pure functions for anything statistical (residuals, metrics, Fisher, replay sampling) so they are
  unit-testable without I/O.

## Reproducibility
- One `set_seed(seed)` helper seeds python, numpy, torch. Every experiment takes a seed and logs it.
- Every experiment run logs to MLflow: git commit hash, config file content, seed, data hash, metrics.
- Deterministic splits only; splits are chronological. Never shuffle across time.

## Structure
- Library code in `src/driftcl/<area>/`; thin CLI entrypoints in `scripts/`. Notebooks are for
  exploration only — logic that matters moves into `src/` with tests before it is used for results.
- Areas: data, simulator, drift, models, cl, baselines, serving, evaluation, dashboard.
- One responsibility per module; do not create a `utils.py` dumping ground.

## Dependencies and files
- Add a dependency only after asking; record why in `docs/DECISIONS.md`.
- Never commit data files, model weights, `mlflow.db`, `mlartifacts/`, `.env`, or large outputs.
- Prefer editing existing files over creating near-duplicates. No dead code, no commented-out blocks.

## Commits
Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`). One logical change per
commit. Never commit a failing test suite to `main`.
