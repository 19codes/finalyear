# DECISIONS — lightweight decision log (examiners love this)

Format: ID, date, context, decision, alternatives rejected, status.

## D-001 Python 3.11 + uv
Context: PyTorch >= 2.0 needed for torch.func; river/statsmodels/lightgbm wheels are reliable on 3.11.
Decision: Python 3.11, dependencies managed by uv with a committed lockfile.
Rejected: conda (heavier, harder to reproduce for teammates), Python 3.13 (wheel gaps risk).
Status: accepted.

## D-002 Sanity baseline = LightGBM (not Prophet)
Context: Spec allows LightGBM or Prophet. Prophet installs are fragile on Windows.
Decision: LightGBM with lag/calendar features, retrained weekly in logical time. Holiday calendar comes
from the `holidays` package, shared with the reference model.
Status: accepted (revisit only if the team strongly prefers Prophet).

## D-003 Granularity (daily vs weekly) — OPEN
Decide in M1 after measuring sparsity. Default: daily series, with a minimum non-zero-day filter.

## D-004 Model architecture — OPEN, must be decided by end of M4 (spec week 4)
Candidates: (a) MLP over lag window + calendar features + series embedding; (b) small GRU backbone.
Default recommendation: (a) MLP backbone + per-series head. It is cheaper, easier to mask, and makes the
per-sample Fisher simple. Record the final choice and parameter count here.

## D-005 Experiment tracking
MLflow with SQLite backend (`sqlite:///mlflow.db`), local artifacts. No remote server.
