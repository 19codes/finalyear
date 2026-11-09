---
description: Run a logged, reproducible experiment and record the result without embellishment.
---

# /run-experiment

Arguments: the experiment config path (e.g. `configs/exp_lambda_sweep.yaml`) and a seed list.

1. Confirm the working tree is clean and note the git commit hash. If dirty, ask the user to commit.
2. Confirm the MLflow server is running on `http://127.0.0.1:5000` (or use a SQLite URI directly).
3. Run the experiment via its `scripts/` entrypoint, once per seed. Never choose seeds after seeing
   results.
4. Each run must log to MLflow: commit hash, full config, seed, data hash, all metrics, wall-clock time.
5. Summarise results across ALL seeds (mean and spread). Do not drop a bad seed.
6. Append a short entry to `docs/PROJECT_STATE.md` under "Experiments" with run ids and the one-line
   takeaway. State plainly if the result does not favour the main system.
7. Do not edit configs after the fact to improve numbers. A new config is a new, separately logged run.
