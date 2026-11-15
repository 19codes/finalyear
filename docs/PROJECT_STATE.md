# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M3 — Metrics + evaluation harness + baselines (Status: COMPLETE — baselines + 5-seed evaluation sweep completed and documented in docs/results/baseline_benchmark.md; next: M4 freeze architecture (shared backbone + per-series heads), per docs/BUILD_PLAN.md)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-018 (D-013 accepted; D-004 provisional with pre-registered warm-up selection rules; D-015 accepted by team agreement, supervisor pending; D-018 pre-registered M3 baseline protocol accepted (retrain_every_days = 20 after timing rule; 5 evaluation seeds 42..46))
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 22 (#20 M3 baseline cadence/window, #21 §6.3.2 full lag windows instead of padding masks for MLP, #22 multi-seed count, resolved by D-018 #8)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md (including Section 7 updated with business-day active tier shift explanation)
- Milestone M1 completed and verified:
  - `src/driftcl/data/loader.py`: `load_and_clean_csv`, `clean_demand_dataframe`, `parse_order_demand`, `CleaningReport`, `MissingDateSeriesReport`
  - `src/driftcl/data/series.py`: `roll_weekend_to_business_day` (Sat +2, Sun +1), `aggregate_series_daily`, `compute_series_metadata`, `build_series_tables`, `save_series_tables`
  - `scripts/build_series.py` CLI generating full audit report matching pure-Python cross-check exactly
  - Parquet generation: `data/processed/series.parquet` (114,897 rows, 1,305 business days) and `series_meta.parquet` (94 series: 41 core, 22 extended, 31 sparse)
- Milestone M2 Slice 1 completed and merged to `main` (PR #3):
  - `src/driftcl/config.py`: typed `SimulatorConfig` (`cohort`, `start_date`, `end_date`), validation rules in `ProjectConfig` enforcing cohort in `{"all", "core", "extended", "sparse"}`, `end_date >= start_date`, and date boundaries within `[axis_start, axis_end]`.
  - `src/driftcl/simulator/stream.py`: `DemandObservation`, `TickEvent` with canonical byte encoding, `StreamSimulator` forward-only pure emitter (`Iterator[TickEvent]`).
  - `tests/test_simulator.py`: truncation invariance, golden SHA-256, chronological ordering, sub-window absolute tick indexing, empty ticks, input validation, exhaustion, synthetic cohort filtering, and real Parquet integration test.
- Milestone M3 Slice 1 completed and merged to `main` (PR #4, commit `01b80f0`):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `EvaluationConfig` (`min_history_days: 60`, `min_eval_days: 1`, `mase_seasonal_period: 5`, `mase_warmup_days: 60`) with cross-field validation.
  - `src/driftcl/evaluation/metrics.py` & `__init__.py`: `mae`, `rmse`, `wape` (unitless ratio), `compute_mase_scale` (frozen lag-5 pre-eval window ending strictly before `t0` from series' first record per D-012), `mase`, `SeriesEvalInput`, `SeriesMetrics`, `CohortMetrics`, `evaluate_series`, `evaluate_cohort`.
- Milestone M3 Slice 2 completed and merged to `main` (PR #5, commit `7af5848`):
  - `configs/project.yaml` & `src/driftcl/config.py`: added `eval_start_tick: 261` (2013-01-01; calendar 2012 warm-up = 261 business days; 1,044 of 1,305 ticks = 80.0% scored, fixed in advance per SPEC_ISSUES #10 / D-017) and `d013_trailing_zero_days: 30`, plus validation against axis length (`eval_start_tick < axis_len`).
  - `src/driftcl/evaluation/harness.py` & `__init__.py`: `Forecaster` protocol (`update`, `predict` reusing `SeriesKey`), `IssuedForecast`, `MaskedSeriesInfo`, `StreamForecastResult`, `TierReport`, `EvaluationReport`, strictly causal Stage 1 loop (`score -> update -> predict`, immediate snapshot & validation, trailing post-stream forecast excluded from table/hash, SHA-256 `canonical_hash`), and Stage 2 side-by-side unmasked (default D-012) vs diagnostic D-013 masked scoring across present tiers + `all` (`build_series_eval_inputs`, `score_forecast_result`, `evaluate_forecaster`).
  - `src/driftcl/baselines/reference.py` & `__init__.py`: `PersistenceForecaster` (`"persistence"`) and `SeasonalNaiveForecaster` (`"seasonal-naive"`, lag 5 with cold-start persistence fallback `buf[-1]`).
  - `tests/helpers.py`, `tests/test_simulator.py`, `tests/test_config.py`, `tests/test_harness.py`: 104 tests total passing (`22 test_series.py + 18 test_simulator.py + 17 test_loader.py + 16 test_metrics.py + 14 test_config.py + 15 test_harness.py + 2 test_smoke.py`), `ruff` and `pyright` clean.
- Milestone M3 Slice 3a completed and merged to `main` (PR #7, commit `78d3446`):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `ModelConfig`, `BaselinesConfig` (`retrain_every_days = 20`), `SelectionConfigItem`, `SelectionConfig` (`len(grid) <= 8`, `val_end_tick < eval_start_tick`).
  - `src/driftcl/reproducibility.py`: `set_seed`, isolated `make_fit_generator(seed, fit_count)`.
  - `src/driftcl/models/mlp.py`: `SharedMLPBackbone` + `SharedBackboneForecasterNet`.
  - `src/driftcl/baselines/neural.py`: causal calendar features, causal lag windows, frozen per-series scalers, persistence fallback, non-negative clamp, `BaseMLPForecaster`, and `StaticBaselineForecaster`.
  - 120 tests total passing, `ruff` and `pyright` clean.
- Milestone M3 Slice 3b completed and merged to `main` (PR #8):
  - `src/driftcl/baselines/neural.py`: pure function `is_retrain_tick(tick, eval_start_tick, cadence)`, `retrain_ticks(eval_start_tick, cadence, last_tick)`, `FullRetrainBaselineForecaster` (`"full-retrain"`, fresh init per retrain tick), `NaiveRetrainBaselineForecaster` (`"naive-retrain"`, warm start, fresh AdamW, window W=20), coverage counters `neural_forecast_count` and `fallback_forecast_count`.
  - `src/driftcl/baselines/selection.py`: D-004 warm-up selection runner `run_selection` (ticks 0..260, train 0..200, val 201..260, <= 8 configs, core macro-MASE, <= 1.02x float-safe tolerance inclusive, parameter count tie-breaker, NaN raises, MLflow candidate logging to `driftcl-selection`, `--out` writes only to given path).
  - `src/driftcl/evaluation/mlflow_logger.py`: standardized `log_evaluation_report` (`driftcl-selection` and `driftcl-evaluation`, tag `phase`, tag `git_clean`, custom `artifact_dir` support, forecast coverage metrics, flattened config params, `forecasts.parquet` with `category` and `warehouse` columns, `masked_series.json`, `resolved_config.yaml`, safety assertion `fit_count >= 1`).
  - `scripts/run_baseline.py`: CLI (`--mode selection|evaluate`), with injectable repo-state provider refusing `--mode evaluate` unless `selected_model.yaml` exists, is committed, and git tree is clean; required `--out` in selection mode; evaluate mode passes selected model config to logger.
  - `scripts/summarize_runs.py`: reads finished MLflow runs only, verifies seed and sha consistency (exits non-zero on duplicates/mismatches), formats mean +/- std table across seeds for core tier with run IDs, displays N Runs and aggregation labels, core count from logged metric.
  - Tests: 200 collected test items (172 test functions) across 12 files, root artifact guard, ruff and pyright clean.
- Milestone M3 D-004 warm-up selection completed (2026-11-15; run from clean main commit `7777d81f28c2a33a69fbf172172752f626ea55c9`; outcome committed as `configs/selected_model.yaml` in commit `b3efd8c`):
  - Pre-registered warm-up grid evaluated on ticks 0..260 (train 0..200, val 201..260, seed 42, relative tolerance 0.02).
  - Selected winner: candidate 3 (`hidden_dims = [32, 16]`, `dropout = 0.1`, `learning_rate = 0.003`, 4,880 parameters, run ID `d015bb02e69f4b4f8a364e780fdff601`), committed in `configs/selected_model.yaml`.
  - Untracked, git-ignored processed data SHA-256 verified:
    - `series.parquet`: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
    - `series_meta.parquet`: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
  - Evidence store: repo-root git-ignored `mlflow.db` and `mlartifacts/` (backed up outside the repo on 2026-11-15).
- Milestone M3 evaluation sweep completed (2026-11-15, commit `dad5e72ae264a8ea65e783fb2e07714a91f1952f`):
  - 17 evaluation runs across 5 baseline forecasters (`persistence`, `seasonal-naive`, `static`, `full-retrain`, `naive-retrain`) executed under evaluation protocol D-016/D-017/D-018.
  - Full documentation, provenance, per-run MASE, and analysis recorded in `docs/results/baseline_benchmark.md`.

## In progress / resume point
- Milestone M3 complete. Next: Milestone M4 (FREEZE architecture: shared backbone + per-series heads; spec deadline week 4, cannot slip):
  - Write the docs/DECISIONS.md entry that confirms or replaces the provisional D-004 backbone (a replacement after viewing evaluation results needs a new decision under D-018 item 9).
  - Model forward + shared mask/collate + tests including padding invariance, as listed in docs/BUILD_PLAN.md.
  - Planning input only, for M5 drift detection: analyse where static loses to full-retrain over time and by tier from logged forecasts.parquet artifacts (no new runs).

## Failing or skipped tests
- (none) — 200 collected test items (172 test functions) across 12 test files, ruff and pyright clean:
  - tests/test_baselines_neural.py: 37 (39 items)
  - tests/test_series.py: 22
  - tests/test_run_baseline.py: 14 (20 items)
  - tests/test_simulator.py: 18
  - tests/test_loader.py: 17
  - tests/test_selection.py: 18
  - tests/test_metrics.py: 16
  - tests/test_config.py: 15
  - tests/test_harness.py: 15
  - tests/test_mlflow_logger.py: 9
  - tests/test_summarize_runs.py: 9
  - tests/test_smoke.py: 2

## Experiments
> [!NOTE]
> Detailed benchmark tables, provenance, per-run MASE records, and analysis are recorded in [docs/results/baseline_benchmark.md](results/baseline_benchmark.md).
> Evidence lives in git-ignored repo-root `mlflow.db` and `mlartifacts/`, backed up outside the repo on 2026-11-15.
> Processed data in `data/processed/` is untracked and git-ignored. Verified SHA-256:
> - `series.parquet`: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
> - `series_meta.parquet`: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
> Selection runs (seed 42, tolerance 0.02, warm-up ticks 0..260 only, train 0..200, val 201..260): all 8 FINISHED, fit_count 1, neural_forecast_share 0.995, wall time about 59 seconds (timing, not a result), run from clean main commit `7777d81f28c2a33a69fbf172172752f626ea55c9`.
> Evaluation sweep runs (seeds 42–46, eval ticks 261..1304) run from clean commit `dad5e72ae264a8ea65e783fb2e07714a91f1952f`.

| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|
| 2026-11-15 | `f519154390944864a6f5038ec0007b7d` | cand 0: [32,16], drop=0.0, lr=0.001, 4880 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6575, eligible, not selected) |
| 2026-11-15 | `e395c31057ac4510939225baf99450c4` | cand 1: [32,16], drop=0.0, lr=0.003, 4880 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6548, eligible, not selected) |
| 2026-11-15 | `3ddfa386a26945d89b1bd15cbfbf5337` | cand 2: [32,16], drop=0.1, lr=0.001, 4880 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6599, eligible, not selected) |
| 2026-11-15 | `d015bb02e69f4b4f8a364e780fdff601` | cand 3: [32,16], drop=0.1, lr=0.003, 4880 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6521, SELECTED WINNER, committed to configs/selected_model.yaml) |
| 2026-11-15 | `81728c4c28df4bca9aa26af782c8be64` | cand 4: [64,32], drop=0.0, lr=0.001, 9632 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6601, eligible, not selected) |
| 2026-11-15 | `87a9a7de772d4a6d83cf29612cf71dd3` | cand 5: [64,32], drop=0.0, lr=0.003, 9632 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6793, ineligible > 2% tol, not selected) |
| 2026-11-15 | `8f50a116d9a4480f879d2c3a93e9724f` | cand 6: [64,32], drop=0.1, lr=0.001, 9632 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6590, eligible, not selected) |
| 2026-11-15 | `d6242dc2290e43349cdc383dda29d8fe` | cand 7: [64,32], drop=0.1, lr=0.003, 9632 params | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6614, eligible, not selected) |
| 2026-11-15 | `b08993c1c8ef4c649fe173556a692842` | persistence (reference baseline) | 42 | phase=evaluation: core macro-MASE 1.3785, pooled RMSE 270251.60, pooled WAPE 66.66% |
| 2026-11-15 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | seasonal-naive (reference baseline) | 42 | phase=evaluation: core macro-MASE 1.3589, pooled RMSE 273781.96, pooled WAPE 65.30% |
| 2026-11-15 | `e4df0a1df82f4a0fb595567ba7354650` | static baseline | 42 | phase=evaluation: core macro-MASE 0.9469 |
| 2026-11-15 | `582b43169fcc42c99ae01d452c16ce9e` | static baseline | 43 | phase=evaluation: core macro-MASE 0.9472 |
| 2026-11-15 | `3a2a435681b4477894274eb6a95a9a59` | static baseline | 44 | phase=evaluation: core macro-MASE 0.9486 |
| 2026-11-15 | `077c45cd1ee2488d9dae02fc088681a5` | static baseline | 45 | phase=evaluation: core macro-MASE 0.9454 |
| 2026-11-15 | `a2b46f6b8b03410ab83c564deccc6c17` | static baseline | 46 | phase=evaluation: core macro-MASE 0.9447 (static 5-seed mean: MASE 0.9466 ± 0.0015, fits 1) |
| 2026-11-15 | `e395181a9ac74602b731776502d9a691` | full-retrain baseline | 42 | phase=evaluation: core macro-MASE 0.9169 |
| 2026-11-15 | `67d023e4b141411baa4342c120443133` | full-retrain baseline | 43 | phase=evaluation: core macro-MASE 0.9179 |
| 2026-11-15 | `8a8a10125d7a4f22941f521043b6d064` | full-retrain baseline | 44 | phase=evaluation: core macro-MASE 0.9175 |
| 2026-11-15 | `da2395e0b601487e8152286e8a480757` | full-retrain baseline | 45 | phase=evaluation: core macro-MASE 0.9173 |
| 2026-11-15 | `fe67f952c2fb4721995db3c9058e3ab9` | full-retrain baseline | 46 | phase=evaluation: core macro-MASE 0.9159 (full-retrain 5-seed mean: MASE 0.9171 ± 0.0008, fits 53) |
| 2026-11-15 | `b4b5f013fd4849138b6efd58695c5d5a` | naive-retrain baseline | 42 | phase=evaluation: core macro-MASE 0.9250 |
| 2026-11-15 | `3ad3b1c98a8d4567b3a2731602f9fff2` | naive-retrain baseline | 43 | phase=evaluation: core macro-MASE 0.9235 |
| 2026-11-15 | `b9b7cd93a17f4b5793ac87950cd963db` | naive-retrain baseline | 44 | phase=evaluation: core macro-MASE 0.9255 |
| 2026-11-15 | `7db0a91dd949464dae886a9efcb38a6d` | naive-retrain baseline | 45 | phase=evaluation: core macro-MASE 0.9250 |
| 2026-11-15 | `f7ec042030a740dab2e0ffff198bb0f3` | naive-retrain baseline | 46 | phase=evaluation: core macro-MASE 0.9255 (naive-retrain 5-seed mean: MASE 0.9249 ± 0.0008, fits 53) |

## Open issues / questions for the team
- Supervisor: confirm novelty framing, that "baseline wins" is an acceptable reported outcome, and confirm D-015 `h = 1 business day` forecast horizon (team agreement relayed 2026-11-12; SPEC_ISSUES #16)
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-004 provisional: shared MLP backbone + per-series heads; pre-registered warm-up selection (ticks 0..260, at most 8 grid configs, macro MASE on core); confirm or replace by end of M4
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. M4: plan and execute the architecture freeze (D-004 confirm or replace, forward, mask/collate, padding-invariance tests) per docs/BUILD_PLAN.md
2. Supervisor consultation email with the baseline results (docs/results/baseline_benchmark.md)
3. Analyse where static loses to full-retrain over time and by tier from logged forecasts.parquet artifacts (no new runs); input to M5 drift-detection design

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
