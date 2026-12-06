# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M5-1 - Natural-drift screening script, tests, and single run (Status: COMPLETE; Stage-I visual demo & slide charts added; next: M5-2 reference model and ADWIN detector v1).

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-030 (D-013 accepted; D-004 confirmed architecture freeze 2026-11-16; D-015 accepted by team agreement; D-018 pre-registered M3 baseline protocol accepted; D-019 supervisor delegation, h = 1 primary, h = 5 secondary, and protocol additions; D-020 decision-map framing, justified criterion, and drift-triggered comparator; D-021 global LightGBM baseline pulled forward as M8a with 20-business-day cadence; D-022 baseline determinism via isolated per-fit generators; D-023 compute and provenance logging contract; D-024 global LightGBM baseline pre-registration; D-025 compute reporting policy and deferred timing protocol; D-026 no-new-runs forecast analysis pre-registration; D-027 D-026 implementation clarifications; D-028 holiday calendar and suppression window; D-029 return days and the Category_028 x Whse_A value -107,497; D-030 natural-drift screening protocol)
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 27 (#16 amended with team delegation, #20 M3 baseline cadence/window, #21 amended with M4 sample-level boolean mask freeze, #22 multi-seed count resolved by D-018 #8, #23 drift-triggered naive fine-tune comparator in M6, #24 global LightGBM baseline pulled forward as M8a, #25 dead test config keys data_dir and artifacts_dir fixed in H1, #15 amended by D-028, #26 holiday window unit, #27 screening labels are not hand-edited)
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
  - Tests: 200 collected test items (192 test functions) across 12 files, root artifact guard, ruff and pyright clean.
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
- Test fix PR #11 (commit 3f2edd4, merge 408523d): tests/test_run_baseline.py and tests/test_selection.py now snapshot configs/selected_model.yaml (bytes + mtime) instead of asserting it does not exist.
- M4 slice 4a, PR #12 (commit 8452bce, merge 00225ee): src/driftcl/models/batching.py (SampleBatch, collate_samples, masked_l1_loss, masked_mean) and tests/test_batching.py (23 tests).
- M4 closing slice: D-004 closing entry, D-019 to D-021, SPEC_ISSUES #16/#21 amended and #23/#24 added, BUILD_PLAN updated (M6, M8a, M10), one extra masked_mean test.
- Hardening slice H1:
  - `src/driftcl/config.py`: configured all typed Pydantic models with `model_config = ConfigDict(extra="forbid")`. Untyped sections remain dicts.
  - `configs/project.yaml`: aligned model block with `configs/selected_model.yaml` (hidden_dims [32, 16], dropout 0.1, lr 0.003, weight_decay 1e-4, epochs 15, batch_size 1024, lag_window 20, loss l1).
  - `tests/test_config.py`: added tests that unknown keys in typed sections raise ValidationError, real configs load, and project.yaml model block equals selected_model.yaml; updated stale model asserts to frozen values.
  - `tests/test_baselines_neural.py`: added `test_training_windows_per_series_standardization` asserting exact standardised lags and target received by net, proven to fail if mean subtraction is removed.
  - `tests/test_run_baseline.py`: removed dead config keys `paths.data_dir` and `paths.artifacts_dir` and routed tests to tmp_path URIs (SPEC_ISSUES #25).
  - `docs/DECISIONS.md`: added D-022 on baseline generator determinism under supervisor delegation.
- Hardening slice H2 (commit 2b27abd, merged as 1efb836 in PR #15):
  - `src/driftcl/baselines/neural.py`: added `fit_wall_time_seconds_total`, `optimizer_steps_total`, and `train_samples_total` accumulators across all fits in `BaseMLPForecaster.fit_on_history` without altering random-number generator use or computation.
  - `scripts/run_baseline.py`: added `compute_file_sha256` helper to log lowercase SHA-256 digests (`data_series_sha256`, `data_series_meta_sha256`) of processed parquet files; passed `fit_wall_time_seconds`, `optimizer_steps_total`, and `train_samples_total` via `extra_metrics` in evaluate mode for neural models only (omitted for reference baselines); removed dead `getattr(cfg.paths, "artifacts_dir", None)`.
  - `src/driftcl/baselines/selection.py`: removed dead `getattr(config.paths, "artifacts_dir", None)`.
  - `tests/test_baselines_neural.py`: added tests for partial-batch counter arithmetic (`epochs * ceil(n / batch)` and `epochs * n`), multi-fit accumulation, and fake-clock wall-time accumulation; tested under mutants.
  - `tests/test_run_baseline.py`: added unit tests for `compute_file_sha256` and evaluate CLI logging data hashes and compute metrics (and asserting their absence for persistence).
  - `docs/DECISIONS.md`: added D-023 compute and provenance logging contract.
- Slice M8a-0 pre-registration completed (2026-11-18):
  - `docs/DECISIONS.md`: recorded D-024 fixing global LightGBM baseline design, 8-candidate pre-registered selection grid, compute contract, and provenance keys.
  - `.agents/rules/03-ml-invariants.md`: updated rule 20 to specify global LightGBM retrained every 20 business days (D-021, D-024).
  - `docs/BUILD_PLAN.md`: expanded M8a into three T0 slices: M8a-1 (forecaster in `gbm.py`), M8a-2 (selection runner and guards), and M8a-3 (selection and evaluation sweeps).
- Milestone M8a Slice 1 (M8a-1) completed (2026-11-18):
  - `src/driftcl/config.py`: typed `LightGBMConfig` with Pydantic validation (`extra="forbid"`, `num_leaves >= 2`, `learning_rate > 0`, `n_estimators >= 1`, `min_child_samples >= 1`).
  - `src/driftcl/baselines/gbm.py`: `GlobalLightGBMBaselineForecaster(FullRetrainBaselineForecaster)` implementing 28-feature global LightGBM (`objective="regression_l1"`, `n_jobs=1`, `deterministic=True`, `force_row_wise=True`, `bagging_fraction=0.8`, `bagging_freq=1`, `feature_fraction=0.8`, `verbose=-1`, `categorical_feature=[27]`), per-series frozen scalers, cold-start persistence fallback, non-negative clamp, and D-024 compute accounting (`fit_wall_time_seconds_total`, `optimizer_steps_total` from `booster_.current_iteration()`, `train_samples_total = n_samples * rounds_trained`).
  - `src/driftcl/baselines/__init__.py`: exported `GlobalLightGBMBaselineForecaster` and `LightGBMConfig`.
  - `src/driftcl/baselines/neural.py`: verified completely untouched (0 lines diff).
  - `tests/test_baselines_gbm.py`: 14 unit and integration tests covering parameter capture, categorical feature handling, lag standardization, calendar/series-index columns, compute accounting, fallback, un-scaling, non-negative clamp, repeat-run identity, truncation invariance, feature-vector layout, and evaluation harness integration. Mutation-checked during review.
- Milestone M8a Slice 2 (M8a-2) completed (2026-11-19):
  - `src/driftcl/config.py`: added `DEFAULT_LIGHTGBM_GRID` (8 candidates matching D-024 order) and `lightgbm_grid: tuple[LightGBMConfig, ...]` on `ProjectConfig` with validation `1 <= len <= 8`.
  - `configs/project.yaml`: added `lightgbm_grid:` list of 8 candidates matching D-024.
  - `src/driftcl/baselines/gbm_selection.py`: implemented `lightgbm_candidate_key`, `select_best_lightgbm_candidate` (with D-024 tie-breaking: complexity -> leaves -> MASE), `load_selected_lightgbm_config`, and `run_lightgbm_selection` (single-fit guarantee on warmup data <= train_end_tick, MLflow candidate logging to `driftcl-selection` with eligible and selected tags).
  - `src/driftcl/baselines/__init__.py`: exported LightGBM selection symbols.
  - `scripts/run_baseline.py`: added `--model lightgbm` and `--selected-lightgbm`; pre-flight evaluate guard verifies `selected_lightgbm.yaml` before touching data; evaluate logs `selected_lightgbm_sha256`, `lightgbm_version`, data hashes, hyperparameters, and compute metrics; selection mode supports `--model lightgbm`.
  - `scripts/summarize_runs.py`: added `lightgbm` to canonical model ordering and enforced `selected_lightgbm_sha256` consistency across runs.
  - `tests/test_lightgbm_selection.py`, `tests/test_config.py`, `tests/test_run_baseline.py`: unit and integration tests covering selection rules, single fit, leakage guard, CLI evaluate/selection guards, MLflow logging, provenance, and compute metrics.
  - `src/driftcl/baselines/neural.py`, `src/driftcl/baselines/gbm.py`, `src/driftcl/baselines/selection.py`, `src/driftcl/evaluation/mlflow_logger.py`: verified byte-identical (0 lines diff).
- Milestone M8a Slice 2b (M8a-2b) completed (2026-11-28, PR #20, feature commit `631ffe4`, merge `e3c746e`):
  - `tests/test_summarize_runs.py`: added 3 unit tests covering `scripts/summarize_runs.py` LightGBM extensions: `test_summarize_runs_detects_differing_selected_lightgbm_sha256` (detects a differing selected_lightgbm_sha256), `test_summarize_runs_accepts_consistent_selected_lightgbm_sha256` (accepts a consistent one), and `test_summarize_runs_orders_lightgbm_after_naive_retrain_before_unknown` (orders lightgbm after naive-retrain and before unknown models).
- Milestone M8a Slice 3 (M8a-3) completed (2026-11-28):
  - Selection sweep on warm-up data (ticks 0..260, train 0..200, val 201..260, seed 42) executed from clean main commit `e038154`; all 8 candidates evaluated and logged to `driftcl-selection`; candidate 0 selected (`num_leaves = 15`, `learning_rate = 0.03`, `n_estimators = 200`, `min_child_samples = 20`, val core macro-MASE 0.6521, run ID `2f1cb1dbf260490fbc2bfa750c2a2120`); outcome committed to `configs/selected_lightgbm.yaml` in PR #19 (commit `d1b40f6`, merge `e0edc69`).
  - 5-seed evaluation sweep executed from clean commit `e0edc699eff14cd424e2e9cf2b170bbc2d4dcc54`; all 5 runs (`seeds 42..46`) logged to `driftcl-evaluation` under `phase=evaluation` with complete compute metrics and data hashes.
  - Independent timing session (20 runs in `timing_2026-11-28/mlflow.db` run at commit `e3c746e`) confirmed 100% bit-identical reproducibility on `canonical_hash` and `unmasked_core_macro_mase` across all 20 runs while documenting laptop timing noise (D-025); evidence for compute and reproducibility only; the headline accuracy rows remain the 22 evaluation runs in the main store.
  - Benchmark results, per-tier tables, selection mechanics, compute accounting, and analysis documented in `docs/results/baseline_benchmark.md`.
- AN1-0 (2026-11-28): D-026 fixes the analysis protocol (gate, seed averaging, paired moving-block bootstrap with L = 5, 20, 60, over-time, MASE-scale check, lower-volume hypothesis) before any forecast file is analysed. All 22 forecasts.parquet files verified present and aligned (94,354 rows, 94,342 scored, 94 series).
- Milestone AN1-1 completed (2026-11-29):
  - `src/driftcl/analysis/panel.py`: `SeriesKey` (`tuple[str, str]`), `build_abs_error_matrix` (NaN cell on unscored/missing, duplicate and non-finite validations), `assert_same_valid_pattern` (validates matching shapes and NaN patterns with offending key named), `average_abs_errors` (elementwise mean with NaN-pattern validation), `SeriesInfo`, `build_series_info` (inclusion flags and volume from official `SeriesMetrics`), `tier_mask` (`all` and tier filter).
  - `src/driftcl/analysis/bootstrap.py`: `make_block_weights` (vectorised moving-block bootstrap with exact truncation logic), `weighted_series_mae` (vectorised matrix product without Python loops), `macro_metric_point` (unweighted point estimate reproducing `evaluate_cohort`), `macro_metric_samples` (per-resample means dropping zero-weight/excluded/non-finite-scale series without warnings), `paired_macro_samples` (vectorised paired differences across models), `percentile_interval` (linear empirical percentiles), `paired_difference`, `spearman_rho` (pure numpy with average ranks for ties), `log_mae_ratio`, `spearman_rows`, `lower_volume_point` (volume vs log MAE ratio rank correlation), `lower_volume_samples` (resample distribution of volume rank correlations).
  - `src/driftcl/analysis/summaries.py`: `quantile_summary` (min, p10, p25, p50, p75, p90, max on finite values), `top_k_share` (largest k finite values share of sum), `win_counts` (strict pairwise comparisons with ties), `yearly_macro_mase` (per-year macro-MASE and series count handling absent and invalid-scale series).
  - `src/driftcl/analysis/gate.py`: `GateError`, `StreamContext`, `TierSummary`, `load_stream_context` (replays StreamSimulator collecting pre-eval history and first-seen ticks with specified configs), `score_forecasts_like_logger` (reconstructs table and invokes `score_forecast_result`), `compare_to_logged` (strict count matching, relative tolerance on floats, NaN==NaN), `logged_tier_summary` (builds TierSummary from MLflow metric names without inventing counts).
  - `tests/test_analysis_panel.py`, `tests/test_analysis_bootstrap.py`, `tests/test_analysis_summaries.py`, `tests/test_analysis_gate.py`: 41 unit and equivalence tests verifying seed-average identity, block construction, tie ranking, gate failure detection, and mathematical equivalence between official evaluation report, logger recompute, and panel calculation.
- AN1-2 (history: script built; it was run against the real store on 2026-12-04, see the entry "Milestone AN1-2 run and AN1-3 reading" below):
  - `docs/DECISIONS.md`: appended D-027 fixing implementation clarifications (fresh RNG per block length, 6 formal pairs x 3 formal tiers, distinguishability/sign-flip rule, L=20 interpretation rule, seed-average identity check, tick/series/inclusion consistency, NaN lower-volume bootstrap handling, 22-run discovery and SHA-256 verification).
  - `src/driftcl/analysis/report.py` & `__init__.py`: pure report computation and deterministic ASCII markdown renderer implementing all 10 sections and rule labels of D-026/D-027 (`compute_analysis_results`, `render_forecast_analysis_markdown`, `analyze_and_render`, `classify_distinguishability`, `classify_interpretation`, `classify_lower_volume_verdict`, `evaluate_seed_average_identity`, D-027 constants).
  - `scripts/analyze_forecasts.py`: CLI and `run_analysis` orchestrating SHA-256 checks, MLflow run discovery, artifact download, per-run gate, official scorer inclusion/scale consistency, seed-average identity verification, `--gate-only` table output, and report generation (tested on synthetic SQLite MLflow stores at that time; later run against the real store, see below).
  - `tests/test_analysis_report.py`, `tests/test_analyze_forecasts_script.py`: 32 unit, independent-oracle, and isolated synthetic SQLite MLflow integration tests covering determinism, pair direction, oracle intervals/scale checks/over-time/win counts/lower-volume/median r_s, rule classifications, boundary cases, missing-tier GateError handling, isolated hard stops, 10-section report structure with zero prose conclusions, and D-027 constants.
- Milestone AN1-2 run and AN1-3 reading (2026-12-04):
  - Executed at commit `73539e4` using command `uv run python scripts/analyze_forecasts.py` (all D-026/D-027 defaults).
  - Gate verification: PASS across all 22 runs x 4 tiers and all 32 seed-average identity rows.
  - Generated `docs/results/forecast_analysis.md` (SHA-256 `5434EDD119087ADEC65B21E21E28F0AAE788E9D27D2953E27063856C0A9CD36C`); second reproducibility run to a temporary file differed only in the Command line and clean flag (`clean: False` due to untracked report).
  - Added reading [docs/results/forecast_analysis_reading.md](results/forecast_analysis_reading.md) and updated [docs/results/baseline_benchmark.md](results/baseline_benchmark.md), [docs/BUILD_PLAN.md](BUILD_PLAN.md), and [docs/PROJECT_STATE.md](PROJECT_STATE.md); no code or test changes (test count unchanged at 336).
- Slice M5-0 (2026-12-04, docs only, no code, config or test change; test count unchanged at 336 collected):
  - docs/DECISIONS.md: D-028 (holiday calendar: IN + US union, window chosen by a 10 percent calendar-only suppression budget, unit business ticks), D-029 (return days; the stream target is max(net, 0) so -107,497 is never used by a model; detectors read demand only), D-030 (pre-registered natural-drift screening protocol, defines "qualifying" for D-020 6, includes synthetic design evidence).
  - Read-only probe of the real parquet (2026-12-04, not a protocol output): Category_028 x Whse_A has 13 return days (all target 0; 2 in warm-up, 11 in evaluation; the -107,497 day is tick 462, 2013-10-09). The 15 sparse series outside the macro-MASE set are fully explained: 12 with no pre-evaluation history, 1 with 25 pre-evaluation observations (Category_012 x Whse_A), and 2 with a frozen lag-5 MASE scale of exactly 0 (Category_025 x Whse_S and Category_010 x Whse_S); 16 series are in the set.
  - docs/results/baseline_benchmark.md item 7 wording and docs/results/forecast_analysis_reading.md section 2 updated accordingly; docs/BUILD_PLAN.md rows M5-0, M5-1, M5-2; SPEC_ISSUES #15 amended, #26 and #27 added.

- Slice M5-1 (2026-12-06, merged to `main` commit `7a83158` + report `342d68e`):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `ReferenceModelConfig` and `DriftConfig` (`extra="forbid"`), set `holiday_window_days: 0` per D-028 10%-budget rule on locked `holidays 0.108`.
  - `src/driftcl/drift/screening.py`, `src/driftcl/drift/__init__.py`, `scripts/screen_natural_drift.py`: D-030 Pelt (`l2`, `min_size=8`, `jump=2`, `pen=3*sigma_hat^2*ln(208)`) screening strictly on `demand`, D-028 calendar-only suppression counts, D-030 item 8 seeded synthetic calibration, SHA-256 input gate, and report generator.
  - `tests/test_config.py` (+1 test) & `tests/test_screen_natural_drift.py` (7 tests): config bounds/`extra="forbid"`, D-028 `w=0` check, `sigma_hat`, `52k +/- 4` recurrence guard, eligibility/degenerate accounting, `demand_net` isolation, `D-020 #6` outcome switch, synthetic calibration reproducibility, and CLI SHA-256 hard stop.
  - Single run on clean `main` generated `docs/results/natural_drift_screening.md`: `94` series (`79` screened, `13` ineligible, `2` degenerate), `N_qual = 53` (`core=37, extended=13, sparse=3`), `N_strong = 38` (`core=31, extended=7, sparse=0`), `10` seasonal-recurrent qualifying events excluded, `378` return days in screened window (`484` overall), D-020 #6 outcome = `natural_drift_primary`, D-028 `w = 0` (`8.0%` warm-up union).
- Stage-I visual demo & chart export (2026-12-06):
  - `scripts/export_stage1_charts.py`: generates 5 presentation PNG charts into `scratch/stage1_charts/` from processed Parquet, logged `mlartifacts/` seed-42 forecasts, `baseline_benchmark.md` / `forecast_analysis.md`, and `M5-1` screening.
  - `scripts/demo_stage1.py`: read-only Streamlit Stage-I explorer (`Scope & Progress`, `Stream Replay & Drift Breaks`, `Forecast vs. Actual`, `Benchmark & Drift Proof`).

## In progress / resume point
- Next = M5-2: reference model (seasonal-naive + holiday regressors, frozen between quarterly refreshes) and ADWIN detector v1 with holiday suppression and warm-up residual normalizer (D-029 5).

## Failing or skipped tests
- (none) - 344 collected test items (336 test functions) across 22 test files, ruff and pyright clean:
  - tests/test_analysis_bootstrap.py: 17
  - tests/test_analysis_gate.py: 11
  - tests/test_analysis_panel.py: 8
  - tests/test_analysis_report.py: 13
  - tests/test_analysis_summaries.py: 5
  - tests/test_analyze_forecasts_script.py: 19
  - tests/test_baselines_gbm.py: 14
  - tests/test_baselines_neural.py: 41 (43 items)
  - tests/test_batching.py: 24
  - tests/test_config.py: 20
  - tests/test_harness.py: 15
  - tests/test_lightgbm_selection.py: 7
  - tests/test_loader.py: 17
  - tests/test_metrics.py: 16
  - tests/test_mlflow_logger.py: 9
  - tests/test_run_baseline.py: 21 (27 items)
  - tests/test_screen_natural_drift.py: 7
  - tests/test_selection.py: 18
  - tests/test_series.py: 22
  - tests/test_simulator.py: 18
  - tests/test_smoke.py: 2
  - tests/test_summarize_runs.py: 12

## Experiments
> [!NOTE]
> Detailed benchmark tables, provenance, per-run MASE records, and analysis are recorded in [docs/results/baseline_benchmark.md](results/baseline_benchmark.md).
> Evidence lives in git-ignored repo-root `mlflow.db` and `mlartifacts/`, backed up outside the repo on 2026-11-15 and again on 2026-11-28 (`D:\final_year_project_v2\backup_2026-11-28`). The timing store at `D:\final_year_project_v2\timing_2026-11-28` (outside the repo, 20 runs at commit `e3c746e`) is evidence for compute and reproducibility only and is not part of that backup.
> Processed data in `data/processed/` is untracked and git-ignored. Verified SHA-256:
> - `series.parquet`: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
> - `series_meta.parquet`: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
> Neural selection runs (seed 42, tolerance 0.02, warm-up ticks 0..260 only, train 0..200, val 201..260): all 8 FINISHED, fit_count 1, neural_forecast_share 0.995, wall time about 59 seconds (timing, not a result), run from clean main commit `7777d81f28c2a33a69fbf172172752f626ea55c9`.
> LightGBM selection runs (seed 42, tolerance 0.02, warm-up ticks 0..260 only, train 0..200, val 201..260): all 8 FINISHED, fit_count 1, run from clean commit `e038154`.
> M3 evaluation sweep runs (seeds 42–46, eval ticks 261..1304) run from clean commit `dad5e72ae264a8ea65e783fb2e07714a91f1952f`.
> LightGBM evaluation sweep runs (seeds 42–46, eval ticks 261..1304) run from clean commit `e0edc699eff14cd424e2e9cf2b170bbc2d4dcc54`.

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
| 2026-11-27 | `2f1cb1dbf260490fbc2bfa750c2a2120` | lgbm cand 0: leaves=15, lr=0.03, n_est=200, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6521, SELECTED WINNER, committed to configs/selected_lightgbm.yaml) |
| 2026-11-27 | `db0d2b16d3ce4b1ea4a11da08d8cf4f9` | lgbm cand 1: leaves=15, lr=0.03, n_est=400, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6529, eligible, not selected) |
| 2026-11-27 | `63854c3c543f4f3eb44fa5a15117b8f6` | lgbm cand 2: leaves=15, lr=0.10, n_est=200, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6558, eligible, not selected) |
| 2026-11-27 | `b203b0d40d7f404f8b0a6c438ab3ec1b` | lgbm cand 3: leaves=15, lr=0.10, n_est=400, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6612, eligible, not selected) |
| 2026-11-27 | `29412296f1514eb092be147bee417099` | lgbm cand 4: leaves=31, lr=0.03, n_est=200, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6548, eligible, not selected) |
| 2026-11-27 | `2bb2320d4cd244c989c22058d54c2db9` | lgbm cand 5: leaves=31, lr=0.03, n_est=400, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6577, eligible, not selected) |
| 2026-11-27 | `7db7a6faa0f74954882bcb8e39a62164` | lgbm cand 6: leaves=31, lr=0.10, n_est=200, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6597, eligible, not selected) |
| 2026-11-27 | `cc268337e89346c6b2f427d2a2fdfdeb` | lgbm cand 7: leaves=31, lr=0.10, n_est=400, min_child=20 | 42 | validation, warm-up only, used for selection; NOT a headline result (val core macro-MASE 0.6662, ineligible > 2% tol, not selected) |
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
| 2026-11-27 | `908f3275fb514a37a678c68b30213ff3` | lightgbm baseline | 42 | phase=evaluation: core macro-MASE 0.9260, pooled RMSE 204253.82, pooled WAPE 47.46% |
| 2026-11-27 | `7a77befe00084c32a05de2b2f75749a5` | lightgbm baseline | 43 | phase=evaluation: core macro-MASE 0.9251, pooled RMSE 203534.04, pooled WAPE 47.27% |
| 2026-11-27 | `8ec35bfda9284dc190543cf3670204d8` | lightgbm baseline | 44 | phase=evaluation: core macro-MASE 0.9251, pooled RMSE 203831.87, pooled WAPE 47.33% |
| 2026-11-27 | `95e0d54e247b40b3a99e48951c714268` | lightgbm baseline | 45 | phase=evaluation: core macro-MASE 0.9258, pooled RMSE 203985.83, pooled WAPE 47.38% |
| 2026-11-27 | `2e90ab2b0fc047e38392b3115d93954d` | lightgbm baseline | 46 | phase=evaluation: core macro-MASE 0.9257, pooled RMSE 203782.48, pooled WAPE 47.36% (lightgbm 5-seed mean: MASE 0.9256 ± 0.0004, fits 53) |

## Open issues / questions for the team
- Supervisor delegated the decisions to the team on 2026-11-15 (D-019); no supervisor confirmation exists.
- Holiday calendar: decided in D-028 (IN + US union, window by the 10 percent suppression budget); warehouse countries remain unverified (SPEC_ISSUES 15); M5-1 recomputes the counts on the locked holidays version (0.108).
- Return days and the value -107,497: decided in D-029 (target is max(net, 0); 13 return days in Category_028 x Whse_A, all with target 0; detectors read demand only).
- selected_model_sha256 51af18530040f6bd4d76c04473237615802d9889526c0f453bfd6e02ab8ee535 (also in docs/results/baseline_benchmark.md) is the hash of the Windows working copy (CRLF line endings). The same file as stored in git (LF) hashes to 87205b70b861fdd65b6c76ff215feb9398f06fa81ebc62b10717ff87004fcba5. No .gitattributes exists. Do not add one or renormalise line endings without a decision, because the logged evaluation hash is tied to the Windows working copy bytes.
- selected_lightgbm_sha256 db38cfd51d9467b52e2c0d31407f96ab2ba1e62da7dadd77ec0167e86a70ea0a (also in docs/results/baseline_benchmark.md) is the hash of the Windows working copy (CRLF line endings). The same file as stored in git (LF) hashes to 533d76c2668911876ef9bb4b9d86b6a1ad56b320acdb91a0f3c36e5f752a72a0. As with selected_model_sha256, no .gitattributes exists and line endings must not be renormalised.
- Fit wall time on the development laptop varies up to 4.5x (max/min) across runs doing identical work; cause not established (laptop in use, Balanced power plan). Counters are exact. Controlled timing is deferred to M10, D-025.
- docs/results/forecast_analysis.md is hash-pinned as committed (LF): SHA-256 5434EDD119087ADEC65B21E21E28F0AAE788E9D27D2953E27063856C0A9CD36C. On a CRLF Windows working copy the same file hashes to 648A28E65B2048395100005AF0E20B1379FAAE8C8EFA873A4724DE9AC06339FF. Verify the committed bytes with git show HEAD:docs/results/forecast_analysis.md redirected through cmd /c, then Get-FileHash. Do not renormalise line endings.

## Next 3 actions
1. Stage-I External Exam demo using `scripts/demo_stage1.py`, `scratch/stage1_charts/`, and MLflow UI (`mlflow.db`).
2. M5-2 reference model and ADWIN detector v1 (`src/driftcl/drift/`).
3. M6 walking skeleton (detect, naive retrain, candidate, gate, swap) including the drift-triggered segment-only naive fine-tune comparator (D-020 4).

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
