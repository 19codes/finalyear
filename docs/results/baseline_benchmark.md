# Baseline Benchmark Results (M3 / M8a)

Authoritative benchmark results for Milestone M3 and Milestone M8a baseline forecasters on the core tier (41 Product_Category x Warehouse daily series), evaluated in logical time under the standardized M3 evaluation protocol (D-016, D-017, D-018) and the M8a LightGBM protocol (D-021, D-024).

## Headline Results

Core tier (41 series), mean ± std across 5 evaluation seeds (42–46) for neural and LightGBM baselines; reference baselines evaluated on seed 42 only (deterministic). Sample standard deviation computed with `ddof=1` (matching `scripts/summarize_runs.py`).

| Model | N Runs | Seeds | Macro-MAE | Pooled RMSE | Pooled WAPE (%) | Macro-MASE | Fits |
|---|---|---|---|---|---|---|---|
| persistence | 1 | 42 | 63857.66 | 270251.60 | 66.66 | 1.3785 | N/A |
| seasonal-naive | 1 | 42 | 62553.01 | 273781.96 | 65.30 | 1.3589 | N/A |
| static | 5 | 42, 43, 44, 45, 46 | 45252.06 ± 197.97 | 203287.74 ± 771.19 | 47.24 ± 0.21 | 0.9466 ± 0.0015 | 1 |
| full-retrain | 5 | 42, 43, 44, 45, 46 | 43343.04 ± 69.91 | 197617.59 ± 165.21 | 45.24 ± 0.07 | 0.9171 ± 0.0008 | 53 |
| naive-retrain | 5 | 42, 43, 44, 45, 46 | 44310.79 ± 242.30 | 201170.50 ± 563.96 | 46.25 ± 0.25 | 0.9249 ± 0.0008 | 53 |
| lightgbm | 5 | 42, 43, 44, 45, 46 | 45371.60 ± 69.50 | 203877.61 ± 265.72 | 47.36 ± 0.07 | 0.9256 ± 0.0004 | 53 |

## Evaluation Run Details

All 22 runs logged to MLflow experiment `driftcl-evaluation` under `phase=evaluation`.

| Model | Seed | Run ID | Core Macro-MASE |
|---|---|---|---|
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` | 1.3785 |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | 1.3589 |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` | 0.9469 |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` | 0.9472 |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` | 0.9486 |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` | 0.9454 |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` | 0.9447 |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` | 0.9169 |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` | 0.9179 |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` | 0.9175 |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` | 0.9173 |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` | 0.9159 |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` | 0.9250 |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` | 0.9235 |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` | 0.9255 |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` | 0.9250 |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` | 0.9255 |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` | 0.9260 |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` | 0.9251 |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` | 0.9251 |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` | 0.9258 |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` | 0.9257 |

## Benchmark Environment & Provenance

- **Evaluation window**:
  - `eval_start_tick`: 261 (calendar date `2013-01-01`)
  - Last tick: 1304 (calendar date `2016-12-30`)
  - Total scored ticks: 1,044 business days (80.0% of the 1,305 business days along the 2012–2016 axis; warm-up = ticks 0..260, calendar year 2012)
  - Forecast horizon: `h = 1 business day` (D-015; predicts day `t + 1` at end of day `t`)
- **Code version and state (M3 neural runs)**:
  - Git commit: `dad5e72ae264a8ea65e783fb2e07714a91f1952f`
  - Git tree: clean (`git_clean = true`)
- **Selected neural configuration (M3)**:
  - `selected_model_sha256`: `51af18530040f6bd4d76c04473237615802d9889526c0f453bfd6e02ab8ee535` (SHA-256 of Windows working copy `configs/selected_model.yaml`, CRLF line endings)
  - Architecture: shared MLP backbone (`hidden_dims = [32, 16]`, `dropout = 0.1`, `learning_rate = 0.003`, 4,880 parameters)
- **Code version and state (M8a LightGBM runs)**:
  - Git commit: `e0edc699eff14cd424e2e9cf2b170bbc2d4dcc54`
  - Git tree: clean (`git_clean = true`)
- **Selected LightGBM configuration (M8a)**:
  - `selected_lightgbm_sha256`: `db38cfd51d9467b52e2c0d31407f96ab2ba1e62da7dadd77ec0167e86a70ea0a` (SHA-256 of Windows working copy `configs/selected_lightgbm.yaml`, CRLF line endings)
  - LightGBM version: `4.7.0`
  - Hyperparameters: `num_leaves = 15`, `learning_rate = 0.03`, `n_estimators = 200`, `min_child_samples = 20`
  - Model specification: 28 features (20 causal lags + 7 calendar features + series index categorical feature at column 27), `objective = "regression_l1"`, `n_jobs = 1`, `deterministic = True`, `force_row_wise = True`, `bagging_fraction = 0.8`, `bagging_freq = 1`, `feature_fraction = 0.8`
- **Data file SHA-256 (untracked in `data/processed/`, git-ignored)**:
  - `series.parquet`: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
  - `series_meta.parquet`: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
  - The data hashes logged in the 5 LightGBM evaluation runs (data_series_sha256, data_series_meta_sha256) equal the listed hashes (case-insensitive compare).
- **Evidence store**:
  - Local SQLite tracking URI `sqlite:///mlflow.db` and artifact repository `mlartifacts/` (git-ignored, backed up outside the repository on 2026-11-15 and again on 2026-11-28; timing store location `D:\final_year_project_v2\timing_2026-11-28`, outside the repo).
  - Paired bootstrap intervals, over-time, MASE-scale and lower-volume results: docs/results/forecast_analysis.md (reading: docs/results/forecast_analysis_reading.md).

## Per-Tier Results

Results across all three tiers defined in D-010: core = 900 or more active business days (net demand > 0), 41 series; extended = 500-899, 22 series; sparse = under 500, 31 series. All metrics are unmasked.

### Macro-MAE

| Model | Core (41 series) | Extended (22 series) | Sparse (31 series) |
|---|---|---|---|
| persistence | 63857.66 | 3877.05 | 180.56 |
| seasonal-naive | 62553.01 | 3796.54 | 177.12 |
| static | 45252.06 ± 197.97 | 2312.75 ± 6.78 | 116.00 ± 0.66 |
| full-retrain | 43343.04 ± 69.91 | 2282.20 ± 0.95 | 96.08 ± 0.04 |
| naive-retrain | 44310.79 ± 242.30 | 2295.34 ± 1.69 | 96.34 ± 0.07 |
| lightgbm | 45371.60 ± 69.50 | 2273.87 ± 0.29 | 96.06 ± 0.02 |

### Pooled RMSE

| Model | Core (41 series) | Extended (22 series) | Sparse (31 series) |
|---|---|---|---|
| persistence | 270251.60 | 24760.48 | 2102.13 |
| seasonal-naive | 273781.96 | 24904.65 | 2122.65 |
| static | 203287.74 ± 771.19 | 18312.50 ± 35.25 | 1660.43 ± 0.49 |
| full-retrain | 197617.59 ± 165.21 | 18396.22 ± 3.11 | 1533.94 ± 0.03 |
| naive-retrain | 201170.50 ± 563.96 | 18233.72 ± 17.73 | 1533.63 ± 0.20 |
| lightgbm | 203877.61 ± 265.72 | 18399.85 ± 3.93 | 1534.00 ± 0.04 |

### Pooled WAPE (%)

| Model | Core (41 series) | Extended (22 series) | Sparse (31 series) |
|---|---|---|---|
| persistence | 66.66 | 169.07 | 186.76 |
| seasonal-naive | 65.30 | 165.56 | 184.14 |
| static | 47.24 ± 0.21 | 100.86 ± 0.30 | 101.63 ± 0.87 |
| full-retrain | 45.24 ± 0.07 | 99.52 ± 0.04 | 100.36 ± 0.05 |
| naive-retrain | 46.25 ± 0.25 | 100.10 ± 0.07 | 100.65 ± 0.08 |
| lightgbm | 47.36 ± 0.07 | 99.16 ± 0.01 | 100.35 ± 0.02 |

### Macro-MASE

| Model | Core (41 series) | Extended (22 series) | Sparse (31 series) |
|---|---|---|---|
| persistence | 1.3785 | 2.0852 | 7.9326 |
| seasonal-naive | 1.3589 | 2.0426 | 7.4592 |
| static | 0.9466 ± 0.0015 | 1.2459 ± 0.0044 | 4.1764 ± 0.0039 |
| full-retrain | 0.9171 ± 0.0008 | 1.2293 ± 0.0004 | 4.1927 ± 0.0099 |
| naive-retrain | 0.9249 ± 0.0008 | 1.2338 ± 0.0009 | 4.1864 ± 0.0067 |
| lightgbm | 0.9256 ± 0.0004 | 1.2268 ± 0.0002 | 4.1621 ± 0.0001 |

Note on sparse tier MASE scale: sparse macro-MASE is 4.16 to 7.93 across models, far above core and extended. On the sparse tier static is clearly worst on macro-MAE (116.00 vs about 96.1 for full-retrain, naive-retrain, lightgbm) and on pooled RMSE (1660.43 vs about 1534), yet on sparse macro-MASE static (4.1764) is lower than full-retrain (4.1927) and naive-retrain (4.1864). The MASE-scale check (D-026 item 7) is reported in docs/results/forecast_analysis.md section 7; sparse and extended macro-MASE are concentrated in a few series, and pair orderings are interpretable only where the interpretation rule says so (section 5 of that report).

## LightGBM Selection (M8a)

The 8 pre-registered candidate configurations in D-024 evaluated on warm-up data (ticks 0..260; train 0..200, val 201..260, seed 42) logged to MLflow experiment `driftcl-selection`:

| Candidate | num_leaves | learning_rate | n_estimators | min_child_samples | Complexity Product | Val Core Macro-MASE | Eligible (<= 2% tol) | Selected | MLflow Run ID |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 15 | 0.03 | 200 | 20 | 3,000 | 0.6521 | Yes | Yes (Winner) | `2f1cb1dbf260490fbc2bfa750c2a2120` |
| 1 | 15 | 0.03 | 400 | 20 | 6,000 | 0.6529 | Yes | No | `db0d2b16d3ce4b1ea4a11da08d8cf4f9` |
| 2 | 15 | 0.10 | 200 | 20 | 3,000 | 0.6558 | Yes | No | `63854c3c543f4f3eb44fa5a15117b8f6` |
| 3 | 15 | 0.10 | 400 | 20 | 6,000 | 0.6612 | Yes | No | `b203b0d40d7f404f8b0a6c438ab3ec1b` |
| 4 | 31 | 0.03 | 200 | 20 | 6,200 | 0.6548 | Yes | No | `29412296f1514eb092be147bee417099` |
| 5 | 31 | 0.03 | 400 | 20 | 12,400 | 0.6577 | Yes | No | `2bb2320d4cd244c989c22058d54c2db9` |
| 6 | 31 | 0.10 | 200 | 20 | 6,200 | 0.6597 | Yes | No | `7db7a6faa0f74954882bcb8e39a62164` |
| 7 | 31 | 0.10 | 400 | 20 | 12,400 | 0.6662 | No (> 2% tol) | No | `cc268337e89346c6b2f427d2a2fdfdeb` |

**Selection mechanics (D-024)**:
- Best validation MASE is Candidate 0: `0.652112`.
- Eligibility threshold: `0.652112 * 1.02 = 0.665154`. Candidates 0 through 6 are eligible; candidate 7 (`0.666191`) is ineligible.
- Tie-breaking key on eligible candidates: `(num_leaves * n_estimators, num_leaves, val_mase)`.
- Candidates 0 and 2 share the lowest complexity product (`15 * 200 = 3000`) and the same `num_leaves = 15`. Candidate 0 wins on lower validation MASE (`0.652112` vs `0.655761`).
- Grid boundary note: Candidate 0 sits at the lower boundary of the grid (`num_leaves = 15`, `learning_rate = 0.03`, `n_estimators = 200`). Under the pre-registered protocol D-024, the grid is fixed in advance; Candidate 0 was committed to `configs/selected_lightgbm.yaml` in commit `d1b40f6` without reopening the grid.

## Compute and Reproducibility (Timing Session)

Compute accounting metrics logged during the timing session (20 evaluation runs on `sqlite:///D:/final_year_project_v2/timing_2026-11-28/mlflow.db`):

| Model | N | Fit Wall Time Min (s) | Fit Wall Time Median (s) | Fit Wall Time Max (s) | Spread (Max/Min) | Optimizer Steps Total | Train Samples Total |
|---|---|---|---|---|---|---|---|
| static | 5 | 2.30 | 5.03 | 9.35 | 4.07x | 285 | 283,545 |
| full-retrain | 5 | 297.61 | 520.16 | 729.77 | 2.45x | 50,670 | 51,480,540 |
| naive-retrain | 5 | 6.13 | 6.23 | 14.26 | 2.32x | 1,845 | 1,689,615 |
| lightgbm (timing) | 5 | 92.66 | 367.55 | 408.02 | 4.40x | 10,600* | 686,407,200* |
| lightgbm (main) | 5 | 92.01 | 272.91 | 413.94 | 4.50x | 10,600* | 686,407,200* |
| lightgbm (combined 10) | 10 | 92.01 | 320.23 | 413.94 | 4.50x | 10,600* | 686,407,200* |

\* Counters (optimizer steps, training samples) are comparable only within the MLP family (static, full-retrain, naive-retrain). For lightgbm a step is a boosting round and samples = rows x rounds, so its counters are NOT comparable with the MLPs (D-023, D-024); only fit wall time is comparable across families.

**Compute ratios within the MLP family (exact counts)**:
- full-retrain vs naive-retrain: `50,670 / 1,845 = 27.46x` optimizer steps; `51,480,540 / 1,689,615 = 30.47x` training samples.
- full-retrain vs static: `50,670 / 285 = 177.79x` optimizer steps; `51,480,540 / 283,545 = 181.56x` training samples.
- naive-retrain vs static: `1,845 / 285 = 6.47x` optimizer steps; `1,689,615 / 283,545 = 5.96x` training samples.

**Cross-family compute ratios (full-retrain vs lightgbm)**:
- PRIMARY (same session, timing store): minima `297.61 / 92.66 = 3.21x`; medians `520.16 / 367.55 = 1.42x`.
- SECONDARY (lightgbm combined 10 runs from two sessions): minima `297.61 / 92.01 = 3.23x`; medians `520.16 / 320.23 = 1.62x`. The secondary mixes sessions.
- All cross-family ratios are indicative, not a precise measurement. The minimum is named the best-case figure.

**Timing noise and environment analysis**:
The benchmark was run on a developer laptop plugged in and in active use; Windows power plan Balanced (`powercfg /getactivescheme`); hardware model and thread settings not recorded (grep for `set_num_threads`, `num_threads` and `OMP_NUM_THREADS` in `src/` and `scripts/` is empty, so library defaults apply; LightGBM `n_jobs = 1` is fixed by D-024); static, full-retrain and lightgbm ran interleaved per seed; naive-retrain ran afterwards on its own (a mistyped model name in the first loop meant its runs were not logged then), so its timing was not under the same conditions; identical work took very different times, e.g. lightgbm seed 44: 272.91 s (original sweep) vs 92.66 s (timing session), seed 42: 95.58 s vs 188.89 s. Cause not established. Wall times are indicative of magnitude only (D-025).

**Reproducibility verification**:
Despite the wall-clock variability, algorithmic determinism was verified: exactly 20 of 20 runs across `static`, `full-retrain`, `naive-retrain`, and `lightgbm` matched their corresponding main-store runs bit-identically on both `canonical_hash` and `unmasked_core_macro_mase` (`MATCH: hash=True, mase=True` for all 20 runs). Commits compared: timing runs at `e3c746e`; MLP originals at `dad5e72ae264a8ea65e783fb2e07714a91f1952f`; lightgbm originals at `e0edc699eff14cd424e2e9cf2b170bbc2d4dcc54`. This timing session is evidence for compute and reproducibility only; headline accuracy rows remain the 22 runs in the main store.

## Timings (M3 sweep, whole-process time)

*(whole-process time including process start-up; NOT comparable with fit wall time (D-023); the 17 M3 runs predate H2 (commit 2b27abd) and have no compute metrics or data-hash params; timing, not a result; 5 seeds per command)*
- persistence: 27.3 s (1 seed)
- seasonal-naive: 11.5 s (1 seed)
- static: 38.6 s
- full-retrain: 930.2 s
- naive-retrain: 54.8 s

## Reading the Results

1. **Model ordering**: Model rankings vary by metric and tier:
   - **Core Macro-MASE**: full-retrain (0.9171) < naive-retrain (0.9249) < lightgbm (0.9256) < static (0.9466) < seasonal-naive (1.3589) < persistence (1.3785). The ranges overlap: naive-retrain 0.9235 to 0.9255, lightgbm 0.9251 to 0.9260 (overlap 0.9251 to 0.9255).
   - **Core Macro-MAE / Pooled RMSE / Pooled WAPE**: lightgbm is not better than static on these three metrics; the seed ranges overlap (e.g. core MAE static 44943 to 45435, lightgbm 45280 to 45470), so they are indistinguishable at seed level (core RMSE static 202456 to 204201, lightgbm 203534 to 204254; core WAPE static 46.91% to 47.43%, lightgbm 47.27% to 47.46%).
   - **Extended Tier**: lightgbm achieves the lowest error across Macro-MAE (2273.87), Pooled WAPE (99.16%), and Macro-MASE (1.2268) with non-overlapping ranges. On pooled RMSE, naive-retrain is lowest (18233.72) and lightgbm (18399.85) is not.
   - **Sparse Tier**: lightgbm has the lowest mean macro-MASE (4.1621; range 4.1620 to 4.1622 vs full-retrain 4.1845 to 4.2095, no overlap); the MASE-scale check (D-026 item 7) is reported in docs/results/forecast_analysis.md section 7; sparse and extended macro-MASE are concentrated in a few series, and pair orderings are interpretable only where the interpretation rule says so (section 5 of that report). On sparse macro-MAE lightgbm (96.06) and full-retrain (96.08) have overlapping ranges; on sparse pooled RMSE naive-retrain is lowest (1533.63); on pooled WAPE lightgbm 100.35 and full-retrain 100.36 are a tie.
2. **Relative differences** *(derived from logged means on core Macro-MASE)*:
   - static minus full-retrain = 0.0294 (from unrounded means 0.946551 and 0.917121; earlier 0.0295 subtracted rounded means)
   - naive-retrain minus full-retrain = 0.0078
   - lightgbm minus full-retrain = 0.0084 (from unrounded means 0.925556 and 0.917121)
   - naive-retrain closes about 74% of the static-to-full-retrain gap; lightgbm closes about 71%.
3. **Uncertainty scope**: The ± is the sample standard deviation (ddof=1) across the 5 seeds only. It does not cover evaluation-window uncertainty: there is a single chronological evaluation window (ticks 261..1304).
4. **Reference and baseline stochasticity**: Reference baselines (persistence, seasonal-naive) are deterministic, so exactly one run was executed. Neural models vary across seeds due to per-fit generators seeded from the evaluation seed (D-022). LightGBM varies across seeds solely due to bagging subsampling (`bagging_fraction = 0.8`, `bagging_freq = 1`) with `random_state = seed (D-024)`.
5. **Selection validation comparison**: The validation MASE from the D-004 neural selection (0.652135, run ID `d015bb02e69f4b4f8a364e780fdff601`) and D-024 LightGBM selection (0.652112, run ID `2f1cb1dbf260490fbc2bfa750c2a2120`) are computed on warm-up data (ticks 201..260) and are NOT comparable with these headline evaluation numbers.
6. **Per-seed ranges** *(from the per-run table above)*:
   - Core macro-MASE ranges: full-retrain 0.9159 to 0.9179, naive-retrain 0.9235 to 0.9255, lightgbm 0.9251 to 0.9260, static 0.9447 to 0.9486.
   - Naive-retrain 0.9235 to 0.9255 and lightgbm 0.9251 to 0.9260 overlap. Full-retrain and static ranges overlap with no other model.
7. **Lower-volume comparison**: Tested under the pre-registered rule (D-026 item 8): supported for lightgbm vs full-retrain (Spearman rho 0.205 over 82 series, interval excludes 0 on the positive side at block lengths 5, 20 and 60). Small effect, one comparison, secondary comparisons not established. See docs/results/forecast_analysis_reading.md section 7. Seed ranges cover seed noise only; the paired block-bootstrap intervals (D-019) are in docs/results/forecast_analysis.md. Nothing was tuned after seeing these results.
