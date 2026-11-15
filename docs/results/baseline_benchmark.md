# Baseline Benchmark Results (M3)

Authoritative benchmark results for Milestone M3 baseline forecasters on the core tier (41 Product_Category x Warehouse daily series), evaluated in logical time under the standardized M3 evaluation protocol (D-016, D-017, D-018).

## Headline Results

Core tier (41 series), mean ± std across 5 evaluation seeds (42–46) for neural baselines; reference baselines evaluated on seed 42 only (deterministic). Sample standard deviation computed with `ddof=1` (matching `scripts/summarize_runs.py`).

| Model | N Runs | Seeds | Macro-MAE | Pooled RMSE | Pooled WAPE (%) | Macro-MASE | Fits |
|---|---|---|---|---|---|---|---|
| persistence | 1 | 42 | 63857.66 | 270251.60 | 66.66 | 1.3785 | N/A |
| seasonal-naive | 1 | 42 | 62553.01 | 273781.96 | 65.30 | 1.3589 | N/A |
| static | 5 | 42, 43, 44, 45, 46 | 45252.06 ± 197.97 | 203287.74 ± 771.19 | 47.24 ± 0.21 | 0.9466 ± 0.0015 | 1 |
| full-retrain | 5 | 42, 43, 44, 45, 46 | 43343.04 ± 69.91 | 197617.59 ± 165.21 | 45.24 ± 0.07 | 0.9171 ± 0.0008 | 53 |
| naive-retrain | 5 | 42, 43, 44, 45, 46 | 44310.79 ± 242.30 | 201170.50 ± 563.96 | 46.25 ± 0.25 | 0.9249 ± 0.0008 | 53 |

## Evaluation Run Details

All 17 runs logged to MLflow experiment `driftcl-evaluation` under `phase=evaluation`.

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

## Benchmark Environment & Provenance

- **Evaluation window**:
  - `eval_start_tick`: 261 (calendar date `2013-01-01`)
  - Last tick: 1304 (calendar date `2016-12-30`)
  - Total scored ticks: 1,044 business days (80.0% of the 1,305 business days along the 2012–2016 axis; warm-up = ticks 0..260, calendar year 2012)
  - Forecast horizon: `h = 1 business day` (D-015; predicts day `t + 1` at end of day `t`)
- **Code version and state**:
  - Git commit: `dad5e72ae264a8ea65e783fb2e07714a91f1952f`
  - Git tree: clean (`git_clean = true`)
- **Selected neural configuration**:
  - `selected_model_sha256`: `51af18530040f6bd4d76c04473237615802d9889526c0f453bfd6e02ab8ee535` (SHA-256 of committed `configs/selected_model.yaml`)
  - Architecture: shared MLP backbone (`hidden_dims = [32, 16]`, `dropout = 0.1`, `learning_rate = 0.003`, 4,880 parameters)
- **Data file SHA-256 (untracked in `data/processed/`, git-ignored)**:
  - `series.parquet`: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
  - `series_meta.parquet`: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
- **Evidence store**:
  - Local SQLite tracking URI `sqlite:///mlflow.db` and artifact repository `mlartifacts/` (git-ignored, backed up outside the repository on 2026-11-15).

## Timings

*(timing, not a result; wall time including process start-up, 5 seeds per command)*
- persistence: 27.3 s (1 seed)
- seasonal-naive: 11.5 s (1 seed)
- static: 38.6 s
- full-retrain: 930.2 s
- naive-retrain: 54.8 s

## Reading the Results

1. **Model ordering**: From highest to lowest error, the models rank persistence, seasonal-naive, static, naive-retrain, full-retrain on core macro-MASE (lower is better). The same order holds for macro-MAE and pooled WAPE. On pooled RMSE, persistence (270251.60) is slightly below seasonal-naive (273781.96); the other three models keep the same order.
2. **Relative differences** *(derived from logged means)*:
   - static minus full-retrain = 0.0295
   - naive-retrain minus full-retrain = 0.0078
   - naive-retrain closes about 74% of the static-to-full-retrain gap.
3. **Uncertainty scope**: The ± is the sample standard deviation (ddof=1) across the 5 seeds only. It does not cover evaluation-window uncertainty: there is a single chronological evaluation window (ticks 261..1304).
4. **Reference models**: Reference baselines (persistence, seasonal-naive) are deterministic, so exactly one run was executed.
5. **Selection validation comparison**: The validation MASE from the D-004 selection (0.6521) is computed on warm-up data (ticks 201..260) and is NOT comparable with these headline evaluation numbers.
6. **Per-seed ranges** *(from the per-run table above)*: core macro-MASE ranges do not overlap between adjacent neural models: full-retrain 0.9159 to 0.9179, naive-retrain 0.9235 to 0.9255, static 0.9447 to 0.9486.

