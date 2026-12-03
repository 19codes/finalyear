# Forecast Analysis Report (D-026 / D-027)

Configuration: n_resamples = 10000, seed = 20261128, block_lengths = [20, 5, 60]

## 1. Provenance

- Protocol references: D-026, D-027
- Command: `scripts/analyze_forecasts.py`
- Git commit SHA: `73539e445c4ef9e891c51da50ef0450eb2510426` (clean: `True`)
- Data `series.parquet` SHA-256: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
- Data `series_meta.parquet` SHA-256: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
- Evaluation config: eval_start_tick=261, min_history_days=60, min_eval_days=1, mase_seasonal_period=5, mase_warmup_days=60, d013_trailing_zero_days=30
- Bootstrap settings: B=10000, seed=20261128, block_lengths=[20, 5, 60]
- Runtime versions: python=3.11.18, numpy=2.4.6, pandas=3.1.1

### Run IDs

| Model | Seed | Run ID |
|---|---|---|
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` |

## 2. Gate

### Per-Run Verification (Recomputed vs Logged, rtol=1e-9)

| Model | Seed | Run ID | Tier | Status | Recomputed MAE | Logged MAE | Recomputed MASE | Logged MASE | Series Count |
|---|---|---|---|---|---|---|---|---|---|
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` | core | PASS | 63857.6589 | 63857.6589 | 1.3785 | 1.3785 | 41 |
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` | extended | PASS | 3877.0514 | 3877.0514 | 2.0852 | 2.0852 | 22 |
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` | sparse | PASS | 180.5570 | 180.5570 | 7.9326 | 7.9326 | 31 |
| persistence | 42 | `b08993c1c8ef4c649fe173556a692842` | all | PASS | 28819.7491 | 28819.7491 | 2.9027 | 2.9027 | 94 |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | core | PASS | 62553.0106 | 62553.0106 | 1.3589 | 1.3589 | 41 |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | extended | PASS | 3796.5418 | 3796.5418 | 2.0426 | 2.0426 | 22 |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | sparse | PASS | 177.1216 | 177.1216 | 7.4592 | 7.4592 | 31 |
| seasonal-naive | 42 | `0e0dcd2011584c20b08d8d1fe3b2be1c` | all | PASS | 28230.7247 | 28230.7247 | 2.7848 | 2.7848 | 94 |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` | core | PASS | 45349.7892 | 45349.7892 | 0.9469 | 0.9469 | 41 |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` | extended | PASS | 2316.0118 | 2316.0118 | 1.2448 | 1.2448 | 22 |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` | sparse | PASS | 115.4671 | 115.4671 | 4.1710 | 4.1710 | 31 |
| static | 42 | `e4df0a1df82f4a0fb595567ba7354650` | all | PASS | 20360.3521 | 20360.3521 | 1.6828 | 1.6828 | 94 |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` | core | PASS | 45171.0457 | 45171.0457 | 0.9472 | 0.9472 | 41 |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` | extended | PASS | 2321.5755 | 2321.5755 | 1.2526 | 1.2526 | 22 |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` | sparse | PASS | 117.1079 | 117.1079 | 4.1811 | 4.1811 | 31 |
| static | 43 | `582b43169fcc42c99ae01d452c16ce9e` | all | PASS | 20284.2328 | 20284.2328 | 1.6872 | 1.6872 | 94 |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` | core | PASS | 45435.4999 | 45435.4999 | 0.9486 | 0.9486 | 41 |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` | extended | PASS | 2313.8518 | 2313.8518 | 1.2429 | 1.2429 | 22 |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` | sparse | PASS | 115.6727 | 115.6727 | 4.1753 | 4.1753 | 31 |
| static | 44 | `3a2a435681b4477894274eb6a95a9a59` | all | PASS | 20397.2988 | 20397.2988 | 1.6841 | 1.6841 | 94 |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` | core | PASS | 45360.5207 | 45360.5207 | 0.9454 | 0.9454 | 41 |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` | extended | PASS | 2308.0986 | 2308.0986 | 1.2479 | 1.2479 | 22 |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` | sparse | PASS | 116.0978 | 116.0978 | 4.1752 | 4.1752 | 31 |
| static | 45 | `077c45cd1ee2488d9dae02fc088681a5` | all | PASS | 20363.3888 | 20363.3888 | 1.6837 | 1.6837 | 94 |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` | core | PASS | 44943.4570 | 44943.4570 | 0.9447 | 0.9447 | 41 |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` | extended | PASS | 2304.2256 | 2304.2256 | 1.2415 | 1.2415 | 22 |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` | sparse | PASS | 115.6736 | 115.6736 | 4.1794 | 4.1794 | 31 |
| static | 46 | `a2b46f6b8b03410ab83c564deccc6c17` | all | PASS | 20180.4317 | 20180.4317 | 1.6825 | 1.6825 | 94 |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` | core | PASS | 43276.8293 | 43276.8293 | 0.9169 | 0.9169 | 41 |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` | extended | PASS | 2282.1244 | 2282.1244 | 1.2296 | 1.2296 | 22 |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` | sparse | PASS | 96.0761 | 96.0761 | 4.1845 | 4.1845 | 31 |
| full-retrain | 42 | `e395181a9ac74602b731776502d9a691` | all | PASS | 19441.8627 | 19441.8627 | 1.6658 | 1.6658 | 94 |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` | core | PASS | 43434.8149 | 43434.8149 | 0.9179 | 0.9179 | 41 |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` | extended | PASS | 2282.4112 | 2282.4112 | 1.2291 | 1.2291 | 22 |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` | sparse | PASS | 96.1109 | 96.1109 | 4.1905 | 4.1905 | 31 |
| full-retrain | 43 | `67d023e4b141411baa4342c120443133` | all | PASS | 19510.8499 | 19510.8499 | 1.6674 | 1.6674 | 94 |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` | core | PASS | 43399.6708 | 43399.6708 | 0.9175 | 0.9175 | 41 |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` | extended | PASS | 2282.7552 | 2282.7552 | 1.2297 | 1.2297 | 22 |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` | sparse | PASS | 96.0568 | 96.0568 | 4.1865 | 4.1865 | 31 |
| full-retrain | 44 | `8a8a10125d7a4f22941f521043b6d064` | all | PASS | 19495.5838 | 19495.5838 | 1.6665 | 1.6665 | 94 |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` | core | PASS | 43293.1140 | 43293.1140 | 0.9173 | 0.9173 | 41 |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` | extended | PASS | 2283.0747 | 2283.0747 | 1.2294 | 1.2294 | 22 |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` | sparse | PASS | 96.1116 | 96.1116 | 4.2095 | 4.2095 | 31 |
| full-retrain | 45 | `da2395e0b601487e8152286e8a480757` | all | PASS | 19449.1998 | 19449.1998 | 1.6710 | 1.6710 | 94 |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` | core | PASS | 43310.7550 | 43310.7550 | 0.9159 | 0.9159 | 41 |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` | extended | PASS | 2280.6131 | 2280.6131 | 1.2288 | 1.2288 | 22 |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` | sparse | PASS | 96.0267 | 96.0267 | 4.1926 | 4.1926 | 31 |
| full-retrain | 46 | `fe67f952c2fb4721995db3c9058e3ab9` | all | PASS | 19456.2901 | 19456.2901 | 1.6667 | 1.6667 | 94 |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` | core | PASS | 44217.3215 | 44217.3215 | 0.9250 | 0.9250 | 41 |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` | extended | PASS | 2293.6033 | 2293.6033 | 1.2337 | 1.2337 | 22 |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` | sparse | PASS | 96.2600 | 96.2600 | 4.1810 | 4.1810 | 31 |
| naive-retrain | 42 | `b4b5f013fd4849138b6efd58695c5d5a` | all | PASS | 19854.8246 | 19854.8246 | 1.6704 | 1.6704 | 94 |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` | core | PASS | 43955.1567 | 43955.1567 | 0.9235 | 0.9235 | 41 |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` | extended | PASS | 2294.4259 | 2294.4259 | 1.2338 | 1.2338 | 22 |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` | sparse | PASS | 96.4433 | 96.4433 | 4.1870 | 4.1870 | 31 |
| naive-retrain | 43 | `3ad3b1c98a8d4567b3a2731602f9fff2` | all | PASS | 19740.7291 | 19740.7291 | 1.6709 | 1.6709 | 94 |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` | core | PASS | 44531.9144 | 44531.9144 | 0.9255 | 0.9255 | 41 |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` | extended | PASS | 2298.0202 | 2298.0202 | 1.2333 | 1.2333 | 22 |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` | sparse | PASS | 96.3515 | 96.3515 | 4.1842 | 4.1842 | 31 |
| naive-retrain | 44 | `b9b7cd93a17f4b5793ac87950cd963db` | all | PASS | 19993.1046 | 19993.1046 | 1.6712 | 1.6712 | 94 |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` | core | PASS | 44536.0206 | 44536.0206 | 0.9250 | 0.9250 | 41 |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` | extended | PASS | 2295.7340 | 2295.7340 | 1.2329 | 1.2329 | 22 |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` | sparse | PASS | 96.3162 | 96.3162 | 4.1977 | 4.1977 | 31 |
| naive-retrain | 45 | `7db0a91dd949464dae886a9efcb38a6d` | all | PASS | 19994.3489 | 19994.3489 | 1.6735 | 1.6735 | 94 |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` | core | PASS | 44313.5563 | 44313.5563 | 0.9255 | 0.9255 | 41 |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` | extended | PASS | 2294.9054 | 2294.9054 | 1.2351 | 1.2351 | 22 |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` | sparse | PASS | 96.3068 | 96.3068 | 4.1819 | 4.1819 | 31 |
| naive-retrain | 46 | `f7ec042030a740dab2e0ffff198bb0f3` | all | PASS | 19897.1196 | 19897.1196 | 1.6713 | 1.6713 | 94 |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` | core | PASS | 45470.2248 | 45470.2248 | 0.9260 | 0.9260 | 41 |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` | extended | PASS | 2274.1353 | 2274.1353 | 1.2269 | 1.2269 | 22 |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` | sparse | PASS | 96.0536 | 96.0536 | 4.1620 | 4.1620 | 31 |
| lightgbm | 42 | `908f3275fb514a37a678c68b30213ff3` | all | PASS | 20396.6793 | 20396.6793 | 1.6652 | 1.6652 | 94 |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` | core | PASS | 45280.1891 | 45280.1891 | 0.9251 | 0.9251 | 41 |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` | extended | PASS | 2273.5643 | 2273.5643 | 1.2267 | 1.2267 | 22 |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` | sparse | PASS | 96.0523 | 96.0523 | 4.1620 | 4.1620 | 31 |
| lightgbm | 43 | `7a77befe00084c32a05de2b2f75749a5` | all | PASS | 20313.6573 | 20313.6573 | 1.6647 | 1.6647 | 94 |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` | core | PASS | 45343.0463 | 45343.0463 | 0.9251 | 0.9251 | 41 |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` | extended | PASS | 2273.6023 | 2273.6023 | 1.2265 | 1.2265 | 22 |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` | sparse | PASS | 96.0829 | 96.0829 | 4.1622 | 4.1622 | 31 |
| lightgbm | 44 | `8ec35bfda9284dc190543cf3670204d8` | all | PASS | 20341.0928 | 20341.0928 | 1.6646 | 1.6646 | 94 |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` | core | PASS | 45392.1176 | 45392.1176 | 0.9258 | 0.9258 | 41 |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` | extended | PASS | 2273.8717 | 2273.8717 | 1.2270 | 1.2270 | 22 |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` | sparse | PASS | 96.0502 | 96.0502 | 4.1620 | 4.1620 | 31 |
| lightgbm | 45 | `95e0d54e247b40b3a99e48951c714268` | all | PASS | 20362.5485 | 20362.5485 | 1.6651 | 1.6651 | 94 |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` | core | PASS | 45372.4303 | 45372.4303 | 0.9257 | 0.9257 | 41 |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` | extended | PASS | 2274.1914 | 2274.1914 | 1.2270 | 1.2270 | 22 |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` | sparse | PASS | 96.0434 | 96.0434 | 4.1621 | 4.1621 | 31 |
| lightgbm | 46 | `2e90ab2b0fc047e38392b3115d93954d` | all | PASS | 20354.0340 | 20354.0340 | 1.6651 | 1.6651 | 94 |

### Seed-Average Identity Verification (rtol=1e-9)

| Model | Tier | Metric | Recomputed | Logged Mean | Relative Diff | Status |
|---|---|---|---|---|---|---|
| static | core | macro_mae | 45252.0625 | 45252.0625 | 1.61e-16 | PASS |
| static | core | macro_mase | 0.9466 | 0.9466 | 0.00e+00 | PASS |
| static | extended | macro_mae | 2312.7527 | 2312.7527 | 1.97e-16 | PASS |
| static | extended | macro_mase | 1.2459 | 1.2459 | 0.00e+00 | PASS |
| static | sparse | macro_mae | 116.0038 | 116.0038 | 0.00e+00 | PASS |
| static | sparse | macro_mase | 4.1764 | 4.1764 | 2.13e-16 | PASS |
| static | all | macro_mae | 20317.1408 | 20317.1408 | 3.58e-16 | PASS |
| static | all | macro_mase | 1.6841 | 1.6841 | 0.00e+00 | PASS |
| full-retrain | core | macro_mae | 43343.0368 | 43343.0368 | 1.68e-16 | PASS |
| full-retrain | core | macro_mase | 0.9171 | 0.9171 | 0.00e+00 | PASS |
| full-retrain | extended | macro_mae | 2282.1957 | 2282.1957 | 3.99e-16 | PASS |
| full-retrain | extended | macro_mase | 1.2293 | 1.2293 | 1.81e-16 | PASS |
| full-retrain | sparse | macro_mae | 96.0764 | 96.0764 | 0.00e+00 | PASS |
| full-retrain | sparse | macro_mase | 4.1927 | 4.1927 | 0.00e+00 | PASS |
| full-retrain | all | macro_mae | 19470.7573 | 19470.7573 | 0.00e+00 | PASS |
| full-retrain | all | macro_mase | 1.6675 | 1.6675 | 0.00e+00 | PASS |
| naive-retrain | core | macro_mae | 44310.7939 | 44310.7939 | 1.64e-16 | PASS |
| naive-retrain | core | macro_mase | 0.9249 | 0.9249 | 0.00e+00 | PASS |
| naive-retrain | extended | macro_mae | 2295.3378 | 2295.3378 | 0.00e+00 | PASS |
| naive-retrain | extended | macro_mase | 1.2338 | 1.2338 | 1.80e-16 | PASS |
| naive-retrain | sparse | macro_mae | 96.3356 | 96.3356 | 2.95e-16 | PASS |
| naive-retrain | sparse | macro_mase | 4.1864 | 4.1864 | 2.12e-16 | PASS |
| naive-retrain | all | macro_mae | 19896.0254 | 19896.0254 | 3.66e-16 | PASS |
| naive-retrain | all | macro_mase | 1.6715 | 1.6715 | 1.33e-16 | PASS |
| lightgbm | core | macro_mae | 45371.6016 | 45371.6016 | 1.60e-16 | PASS |
| lightgbm | core | macro_mase | 0.9256 | 0.9256 | 1.20e-16 | PASS |
| lightgbm | extended | macro_mae | 2273.8730 | 2273.8730 | 0.00e+00 | PASS |
| lightgbm | extended | macro_mase | 1.2268 | 1.2268 | 0.00e+00 | PASS |
| lightgbm | sparse | macro_mae | 96.0565 | 96.0565 | 0.00e+00 | PASS |
| lightgbm | sparse | macro_mase | 4.1621 | 4.1621 | 0.00e+00 | PASS |
| lightgbm | all | macro_mae | 20353.6024 | 20353.6024 | 1.79e-16 | PASS |
| lightgbm | all | macro_mase | 1.6649 | 1.6649 | 1.33e-16 | PASS |

## 3. Headline (Seed-Averaged)

| Tier | Model | Macro-MASE | Macro-MAE | N Valid MASE | N Valid MAE |
|---|---|---|---|---|---|
| core | persistence | 1.3785 | 63857.6589 | 41 | 41 |
| core | seasonal-naive | 1.3589 | 62553.0106 | 41 | 41 |
| core | static | 0.9466 | 45252.0625 | 41 | 41 |
| core | full-retrain | 0.9171 | 43343.0368 | 41 | 41 |
| core | naive-retrain | 0.9249 | 44310.7939 | 41 | 41 |
| core | lightgbm | 0.9256 | 45371.6016 | 41 | 41 |
| extended | persistence | 2.0852 | 3877.0514 | 22 | 22 |
| extended | seasonal-naive | 2.0426 | 3796.5418 | 22 | 22 |
| extended | static | 1.2459 | 2312.7527 | 22 | 22 |
| extended | full-retrain | 1.2293 | 2282.1957 | 22 | 22 |
| extended | naive-retrain | 1.2338 | 2295.3378 | 22 | 22 |
| extended | lightgbm | 1.2268 | 2273.8730 | 22 | 22 |
| sparse | persistence | 7.9326 | 180.5570 | 16 | 31 |
| sparse | seasonal-naive | 7.4592 | 177.1216 | 16 | 31 |
| sparse | static | 4.1764 | 116.0038 | 16 | 31 |
| sparse | full-retrain | 4.1927 | 96.0764 | 16 | 31 |
| sparse | naive-retrain | 4.1864 | 96.3356 | 16 | 31 |
| sparse | lightgbm | 4.1621 | 96.0565 | 16 | 31 |
| all | persistence | 2.9027 | 28819.7491 | 79 | 94 |
| all | seasonal-naive | 2.7848 | 28230.7247 | 79 | 94 |
| all | static | 1.6841 | 20317.1408 | 79 | 94 |
| all | full-retrain | 1.6675 | 19470.7573 | 79 | 94 |
| all | naive-retrain | 1.6715 | 19896.0254 | 79 | 94 |
| all | lightgbm | 1.6649 | 20353.6024 | 79 | 94 |

## 4. Paired Block Bootstrap

Intervals are descriptive and uncorrected for multiplicity (6 pairs x 3 tiers x 2 metrics).

### Macro-MASE Differences (A minus B)

#### Tier: core

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | -0.0294 | [-0.0351, -0.0239] | [-0.0328, -0.0262] | [-0.0383, -0.0206] | distinguishable |
| naive-retrain vs static | -0.0216 | [-0.0302, -0.0140] | [-0.0271, -0.0168] | [-0.0327, -0.0106] | distinguishable |
| lightgbm vs static | -0.0210 | [-0.0252, -0.0156] | [-0.0237, -0.0178] | [-0.0278, -0.0127] | distinguishable |
| naive-retrain vs full-retrain | 0.0078 | [0.0035, 0.0118] | [0.0045, 0.0110] | [0.0041, 0.0125] | distinguishable |
| lightgbm vs full-retrain | 0.0084 | [0.0066, 0.0113] | [0.0065, 0.0109] | [0.0067, 0.0114] | distinguishable |
| lightgbm vs naive-retrain | 0.0006 | [-0.0042, 0.0070] | [-0.0038, 0.0057] | [-0.0039, 0.0063] | not distinguishable |

#### Tier: extended

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | -0.0166 | [-0.0201, -0.0130] | [-0.0188, -0.0145] | [-0.0214, -0.0111] | distinguishable |
| naive-retrain vs static | -0.0122 | [-0.0188, -0.0064] | [-0.0162, -0.0085] | [-0.0210, -0.0033] | distinguishable |
| lightgbm vs static | -0.0191 | [-0.0226, -0.0152] | [-0.0212, -0.0166] | [-0.0236, -0.0131] | distinguishable |
| naive-retrain vs full-retrain | 0.0044 | [0.0004, 0.0077] | [0.0015, 0.0070] | [-0.0003, 0.0088] | not distinguishable |
| lightgbm vs full-retrain | -0.0025 | [-0.0035, -0.0011] | [-0.0034, -0.0013] | [-0.0036, -0.0007] | distinguishable |
| lightgbm vs naive-retrain | -0.0069 | [-0.0104, -0.0024] | [-0.0097, -0.0035] | [-0.0113, -0.0018] | distinguishable |

#### Tier: sparse

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | 0.0163 | [-0.0070, 0.0477] | [-0.0051, 0.0408] | [-0.0093, 0.0530] | not distinguishable |
| naive-retrain vs static | 0.0100 | [0.0016, 0.0200] | [0.0023, 0.0183] | [-0.0003, 0.0238] | not distinguishable |
| lightgbm vs static | -0.0143 | [-0.0155, -0.0130] | [-0.0152, -0.0134] | [-0.0159, -0.0127] | distinguishable |
| naive-retrain vs full-retrain | -0.0063 | [-0.0368, 0.0174] | [-0.0299, 0.0144] | [-0.0410, 0.0196] | not distinguishable |
| lightgbm vs full-retrain | -0.0307 | [-0.0622, -0.0072] | [-0.0550, -0.0093] | [-0.0676, -0.0048] | distinguishable |
| lightgbm vs naive-retrain | -0.0243 | [-0.0344, -0.0156] | [-0.0326, -0.0166] | [-0.0385, -0.0135] | distinguishable |

### Macro-MAE Differences (A minus B)

#### Tier: core

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | -1909.0257 | [-2374.2802, -1456.1116] | [-2251.7780, -1595.1462] | [-2596.4396, -1251.4960] | distinguishable |
| naive-retrain vs static | -941.2686 | [-1597.9838, -311.7385] | [-1477.6969, -435.2966] | [-1723.4607, -119.2648] | distinguishable |
| lightgbm vs static | 119.5391 | [-273.7582, 630.6577] | [-197.2022, 471.9701] | [-434.5777, 851.5356] | not distinguishable |
| naive-retrain vs full-retrain | 967.7571 | [572.5715, 1360.5323] | [576.0349, 1364.1776] | [644.7660, 1342.2715] | distinguishable |
| lightgbm vs full-retrain | 2028.5649 | [1729.6849, 2431.7006] | [1731.6929, 2367.3069] | [1713.4310, 2487.1922] | distinguishable |
| lightgbm vs naive-retrain | 1060.8077 | [591.7709, 1640.6081] | [568.3418, 1616.4621] | [628.7784, 1608.9959] | distinguishable |

#### Tier: extended

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | -30.5569 | [-38.3915, -22.5149] | [-35.9327, -25.0881] | [-41.8380, -19.3349] | distinguishable |
| naive-retrain vs static | -17.4149 | [-33.6200, -4.4698] | [-29.5356, -7.2011] | [-36.5045, 1.4104] | not distinguishable |
| lightgbm vs static | -38.8797 | [-47.4212, -28.6977] | [-44.7369, -31.9648] | [-50.6728, -24.6282] | distinguishable |
| naive-retrain vs full-retrain | 13.1420 | [0.7053, 22.3503] | [1.7312, 22.6137] | [1.1358, 24.3750] | distinguishable |
| lightgbm vs full-retrain | -8.3227 | [-11.1615, -4.2226] | [-10.9604, -5.0346] | [-11.4441, -3.0313] | distinguishable |
| lightgbm vs naive-retrain | -21.4648 | [-29.4345, -9.3517] | [-30.5132, -9.9563] | [-30.0411, -10.4148] | distinguishable |

#### Tier: sparse

| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | Label |
|---|---|---|---|---|---|
| full-retrain vs static | -19.9274 | [-28.5966, -12.7712] | [-27.7255, -13.1434] | [-27.9869, -11.0513] | distinguishable |
| naive-retrain vs static | -19.6682 | [-28.3517, -12.5222] | [-27.4798, -12.8751] | [-27.7693, -10.7423] | distinguishable |
| lightgbm vs static | -19.9473 | [-28.5760, -12.8289] | [-27.7561, -13.1636] | [-27.9568, -11.1157] | distinguishable |
| naive-retrain vs full-retrain | 0.2592 | [0.2011, 0.3247] | [0.2160, 0.3042] | [0.1886, 0.3487] | distinguishable |
| lightgbm vs full-retrain | -0.0199 | [-0.1056, 0.0682] | [-0.0686, 0.0340] | [-0.1391, 0.1156] | not distinguishable |
| lightgbm vs naive-retrain | -0.2791 | [-0.3802, -0.1715] | [-0.3393, -0.2156] | [-0.4181, -0.1218] | distinguishable |

## 5. Interpretation Rule (L = 20)

| Tier | Pair (A vs B) | MAE Class | MASE Class | Label |
|---|---|---|---|---|
| core | full-retrain vs static | negative | negative | interpretable |
| core | naive-retrain vs static | negative | negative | interpretable |
| core | lightgbm vs static | includes_zero | negative | metric-dependent |
| core | naive-retrain vs full-retrain | positive | positive | interpretable |
| core | lightgbm vs full-retrain | positive | positive | interpretable |
| core | lightgbm vs naive-retrain | positive | includes_zero | metric-dependent |
| extended | full-retrain vs static | negative | negative | interpretable |
| extended | naive-retrain vs static | negative | negative | interpretable |
| extended | lightgbm vs static | negative | negative | interpretable |
| extended | naive-retrain vs full-retrain | positive | positive | interpretable |
| extended | lightgbm vs full-retrain | negative | negative | interpretable |
| extended | lightgbm vs naive-retrain | negative | negative | interpretable |
| sparse | full-retrain vs static | negative | includes_zero | metric-dependent |
| sparse | naive-retrain vs static | negative | positive | metric-dependent |
| sparse | lightgbm vs static | negative | negative | interpretable |
| sparse | naive-retrain vs full-retrain | positive | includes_zero | metric-dependent |
| sparse | lightgbm vs full-retrain | includes_zero | negative | metric-dependent |
| sparse | lightgbm vs naive-retrain | negative | negative | interpretable |

## 6. Over Time (Calendar-Year Macro-MASE)

### Tier: core

| Year | Model | Macro-MASE | N Included | Diff to Static |
|---|---|---|---|---|
| 2013 | persistence | 1.2947 | 41 | 0.4153 |
| 2013 | seasonal-naive | 1.2946 | 41 | 0.4151 |
| 2013 | static | 0.8795 | 41 | 0.0000 |
| 2013 | full-retrain | 0.8722 | 41 | -0.0073 |
| 2013 | naive-retrain | 0.8788 | 41 | -0.0007 |
| 2013 | lightgbm | 0.8735 | 41 | -0.0060 |
| 2014 | persistence | 1.3787 | 41 | 0.4315 |
| 2014 | seasonal-naive | 1.3464 | 41 | 0.3992 |
| 2014 | static | 0.9471 | 41 | 0.0000 |
| 2014 | full-retrain | 0.9207 | 41 | -0.0265 |
| 2014 | naive-retrain | 0.9309 | 41 | -0.0163 |
| 2014 | lightgbm | 0.9292 | 41 | -0.0179 |
| 2015 | persistence | 1.5330 | 41 | 0.4962 |
| 2015 | seasonal-naive | 1.5140 | 41 | 0.4772 |
| 2015 | static | 1.0368 | 41 | 0.0000 |
| 2015 | full-retrain | 1.0121 | 41 | -0.0247 |
| 2015 | naive-retrain | 1.0238 | 41 | -0.0130 |
| 2015 | lightgbm | 1.0238 | 41 | -0.0130 |
| 2016 | persistence | 1.3076 | 41 | 0.3848 |
| 2016 | seasonal-naive | 1.2808 | 41 | 0.3580 |
| 2016 | static | 0.9228 | 41 | 0.0000 |
| 2016 | full-retrain | 0.8635 | 41 | -0.0593 |
| 2016 | naive-retrain | 0.8662 | 41 | -0.0566 |
| 2016 | lightgbm | 0.8757 | 41 | -0.0471 |

### Tier: extended

| Year | Model | Macro-MASE | N Included | Diff to Static |
|---|---|---|---|---|
| 2013 | persistence | 1.9134 | 22 | 0.7529 |
| 2013 | seasonal-naive | 1.8566 | 22 | 0.6961 |
| 2013 | static | 1.1606 | 22 | 0.0000 |
| 2013 | full-retrain | 1.1558 | 22 | -0.0048 |
| 2013 | naive-retrain | 1.1634 | 22 | 0.0029 |
| 2013 | lightgbm | 1.1489 | 22 | -0.0116 |
| 2014 | persistence | 2.0656 | 22 | 0.8443 |
| 2014 | seasonal-naive | 2.0234 | 22 | 0.8021 |
| 2014 | static | 1.2213 | 22 | 0.0000 |
| 2014 | full-retrain | 1.2108 | 22 | -0.0105 |
| 2014 | naive-retrain | 1.2213 | 22 | -0.0000 |
| 2014 | lightgbm | 1.2104 | 22 | -0.0109 |
| 2015 | persistence | 2.5309 | 22 | 1.0546 |
| 2015 | seasonal-naive | 2.4849 | 22 | 1.0086 |
| 2015 | static | 1.4763 | 22 | 0.0000 |
| 2015 | full-retrain | 1.4617 | 22 | -0.0146 |
| 2015 | naive-retrain | 1.4664 | 22 | -0.0099 |
| 2015 | lightgbm | 1.4623 | 22 | -0.0140 |
| 2016 | persistence | 1.8310 | 22 | 0.7054 |
| 2016 | seasonal-naive | 1.8054 | 22 | 0.6799 |
| 2016 | static | 1.1256 | 22 | 0.0000 |
| 2016 | full-retrain | 1.0889 | 22 | -0.0366 |
| 2016 | naive-retrain | 1.0839 | 22 | -0.0417 |
| 2016 | lightgbm | 1.0856 | 22 | -0.0400 |

### Tier: sparse

| Year | Model | Macro-MASE | N Included | Diff to Static |
|---|---|---|---|---|
| 2013 | persistence | 8.7915 | 16 | 4.2461 |
| 2013 | seasonal-naive | 8.2531 | 16 | 3.7077 |
| 2013 | static | 4.5455 | 16 | 0.0000 |
| 2013 | full-retrain | 4.6495 | 16 | 0.1040 |
| 2013 | naive-retrain | 4.5649 | 16 | 0.0194 |
| 2013 | lightgbm | 4.5293 | 16 | -0.0162 |
| 2014 | persistence | 11.1859 | 16 | 5.3561 |
| 2014 | seasonal-naive | 9.7947 | 16 | 3.9649 |
| 2014 | static | 5.8298 | 16 | 0.0000 |
| 2014 | full-retrain | 5.8234 | 16 | -0.0064 |
| 2014 | naive-retrain | 5.8646 | 16 | 0.0348 |
| 2014 | lightgbm | 5.8151 | 16 | -0.0147 |
| 2015 | persistence | 7.4778 | 16 | 3.4537 |
| 2015 | seasonal-naive | 7.5408 | 16 | 3.5166 |
| 2015 | static | 4.0241 | 16 | 0.0000 |
| 2015 | full-retrain | 4.0116 | 16 | -0.0125 |
| 2015 | naive-retrain | 4.0233 | 16 | -0.0008 |
| 2015 | lightgbm | 4.0111 | 16 | -0.0130 |
| 2016 | persistence | 4.2750 | 16 | 1.9688 |
| 2016 | seasonal-naive | 4.2481 | 16 | 1.9419 |
| 2016 | static | 2.3062 | 16 | 0.0000 |
| 2016 | full-retrain | 2.2864 | 16 | -0.0198 |
| 2016 | naive-retrain | 2.2927 | 16 | -0.0135 |
| 2016 | lightgbm | 2.2928 | 16 | -0.0134 |

## 7. MASE-Scale Check

### Frozen Scale and Scale-to-Volume Distributions

| Tier | Statistic | N Included | min | p10 | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|---|---|---|
| core | scale | 41 | 9.0182 | 71.5818 | 232.4727 | 1102.5455 | 17061.8182 | 112406.3091 | 761661.2364 |
| core | scale_over_volume | 41 | 0.3916 | 0.6493 | 0.7595 | 0.9852 | 1.1488 | 1.3919 | 2.2491 |
| extended | scale | 22 | 2.9636 | 12.4145 | 39.5000 | 277.3636 | 1439.9636 | 3606.7273 | 21839.0364 |
| extended | scale_over_volume | 22 | 0.4104 | 0.8880 | 1.0539 | 1.3965 | 1.7858 | 2.0219 | 2.2043 |
| sparse | scale | 16 | 0.4727 | 0.9091 | 6.2500 | 32.7727 | 60.1455 | 253.7727 | 1562.4000 |
| sparse | scale_over_volume | 16 | 0.6459 | 0.7019 | 0.8585 | 1.3430 | 1.8586 | 2.5075 | 3.4667 |

### Per-Series MASE Concentration (Seed-Averaged)

| Tier | Model | N Included | Top-3 Share | Median MASE |
|---|---|---|---|---|
| core | persistence | 41 | 0.1258 | 1.3121 |
| core | seasonal-naive | 41 | 0.1284 | 1.3369 |
| core | static | 41 | 0.1241 | 0.9316 |
| core | full-retrain | 41 | 0.1245 | 0.8905 |
| core | naive-retrain | 41 | 0.1242 | 0.9238 |
| core | lightgbm | 41 | 0.1238 | 0.9288 |
| extended | persistence | 22 | 0.5133 | 1.1925 |
| extended | seasonal-naive | 22 | 0.5097 | 1.1885 |
| extended | static | 22 | 0.4725 | 0.7918 |
| extended | full-retrain | 22 | 0.4747 | 0.7763 |
| extended | naive-retrain | 22 | 0.4744 | 0.7776 |
| extended | lightgbm | 22 | 0.4741 | 0.7767 |
| sparse | persistence | 16 | 0.7892 | 1.9583 |
| sparse | seasonal-naive | 16 | 0.7784 | 1.9001 |
| sparse | static | 16 | 0.7747 | 1.1436 |
| sparse | full-retrain | 16 | 0.7791 | 1.1319 |
| sparse | naive-retrain | 16 | 0.7775 | 1.1449 |
| sparse | lightgbm | 16 | 0.7770 | 1.1288 |

### Pairwise MAE Win Counts (MAE-Included Series)

| Tier | Pair (A vs B) | A Lower | B Lower | Ties |
|---|---|---|---|---|
| core | full-retrain vs static | 40 | 1 | 0 |
| core | naive-retrain vs static | 29 | 12 | 0 |
| core | lightgbm vs static | 40 | 1 | 0 |
| core | naive-retrain vs full-retrain | 7 | 34 | 0 |
| core | lightgbm vs full-retrain | 18 | 23 | 0 |
| core | lightgbm vs naive-retrain | 29 | 12 | 0 |
| extended | full-retrain vs static | 21 | 1 | 0 |
| extended | naive-retrain vs static | 16 | 6 | 0 |
| extended | lightgbm vs static | 22 | 0 | 0 |
| extended | naive-retrain vs full-retrain | 4 | 18 | 0 |
| extended | lightgbm vs full-retrain | 16 | 6 | 0 |
| extended | lightgbm vs naive-retrain | 18 | 4 | 0 |
| sparse | full-retrain vs static | 30 | 1 | 0 |
| sparse | naive-retrain vs static | 29 | 2 | 0 |
| sparse | lightgbm vs static | 30 | 1 | 0 |
| sparse | naive-retrain vs full-retrain | 1 | 30 | 0 |
| sparse | lightgbm vs full-retrain | 25 | 6 | 0 |
| sparse | lightgbm vs naive-retrain | 30 | 1 | 0 |

## 8. Lower-Volume Hypothesis

### Spearman Correlation (Volume vs log(MAE_A / MAE_B))

| Role | Pair (A vs B) | Rho Point | N Used | N Dropped | 95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | NaN Samples (L=20/5/60) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| primary | lightgbm vs full-retrain | 0.205 | 82 | 0 | [0.126, 0.283] | [0.124, 0.281] | [0.131, 0.299] | 0/0/0 | supported |
| secondary | lightgbm vs naive-retrain | 0.120 | 82 | 0 | [-0.002, 0.261] | [0.011, 0.242] | [-0.002, 0.231] | 0/0/0 | not established |
| secondary | lightgbm vs static | -0.150 | 82 | 0 | [-0.191, -0.047] | [-0.188, -0.061] | [-0.187, 0.012] | 0/0/0 | not established |

### Median r_s per Formal Tier (Primary Pair)

| Tier | Pair (A vs B) | Median r_s | N Valid |
|---|---|---|---|
| core | lightgbm vs full-retrain | 0.002 | 41 |
| extended | lightgbm vs full-retrain | -0.002 | 22 |
| sparse | lightgbm vs full-retrain | -0.002 | 31 |

## 9. Implementation Notes

- D-027 item 1: Fresh numpy default_rng(seed) per block length L in {20, 5, 60}; shared block weights across all models, pairs, tiers, metrics, and volume statistics.
- D-027 item 2: Formal pairs and tiers restricted to the 6 pairs x 3 tiers x 2 metrics; 'all' tier appears in gate and headline tables only.
- D-027 item 3: Distinguishable only when the 95% interval excludes 0 on the same side at L = 5, 20, and 60.
- D-027 item 4: Interpretation rule compares L = 20 sign classes of macro-MAE and macro-MASE intervals.
- D-027 item 5: Seed-average identity verified for all multi-seed models across all 4 tiers (rtol = 1e-9).
- D-027 item 6: Evaluation ticks, series sets, inclusion flags, and MASE scales verified identical across all runs.
- D-027 item 7: Lower-volume bootstrap intervals computed over finite samples with NaN sample counts reported.
- D-027 item 8: Run discovery and processed data SHA-256 hashes verified against pre-registered values.
- Nothing was tuned and no model was re-run.

## 10. Exploratory

None.
