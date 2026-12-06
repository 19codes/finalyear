# Natural-Drift Screening Report (D-030 / D-028 / D-029)

Pre-registered natural-drift screening executed strictly on `demand` (D-029 item 2) with zero forecast, baseline, or detector inputs.

## 1. Provenance

- Command: `scripts/screen_natural_drift.py`
- Git commit SHA: `7a831589480ed1ed8516575b2ea7c9e83f99bfb9` (clean: `True`)
- `series.parquet` SHA-256: `91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB`
- `series_meta.parquet` SHA-256: `FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1`
- Versions: python=3.11.18, numpy=2.4.6, pandas=3.1.1, ruptures=v1.1.10, holidays=0.108

## 2. Protocol Parameters & Limitations (D-030)

- Screened ticks: `261..1300` (208 blocks x 5 business ticks = 1040 ticks).
- Unscreened evaluation tail ticks: `[1301, 1302, 1303, 1304]` (4 ticks excluded by the exact 208-block partition).
- Signal: `x_j = ln(1 + sum(demand over block j))` (`demand` only, no holiday removal).
- Change-point detector: `ruptures.Pelt(model='l2', min_size=8, jump=2)`, penalty = `3.0 * sigma_hat^2 * ln(208)`.
- Qualifying threshold: `|delta| >= max(0.5, sigma_hat)`; strong threshold: `|delta| >= max(1.0, 2.0 * sigma_hat)`.
- Seasonal-recurrence guard: pairs of same-series, same-sign qualifying events separated by `52k +/- 4` blocks (`k in [1, 2, 3]`) are both flagged recurrent and excluded from `N_qual` / `N_strong`.
- Return days (`demand_net < 0`, target `0`, D-029 item 3): `378` series-days in the screened window (`484` across all ticks `0..1304`).
- Stated limitations: (1) no holiday removal is applied to the block signal; (2) seasonality visible in only a single year is not caught by the recurrence guard, and genuine events coinciding with a 52k-block echo are excluded; (3) autocorrelated series can produce spurious level-shift candidates (see Section 7).

## 3. Summary Counts & D-020 #6 Outcome

- **D-020 #6 Outcome (`natural_drift_primary`):** `N_qual = 53 >= 5`: **natural drift remains the primary continual-learning evaluation** (per D-030 item 7, both all non-recurrent qualifying segments `N_qual` and strong-only segments `N_strong` are reported in M10 because autocorrelation alone can exceed the floor).
- **Overall non-recurrent qualifying events (`N_qual`):** `53`
- **Overall non-recurrent strong events (`N_strong`):** `38`

| Tier | Eligible | Screened | Degenerate | Total Pelt CPs | Qualifying (incl. recurrent) | Recurrent Qualifying | N_qual | N_strong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| core | 41 | 41 | 0 | 49 | 41 | 4 | 37 | 31 |
| extended | 22 | 22 | 0 | 20 | 15 | 2 | 13 | 7 |
| sparse | 18 | 16 | 2 | 14 | 7 | 4 | 3 | 0 |
| **total** | **81** | **79** | **2** | **83** | **63** | **10** | **53** | **38** |

## 4. Series Accounting (All 94 Series)

- Total series: `94` (`screened=79`, `ineligible=13`, `degenerate=2`)

### 4.1 Ineligible & Degenerate Series

| Series | Tier | Status | First Tick | Pre-Eval Obs | Reason |
|---|---|---|---:|---:|---|
| Category_001|Whse_A | sparse | ineligible | 373 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_002|Whse_S | sparse | ineligible | 314 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_008|Whse_C | sparse | ineligible | 791 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_012|Whse_A | sparse | ineligible | 236 | 25 | insufficient pre-eval history (25 < min_history_days=60) |
| Category_012|Whse_C | sparse | ineligible | 578 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_012|Whse_J | sparse | ineligible | 496 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_012|Whse_S | sparse | ineligible | 527 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_014|Whse_S | sparse | ineligible | 283 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_016|Whse_A | sparse | ineligible | 1137 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_016|Whse_S | sparse | ineligible | 805 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_017|Whse_S | sparse | ineligible | 689 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_020|Whse_C | sparse | ineligible | 357 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_027|Whse_A | sparse | ineligible | 564 | 0 | series introduction (first record at or after eval_start_tick) |
| Category_010|Whse_S | sparse | degenerate | 107 | 154 | sigma_hat == 0 |
| Category_025|Whse_S | sparse | degenerate | 27 | 234 | sigma_hat == 0 |

### 4.2 Screened Series

| Series | Tier | First Tick | Pre-Eval Obs | sigma_hat |
|---|---|---:|---:|---:|
| Category_001|Whse_C | core | 1 | 260 | 1.0364 |
| Category_001|Whse_J | core | 3 | 258 | 0.2828 |
| Category_001|Whse_S | core | 0 | 261 | 1.0996 |
| Category_003|Whse_A | core | 2 | 259 | 0.6779 |
| Category_003|Whse_J | extended | 15 | 246 | 1.4108 |
| Category_003|Whse_S | extended | 2 | 259 | 1.7110 |
| Category_004|Whse_S | sparse | 1 | 260 | 5.1202 |
| Category_005|Whse_A | extended | 1 | 260 | 1.0791 |
| Category_005|Whse_C | core | 1 | 260 | 0.5762 |
| Category_005|Whse_J | core | 3 | 258 | 0.2616 |
| Category_005|Whse_S | core | 0 | 261 | 0.7864 |
| Category_006|Whse_A | core | 1 | 260 | 0.7069 |
| Category_006|Whse_C | extended | 1 | 260 | 1.6273 |
| Category_006|Whse_J | core | 3 | 258 | 0.4067 |
| Category_006|Whse_S | core | 0 | 261 | 0.9891 |
| Category_007|Whse_A | core | 1 | 260 | 0.4796 |
| Category_007|Whse_C | core | 1 | 260 | 0.6684 |
| Category_007|Whse_J | core | 3 | 258 | 0.8333 |
| Category_007|Whse_S | core | 1 | 260 | 1.0651 |
| Category_008|Whse_A | sparse | 107 | 154 | 1.1517 |
| Category_008|Whse_J | extended | 3 | 258 | 1.2513 |
| Category_009|Whse_A | core | 1 | 260 | 0.9038 |
| Category_009|Whse_C | sparse | 1 | 260 | 1.2573 |
| Category_009|Whse_J | core | 4 | 257 | 1.0890 |
| Category_009|Whse_S | core | 1 | 260 | 0.9768 |
| Category_010|Whse_A | sparse | 2 | 259 | 1.7973 |
| Category_010|Whse_J | sparse | 166 | 95 | 1.0017 |
| Category_011|Whse_A | extended | 1 | 260 | 1.3034 |
| Category_011|Whse_C | sparse | 1 | 260 | 3.5298 |
| Category_011|Whse_J | core | 3 | 258 | 0.6074 |
| Category_011|Whse_S | extended | 0 | 261 | 2.8508 |
| Category_013|Whse_A | extended | 2 | 259 | 1.0147 |
| Category_013|Whse_J | core | 3 | 258 | 0.9229 |
| Category_013|Whse_S | sparse | 15 | 246 | 5.7700 |
| Category_015|Whse_A | core | 2 | 259 | 0.8091 |
| Category_015|Whse_C | extended | 1 | 260 | 1.0018 |
| Category_015|Whse_J | core | 3 | 258 | 0.7056 |
| Category_015|Whse_S | core | 1 | 260 | 1.2695 |
| Category_017|Whse_A | sparse | 16 | 245 | 2.6890 |
| Category_017|Whse_J | sparse | 3 | 258 | 1.4998 |
| Category_018|Whse_A | core | 2 | 259 | 0.7499 |
| Category_018|Whse_J | extended | 3 | 258 | 0.9765 |
| Category_018|Whse_S | sparse | 1 | 260 | 1.5973 |
| Category_019|Whse_A | core | 0 | 261 | 0.2617 |
| Category_019|Whse_C | core | 1 | 260 | 0.4533 |
| Category_019|Whse_J | core | 3 | 258 | 0.2015 |
| Category_019|Whse_S | core | 0 | 261 | 0.3833 |
| Category_020|Whse_S | extended | 1 | 260 | 1.4447 |
| Category_021|Whse_A | core | 1 | 260 | 0.5323 |
| Category_021|Whse_C | extended | 1 | 260 | 1.2034 |
| Category_021|Whse_J | core | 3 | 258 | 0.6377 |
| Category_021|Whse_S | core | 0 | 261 | 1.3719 |
| Category_022|Whse_A | sparse | 1 | 260 | 2.1519 |
| Category_022|Whse_J | sparse | 3 | 258 | 2.1668 |
| Category_022|Whse_S | extended | 2 | 259 | 1.3156 |
| Category_023|Whse_A | sparse | 10 | 251 | 2.1369 |
| Category_023|Whse_C | extended | 1 | 260 | 1.8685 |
| Category_023|Whse_J | core | 3 | 258 | 1.1575 |
| Category_023|Whse_S | extended | 3 | 258 | 1.2592 |
| Category_024|Whse_A | core | 1 | 260 | 0.7460 |
| Category_024|Whse_C | extended | 1 | 260 | 1.0389 |
| Category_024|Whse_J | core | 3 | 258 | 0.9041 |
| Category_024|Whse_S | core | 0 | 261 | 1.2792 |
| Category_026|Whse_A | core | 1 | 260 | 0.5807 |
| Category_026|Whse_J | core | 3 | 258 | 0.5226 |
| Category_026|Whse_S | sparse | 2 | 259 | 2.8284 |
| Category_028|Whse_A | core | 1 | 260 | 0.7506 |
| Category_028|Whse_J | core | 3 | 258 | 0.5239 |
| Category_028|Whse_S | extended | 1 | 260 | 1.3725 |
| Category_029|Whse_A | sparse | 14 | 247 | 2.4696 |
| Category_030|Whse_C | extended | 1 | 260 | 0.9581 |
| Category_030|Whse_J | extended | 3 | 258 | 0.6662 |
| Category_030|Whse_S | core | 0 | 261 | 0.5987 |
| Category_031|Whse_A | extended | 1 | 260 | 1.0124 |
| Category_031|Whse_J | extended | 4 | 257 | 0.9302 |
| Category_032|Whse_C | sparse | 30 | 231 | 5.7700 |
| Category_032|Whse_J | core | 2 | 259 | 0.7442 |
| Category_032|Whse_S | extended | 0 | 261 | 2.0644 |
| Category_033|Whse_J | core | 3 | 258 | 0.5678 |

## 5. Detected Change Points

| Series | Tier | Block | Tick (Date) | Seg A -> Seg B Ticks | Seg A -> Seg B Dates | Dir | delta | sigma_hat | Qualifying | Strong | Recurrent |
|---|---|---:|---|---|---|---:|---:|---:|---|---|---|
| Category_001|Whse_J | core | 54 | 531 (2014-01-14) | 261..530 -> 531..1010 | 2013-01-01..2015-11-16 | + | +0.2518 | 0.2828 | False | False | False |
| Category_001|Whse_J | core | 150 | 1011 (2015-11-17) | 531..1010 -> 1011..1050 | 2014-01-14..2016-01-11 | - | -1.0101 | 0.2828 | True | True | False |
| Category_001|Whse_J | core | 158 | 1051 (2016-01-12) | 1011..1050 -> 1051..1300 | 2015-11-17..2016-12-26 | + | +1.1145 | 0.2828 | True | True | False |
| Category_001|Whse_S | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -1.6345 | 1.0996 | True | False | False |
| Category_003|Whse_A | core | 100 | 761 (2014-12-02) | 261..760 -> 761..800 | 2013-01-01..2015-01-26 | - | -1.1580 | 0.6779 | True | False | False |
| Category_003|Whse_A | core | 108 | 801 (2015-01-27) | 761..800 -> 801..1300 | 2014-12-02..2016-12-26 | + | +1.7483 | 0.6779 | True | True | False |
| Category_003|Whse_S | extended | 158 | 1051 (2016-01-12) | 261..1050 -> 1051..1300 | 2013-01-01..2016-12-26 | - | -5.7881 | 1.7110 | True | True | False |
| Category_004|Whse_S | sparse | 154 | 1031 (2015-12-15) | 261..1030 -> 1031..1300 | 2013-01-01..2016-12-26 | - | -4.1874 | 5.1202 | False | False | False |
| Category_005|Whse_A | extended | 100 | 761 (2014-12-02) | 261..760 -> 761..800 | 2013-01-01..2015-01-26 | - | -3.0683 | 1.0791 | True | True | False |
| Category_005|Whse_A | extended | 108 | 801 (2015-01-27) | 761..800 -> 801..990 | 2014-12-02..2015-10-19 | + | +2.4702 | 1.0791 | True | True | True |
| Category_005|Whse_A | extended | 146 | 991 (2015-10-20) | 801..990 -> 991..1050 | 2015-01-27..2016-01-11 | - | -2.0175 | 1.0791 | True | False | False |
| Category_005|Whse_A | extended | 158 | 1051 (2016-01-12) | 991..1050 -> 1051..1300 | 2015-10-20..2016-12-26 | + | +1.9578 | 1.0791 | True | False | True |
| Category_005|Whse_C | core | 36 | 441 (2013-09-10) | 261..440 -> 441..480 | 2013-01-01..2013-11-04 | - | -1.3285 | 0.5762 | True | True | False |
| Category_005|Whse_C | core | 44 | 481 (2013-11-05) | 441..480 -> 481..810 | 2013-09-10..2015-02-09 | + | +1.4742 | 0.5762 | True | True | False |
| Category_005|Whse_C | core | 110 | 811 (2015-02-10) | 481..810 -> 811..850 | 2013-11-05..2015-04-06 | - | -1.2617 | 0.5762 | True | True | False |
| Category_005|Whse_C | core | 118 | 851 (2015-04-07) | 811..850 -> 851..1300 | 2015-02-10..2016-12-26 | + | +1.3140 | 0.5762 | True | True | False |
| Category_005|Whse_J | core | 54 | 531 (2014-01-14) | 261..530 -> 531..1030 | 2013-01-01..2015-12-14 | + | +0.1954 | 0.2616 | False | False | False |
| Category_005|Whse_J | core | 154 | 1031 (2015-12-15) | 531..1030 -> 1031..1070 | 2014-01-14..2016-02-08 | - | -1.6341 | 0.2616 | True | True | False |
| Category_005|Whse_J | core | 162 | 1071 (2016-02-09) | 1031..1070 -> 1071..1300 | 2015-12-15..2016-12-26 | + | +1.5723 | 0.2616 | True | True | False |
| Category_005|Whse_S | core | 160 | 1061 (2016-01-26) | 261..1060 -> 1061..1300 | 2013-01-01..2016-12-26 | - | -0.5667 | 0.7864 | False | False | False |
| Category_006|Whse_A | core | 46 | 491 (2013-11-19) | 261..490 -> 491..530 | 2013-01-01..2014-01-13 | - | -1.9859 | 0.7069 | True | True | True |
| Category_006|Whse_A | core | 54 | 531 (2014-01-14) | 491..530 -> 531..1030 | 2013-11-19..2015-12-14 | + | +1.9061 | 0.7069 | True | True | True |
| Category_006|Whse_A | core | 154 | 1031 (2015-12-15) | 531..1030 -> 1031..1070 | 2014-01-14..2016-02-08 | - | -2.1978 | 0.7069 | True | True | True |
| Category_006|Whse_A | core | 162 | 1071 (2016-02-09) | 1031..1070 -> 1071..1300 | 2015-12-15..2016-12-26 | + | +2.1707 | 0.7069 | True | True | True |
| Category_006|Whse_C | extended | 42 | 471 (2013-10-22) | 261..470 -> 471..1300 | 2013-01-01..2016-12-26 | + | +1.6757 | 1.6273 | True | False | False |
| Category_006|Whse_J | core | 152 | 1021 (2015-12-01) | 261..1020 -> 1021..1060 | 2013-01-01..2016-01-25 | - | -1.7166 | 0.4067 | True | True | False |
| Category_006|Whse_J | core | 160 | 1061 (2016-01-26) | 1021..1060 -> 1061..1300 | 2015-12-01..2016-12-26 | + | +1.7635 | 0.4067 | True | True | False |
| Category_006|Whse_S | core | 168 | 1101 (2016-03-22) | 261..1100 -> 1101..1300 | 2013-01-01..2016-12-26 | - | -2.3711 | 0.9891 | True | True | False |
| Category_007|Whse_C | core | 46 | 491 (2013-11-19) | 261..490 -> 491..1060 | 2013-01-01..2016-01-25 | + | +0.6474 | 0.6684 | False | False | False |
| Category_007|Whse_C | core | 160 | 1061 (2016-01-26) | 491..1060 -> 1061..1100 | 2013-11-19..2016-03-21 | - | -2.0126 | 0.6684 | True | True | False |
| Category_007|Whse_C | core | 168 | 1101 (2016-03-22) | 1061..1100 -> 1101..1300 | 2016-01-26..2016-12-26 | + | +2.4139 | 0.6684 | True | True | False |
| Category_007|Whse_J | core | 150 | 1011 (2015-11-17) | 261..1010 -> 1011..1060 | 2013-01-01..2016-01-25 | - | -1.6805 | 0.8333 | True | True | False |
| Category_007|Whse_J | core | 160 | 1061 (2016-01-26) | 1011..1060 -> 1061..1300 | 2015-11-17..2016-12-26 | + | +1.5423 | 0.8333 | True | False | False |
| Category_007|Whse_S | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1180 | 2013-01-01..2016-07-11 | - | -4.4023 | 1.0651 | True | True | False |
| Category_007|Whse_S | core | 184 | 1181 (2016-07-12) | 1041..1180 -> 1181..1220 | 2015-12-29..2016-09-05 | - | -3.3129 | 1.0651 | True | True | False |
| Category_007|Whse_S | core | 192 | 1221 (2016-09-06) | 1181..1220 -> 1221..1300 | 2016-07-12..2016-12-26 | + | +3.5392 | 1.0651 | True | True | False |
| Category_008|Whse_A | sparse | 82 | 671 (2014-07-29) | 261..670 -> 671..1300 | 2013-01-01..2016-12-26 | + | +0.7440 | 1.1517 | False | False | False |
| Category_008|Whse_J | extended | 162 | 1071 (2016-02-09) | 261..1070 -> 1071..1300 | 2013-01-01..2016-12-26 | - | -0.8744 | 1.2513 | False | False | False |
| Category_009|Whse_A | core | 122 | 871 (2015-05-05) | 261..870 -> 871..1300 | 2013-01-01..2016-12-26 | + | +0.6303 | 0.9038 | False | False | False |
| Category_009|Whse_C | sparse | 54 | 531 (2014-01-14) | 261..530 -> 531..570 | 2013-01-01..2014-03-10 | - | -2.7285 | 1.2573 | True | True | True |
| Category_009|Whse_C | sparse | 62 | 571 (2014-03-11) | 531..570 -> 571..800 | 2014-01-14..2015-01-26 | + | +2.9056 | 1.2573 | True | True | True |
| Category_009|Whse_C | sparse | 108 | 801 (2015-01-27) | 571..800 -> 801..840 | 2014-03-11..2015-03-23 | - | -3.4444 | 1.2573 | True | True | True |
| Category_009|Whse_C | sparse | 116 | 841 (2015-03-24) | 801..840 -> 841..1300 | 2015-01-27..2016-12-26 | + | +3.3046 | 1.2573 | True | True | True |
| Category_009|Whse_S | core | 158 | 1051 (2016-01-12) | 261..1050 -> 1051..1190 | 2013-01-01..2016-07-25 | - | -4.1255 | 0.9768 | True | True | False |
| Category_009|Whse_S | core | 186 | 1191 (2016-07-26) | 1051..1190 -> 1191..1300 | 2016-01-12..2016-12-26 | + | +1.5239 | 0.9768 | True | False | False |
| Category_010|Whse_J | sparse | 60 | 561 (2014-02-25) | 261..560 -> 561..1080 | 2013-01-01..2016-02-22 | + | +0.8690 | 1.0017 | False | False | False |
| Category_010|Whse_J | sparse | 164 | 1081 (2016-02-23) | 561..1080 -> 1081..1300 | 2014-02-25..2016-12-26 | + | +1.2790 | 1.0017 | True | False | False |
| Category_011|Whse_S | extended | 164 | 1081 (2016-02-23) | 261..1080 -> 1081..1300 | 2013-01-01..2016-12-26 | - | -1.9648 | 2.8508 | False | False | False |
| Category_013|Whse_S | sparse | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -4.2411 | 5.7700 | False | False | False |
| Category_015|Whse_C | extended | 18 | 351 (2013-05-07) | 261..350 -> 351..880 | 2013-01-01..2015-05-18 | + | +1.4070 | 1.0018 | True | False | False |
| Category_015|Whse_C | extended | 124 | 881 (2015-05-19) | 351..880 -> 881..1300 | 2013-05-07..2016-12-26 | + | +0.6571 | 1.0018 | False | False | False |
| Category_015|Whse_S | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -3.7174 | 1.2695 | True | True | False |
| Category_018|Whse_A | core | 48 | 501 (2013-12-03) | 261..500 -> 501..540 | 2013-01-01..2014-01-27 | - | -1.1986 | 0.7499 | True | False | False |
| Category_018|Whse_A | core | 56 | 541 (2014-01-28) | 501..540 -> 541..1300 | 2013-12-03..2016-12-26 | + | +1.6674 | 0.7499 | True | True | False |
| Category_018|Whse_S | sparse | 158 | 1051 (2016-01-12) | 261..1050 -> 1051..1300 | 2013-01-01..2016-12-26 | - | -2.4588 | 1.5973 | True | False | False |
| Category_019|Whse_C | core | 32 | 421 (2013-08-13) | 261..420 -> 421..460 | 2013-01-01..2013-10-07 | - | -1.6250 | 0.4533 | True | True | False |
| Category_019|Whse_C | core | 40 | 461 (2013-10-08) | 421..460 -> 461..1300 | 2013-08-13..2016-12-26 | + | +1.8413 | 0.4533 | True | True | False |
| Category_019|Whse_J | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1080 | 2013-01-01..2016-02-22 | - | -1.9996 | 0.2015 | True | True | False |
| Category_019|Whse_J | core | 164 | 1081 (2016-02-23) | 1041..1080 -> 1081..1300 | 2015-12-29..2016-12-26 | + | +2.0230 | 0.2015 | True | True | False |
| Category_019|Whse_S | core | 160 | 1061 (2016-01-26) | 261..1060 -> 1061..1300 | 2013-01-01..2016-12-26 | - | -0.4883 | 0.3833 | False | False | False |
| Category_020|Whse_S | extended | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -6.8443 | 1.4447 | True | True | False |
| Category_021|Whse_A | core | 106 | 791 (2015-01-13) | 261..790 -> 791..1300 | 2013-01-01..2016-12-26 | + | +0.4545 | 0.5323 | False | False | False |
| Category_021|Whse_S | core | 158 | 1051 (2016-01-12) | 261..1050 -> 1051..1300 | 2013-01-01..2016-12-26 | - | -3.1542 | 1.3719 | True | True | False |
| Category_022|Whse_A | sparse | 58 | 551 (2014-02-11) | 261..550 -> 551..1300 | 2013-01-01..2016-12-26 | + | +1.6608 | 2.1519 | False | False | False |
| Category_022|Whse_S | extended | 160 | 1061 (2016-01-26) | 261..1060 -> 1061..1300 | 2013-01-01..2016-12-26 | - | -2.7438 | 1.3156 | True | True | False |
| Category_023|Whse_A | sparse | 18 | 351 (2013-05-07) | 261..350 -> 351..740 | 2013-01-01..2014-11-03 | + | +2.5048 | 2.1369 | True | False | False |
| Category_023|Whse_A | sparse | 96 | 741 (2014-11-04) | 351..740 -> 741..1300 | 2013-05-07..2016-12-26 | - | -1.7530 | 2.1369 | False | False | False |
| Category_023|Whse_J | core | 96 | 741 (2014-11-04) | 261..740 -> 741..1300 | 2013-01-01..2016-12-26 | - | -1.5673 | 1.1575 | True | False | False |
| Category_023|Whse_S | extended | 30 | 411 (2013-07-30) | 261..410 -> 411..470 | 2013-01-01..2013-10-21 | - | -2.1473 | 1.2592 | True | False | False |
| Category_023|Whse_S | extended | 42 | 471 (2013-10-22) | 411..470 -> 471..1050 | 2013-07-30..2016-01-11 | + | +2.7090 | 1.2592 | True | True | False |
| Category_023|Whse_S | extended | 158 | 1051 (2016-01-12) | 471..1050 -> 1051..1300 | 2013-10-22..2016-12-26 | - | -1.1502 | 1.2592 | False | False | False |
| Category_024|Whse_S | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -3.3615 | 1.2792 | True | True | False |
| Category_026|Whse_S | sparse | 158 | 1051 (2016-01-12) | 261..1050 -> 1051..1300 | 2013-01-01..2016-12-26 | - | -2.5202 | 2.8284 | False | False | False |
| Category_028|Whse_J | core | 150 | 1011 (2015-11-17) | 261..1010 -> 1011..1050 | 2013-01-01..2016-01-11 | - | -1.3598 | 0.5239 | True | True | False |
| Category_028|Whse_J | core | 158 | 1051 (2016-01-12) | 1011..1050 -> 1051..1300 | 2015-11-17..2016-12-26 | + | +1.4423 | 0.5239 | True | True | False |
| Category_028|Whse_S | extended | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1100 | 2013-01-01..2016-03-21 | - | -7.3094 | 1.3725 | True | True | False |
| Category_028|Whse_S | extended | 168 | 1101 (2016-03-22) | 1041..1100 -> 1101..1300 | 2015-12-29..2016-12-26 | + | +4.6802 | 1.3725 | True | True | False |
| Category_030|Whse_C | extended | 8 | 301 (2013-02-26) | 261..300 -> 301..730 | 2013-01-01..2014-10-20 | + | +1.8532 | 0.9581 | True | False | False |
| Category_030|Whse_C | extended | 94 | 731 (2014-10-21) | 301..730 -> 731..1300 | 2013-02-26..2016-12-26 | + | +0.7346 | 0.9581 | False | False | False |
| Category_030|Whse_S | core | 156 | 1041 (2015-12-29) | 261..1040 -> 1041..1300 | 2013-01-01..2016-12-26 | - | -0.4347 | 0.5987 | False | False | False |
| Category_032|Whse_S | extended | 192 | 1221 (2016-09-06) | 261..1220 -> 1221..1300 | 2013-01-01..2016-12-26 | - | -3.5784 | 2.0644 | True | False | False |
| Category_033|Whse_J | core | 154 | 1031 (2015-12-15) | 261..1030 -> 1031..1070 | 2013-01-01..2016-02-08 | - | -1.3842 | 0.5678 | True | True | False |
| Category_033|Whse_J | core | 162 | 1071 (2016-02-09) | 1031..1070 -> 1071..1300 | 2015-12-15..2016-12-26 | + | +1.5372 | 0.5678 | True | True | False |

## 6. D-028 Holiday Suppression Counts (Locked `holidays` Package)

- Locked `holidays` version: `0.108`; axis ticks: `1305`; warm-up ticks (`0..260`): `261`.
- **Selected primary half-window `w` (`<= 10%` warm-up union budget):** `w = 0` business ticks.

| Calendar | Window w (bdays) | Holiday Ticks | Suppressed All (Share) | Suppressed Warm-up (Share) |
|---|---:|---:|---:|---:|
| none | 0 | 0 | 0 (0.0%) | 0 (0.0%) |
| none | 1 | 0 | 0 (0.0%) | 0 (0.0%) |
| none | 2 | 0 | 0 (0.0%) | 0 (0.0%) |
| none | 3 | 0 | 0 (0.0%) | 0 (0.0%) |
| IN | 0 | 68 | 68 (5.2%) | 13 (5.0%) |
| IN | 1 | 68 | 184 (14.1%) | 37 (14.2%) |
| IN | 2 | 68 | 287 (22.0%) | 57 (21.8%) |
| IN | 3 | 68 | 385 (29.5%) | 77 (29.5%) |
| US | 0 | 50 | 50 (3.8%) | 10 (3.8%) |
| US | 1 | 50 | 149 (11.4%) | 30 (11.5%) |
| US | 2 | 50 | 248 (19.0%) | 50 (19.2%) |
| US | 3 | 50 | 339 (26.0%) | 68 (26.1%) |
| union | 0 | 112 | 112 (8.6%) | 21 (8.0%) |
| union | 1 | 112 | 305 (23.4%) | 59 (22.6%) |
| union | 2 | 112 | 473 (36.2%) | 91 (34.9%) |
| union | 3 | 112 | 616 (47.2%) | 119 (45.6%) |

## 7. Synthetic Calibration (D-030 Item 8)

| Scenario | Replicates | Metric | Rate |
|---|---:|---|---:|
| null: iid N(0, 0.5^2) | 100 | qualifying_false_alarm_rate | 0.00% |
| null: AR(1) phi=0.5 | 100 | qualifying_false_alarm_rate | 15.00% |
| null: AR(1) phi=0.8 | 100 | qualifying_false_alarm_rate | 90.00% |
| null: sinusoid amp=0.6 period=52 + iid noise (before recurrence guard) | 100 | qualifying_false_alarm_rate | 20.00% |
| step +0.5 at block 100 on AR(1) phi=0.5 (within +/-8 blocks) | 100 | step_detection_rate | 18.00% |
| step +1.0 at block 100 on AR(1) phi=0.5 (within +/-8 blocks) | 100 | step_detection_rate | 87.00% |
| step +1.5 at block 100 on AR(1) phi=0.5 (within +/-8 blocks) | 100 | step_detection_rate | 99.00% |
