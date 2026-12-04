# Forecast Analysis Reading (AN1-3)

Status: a reading of docs/results/forecast_analysis.md, written 2026-12-04. This file is not a result source: every number below is copied from a table in the generated report.

## 1. What was run

- Script: scripts/analyze_forecasts.py (AN1-2), run once with default options on a clean tree at commit 73539e4, under D-026 and D-027 (both committed before any forecast file was analysed). No option, pair, tier, block length, seed or rule was changed after that run.
- Generated file: docs/results/forecast_analysis.md. SHA-256 of the file as written (LF line endings): 5434EDD119087ADEC65B21E21E28F0AAE788E9D27D2953E27063856C0A9CD36C.
- Reproducibility: the script was run a second time with --output pointing to a temporary file. The two reports differ only in the Command line and in the clean flag (the second run started with the first report present as an untracked file, so it recorded clean: False). All numbers are identical.
- Gate: all 22 runs x 4 tiers PASS (relative tolerance 1e-9, series counts exact). The seed-average identity holds in all 32 rows (largest relative difference 3.99e-16).
- Labels below are rule outputs, not judgements. "distinguishable": the 95% interval excludes 0 on the same side at block lengths 5, 20 and 60 (D-027 item 3). "interpretable" / "metric-dependent": the sign classes of the macro-MAE and macro-MASE differences at block length 20 agree / disagree (D-027 item 4). "supported": the D-026 item 8 rule. All intervals are descriptive and uncorrected for multiplicity (6 pairs x 3 tiers x 2 metrics). Pair differences are A minus B, so a negative difference means A has the lower error.

## 2. Series sets

- Tiers: core 41 series, extended 22, sparse 31 (94 in total). Macro-MAE uses every series of a tier. Macro-MASE uses 41, 22 and 16 series respectively.
- The evaluation config excludes a series from MASE if it has fewer than min_history_days = 60 pre-evaluation observations. A read-only check on 2026-12-04 (not one of the protocol outputs) found 12 sparse series with no pre-evaluation history (first seen at or after tick 261) and 1 sparse series with fewer than 60 observations. These account for 13 of the 15 sparse series outside the macro-MASE set. The other 2 were examined in a second read-only check on 2026-12-04 (also not a protocol output): both have at least 60 pre-evaluation observations (Category_025 x Whse_S and Category_010 x Whse_S) and a frozen lag-5 MASE scale of exactly 0, so MASE is undefined for them (D-016 4); they keep MAE. Together 12 + 1 + 2 = 15 sparse series are outside the macro-MASE set and 16 are inside.

## 3. Core tier (41 series)

- full-retrain has the lowest macro-MASE (0.9171) and the lowest macro-MAE (43343.04) of the four compared models. Its differences are distinguishable and interpretable against static (MASE -0.0294, MAE -1909.03), naive-retrain (naive-retrain minus full-retrain: MASE +0.0078, MAE +967.76) and lightgbm (lightgbm minus full-retrain: MASE +0.0084, MAE +2028.56).
- naive-retrain vs static: MASE -0.0216 and MAE -941.27, distinguishable and interpretable.
- lightgbm vs static: MASE -0.0210 (distinguishable) but MAE +119.54 with an interval at block length 20 of [-273.76, 630.66] (not distinguishable). The pair is metric-dependent. lightgbm has the lower MAE on 40 of the 41 core series and the higher MAE on 1.
- lightgbm vs naive-retrain: MASE +0.0006 (not distinguishable), MAE +1060.81 (distinguishable). The pair is metric-dependent. lightgbm has the lower MAE on 29 of 41 series.
- lightgbm has the lower MAE than full-retrain on 18 of 41 series.
- Shares of the macro-MASE gap between static and full-retrain: naive-retrain -0.0216 of -0.0294, lightgbm -0.0210 of -0.0294.

## 4. Extended tier (22 series)

- lightgbm has the lowest macro-MASE (1.2268) and the lowest macro-MAE (2273.87) of the four compared models.
- lightgbm vs full-retrain: MASE -0.0025 (interval at block length 20 [-0.0035, -0.0011]) and MAE -8.32. lightgbm vs naive-retrain: MASE -0.0069 and MAE -21.46. lightgbm vs static: MASE -0.0191 and MAE -38.88. All three pairs are distinguishable on both metrics and interpretable.
- lightgbm has the lower MAE than full-retrain on 16 of 22 series, than naive-retrain on 18 of 22, and than static on 22 of 22.
- naive-retrain vs full-retrain: MASE +0.0044 is not distinguishable (the interval at block length 60 is [-0.0003, 0.0088]); MAE +13.14 is distinguishable.

## 5. Sparse tier (31 series for MAE, 16 for MASE)

- MASE concentration (section 7 of the report): the 3 series with the largest MASE supply between 0.7747 and 0.7892 of the sum of per-series MASE for the six models in this tier. For a uniform spread over 16 series the share would be 3/16 = 0.1875. The same shares are 0.4725 to 0.5133 in the extended tier (uniform 3/22 = 0.1364) and 0.1238 to 0.1284 in the core tier (uniform 3/41 = 0.0732).
- Frozen MASE scale in this tier (16 series): minimum 0.4727, median 32.7727, maximum 1562.4000.
- lightgbm vs static: MASE -0.0143 and MAE -19.95, distinguishable on both and interpretable. lightgbm vs naive-retrain: MASE -0.0243 and MAE -0.28, distinguishable on both and interpretable.
- lightgbm vs full-retrain: MASE -0.0307 is distinguishable, MAE -0.02 has an interval at block length 20 of [-0.1056, 0.0682] (not distinguishable). The pair is metric-dependent.
- full-retrain vs static: MASE +0.0163 (not distinguishable), MAE -19.93 (distinguishable). Metric-dependent.
- naive-retrain vs static: MASE +0.0100 (not distinguishable), MAE -19.67 (distinguishable). Metric-dependent; the two differences have opposite signs.
- naive-retrain vs full-retrain: MASE -0.0063 (not distinguishable), MAE +0.26 (distinguishable). Metric-dependent.
- static has the higher MAE than full-retrain on 30 of 31 series, than naive-retrain on 29 of 31, and than lightgbm on 30 of 31.
- lightgbm has the lowest macro-MASE (4.1621) of the four compared models and the lowest median per-series MASE (1.1288, against 1.1319 for full-retrain, 1.1436 for static and 1.1449 for naive-retrain). These are descriptive; the rule labels above decide which pair orderings are interpretable.
- No series was trimmed or excluded because of the MASE scale (D-026 item 7).

## 6. Over time (calendar-year macro-MASE, descriptive, no intervals)

- Core and extended tiers: the difference to static is negative in every year 2013 to 2016 for full-retrain, naive-retrain and lightgbm in the core tier and for full-retrain and lightgbm in the extended tier. For naive-retrain in the extended tier it is +0.0029 in 2013 and -0.0000 in 2014, then negative.
- For all three models in both tiers the largest difference to static in magnitude is in 2016 (core: full-retrain -0.0593, naive-retrain -0.0566, lightgbm -0.0471; extended: full-retrain -0.0366, naive-retrain -0.0417, lightgbm -0.0400). In the core tier the smallest is in 2013 (full-retrain -0.0073, naive-retrain -0.0007, lightgbm -0.0060).
- Sparse tier: full-retrain is above static in 2013 (+0.1040) and below it in 2014 to 2016 (-0.0064, -0.0125, -0.0198). naive-retrain is above static in 2013 and 2014 (+0.0194, +0.0348) and below it in 2015 and 2016 (-0.0008, -0.0135). lightgbm is below static in every year (-0.0162, -0.0147, -0.0130, -0.0134).
- persistence and seasonal-naive are above static in every year and tier.

## 7. Lower-volume hypothesis (D-026 item 8)

- Primary comparison, lightgbm vs full-retrain: Spearman rho 0.205 between pre-evaluation mean demand and log(MAE_lightgbm / MAE_full-retrain), over 82 series (N dropped for zero MAE: 0). The 95% interval is [0.126, 0.283] at block length 20, [0.124, 0.281] at 5 and [0.131, 0.299] at 60. It excludes 0 on the positive side at all three, so the pre-registered rule labels the hypothesis supported.
- The 82 series are the MAE-included series with a defined volume. The 12 sparse series with no pre-evaluation history have no volume and are not in this statistic, so it does not describe series that first appear after the warm-up period.
- The median log MAE ratio (lightgbm vs full-retrain) is 0.002 in the core tier, -0.002 in the extended tier and -0.002 in the sparse tier.
- Secondary comparisons (not the pre-registered test): lightgbm vs naive-retrain rho 0.120 with intervals [-0.002, 0.261], [0.011, 0.242] and [-0.002, 0.231] (not established); lightgbm vs static rho -0.150 with intervals [-0.191, -0.047], [-0.188, -0.061] and [-0.187, 0.012] (not established). The sign of the association depends on the comparator.

## 8. Limits of this reading

- The result is a small rank correlation for one pre-registered comparison, uncorrected for multiplicity. It does not identify a mechanism.
- The bootstrap resamples blocks of time with the 94 series held fixed, so the intervals describe variation over time on this stream, not variation across series or datasets.
- Seed ranges and the bootstrap intervals describe different sources of variation; the headline values are seed averages of the five logged runs per model.
- The sparse and extended macro-MASE values are concentrated in a few series (section 5 above); they should be quoted together with the interpretation label.
- Everything here concerns the five baselines only. The drift-aware system has not been built or evaluated.
