# SPEC_ISSUES — inconsistencies found in project_specification_v7.md and how we resolve them

Agents: follow the "Resolution" column. Humans: confirm and, if you agree, fix the spec text.

| # | Where | Issue | Resolution used in code |
|---|---|---|---|
| 1 | Sec 0 intro | Says "Three review rounds" but the changelog covers seven | Cosmetic; fix the sentence |
| 2 | Objective 4 vs Sec 8 | Objective 4 still lists MAPE and sMAPE; Sec 8 drops sMAPE for WAPE/MASE. Plain MAPE has the same near-zero instability | Use MAE, RMSE, WAPE, MASE only. Add MAPE only if a supervisor asks, with a zero-handling note |
| 3 | Objective 4 vs Sec 11 | Objective 4 lists five comparators (4 baselines + per-series variant). The timeline only schedules "3 of 4 core" in phase 3 and "4th baseline" in phase 7; the per-series variant is never scheduled | Scheduled as M8 in BUILD_PLAN.md |
| 4 | Objective 2 vs 4 | K-S is described as a secondary signal in Obj. 2 but a stretch goal in Obj. 4 | Treat as stretch (T2). Page-Hinkley decision still made at end of M5 |
| 5 | Sec 6 | Subsection order is 6.3, 6.3.1, 6.3.2, 6.5, 6.4 | Cosmetic; reorder |
| 6 | Sec 11 | Phase 5 (weeks 14-17) packs EWC, per-sample Fisher, replay scoping, cooldown, severity override, async retrain, validation gate, lock + queue in four weeks | Split across M7, M9, M11 with a walking skeleton (M6) built first. This is the main schedule risk |
| 7 | Sec 11 | Dashboard is only 2 weeks and the report 2 weeks | Start report skeleton at M6; dashboard scope stays "periodic refresh" |
| 8 | Sec 6.3 | Lambda heuristic says "inversely proportional to residual magnitude" but the spec never gives the exact formula, clip range, or minimum-history length | Decide in M7 and log in DECISIONS.md: lambda = clip(lambda0 / (1 + z), lmin, lmax) is a reasonable first choice; z from frozen pre-trigger std |
| 9 | Sec 5 | Dataset size/series count is not stated. The Kaggle set has a small number of warehouses and ~30 product categories, so the number of Category x Warehouse series is on the order of 100, not "thousands" | Measure in M1 and report. "Thousands of SKUs" in Sec 2 refers to Product_Code, not series |
| 10 | Sec 6.1 | Quarterly reference refresh needs enough history per series; early series may not have a full year to estimate yearly seasonality | Define a minimum-history rule in M5; fall back to day-of-week-only reference for short series |
| 11 | Sec 7 vs 6.5 | The async hot-swap with a throttled simulator is demo-only; the benchmark uses logical time. Easy to implement the async path first and accidentally benchmark through it | Benchmark harness must call the retrainer synchronously in logical time (M6/M10). Async manager is M11 |
| 12 | Sec 8 | Retention is defined on non-drifted series, but with ~100 series and natural drift possibly widespread, the retention set may be small | Report retention-set size per retrain; the validation fallback (Sec 7) covers the small-pool case |
| 13 | Sec 5.2, 6.1 | The spec says "daily" but the data is weekday-only (weekends account for only 0.84% of records) | Business-day axis (Mon–Fri, 1,305 days in 2012–2016). Weekend records rolled into next business day; inactive business days zero-filled (D-003). Cooldown "days" means business days |
| 14 | Config / Sec 5.2 | The config placeholder `min_nonzero_days` is replaced by the tier thresholds | Use fixed tiers: core (>=900 active days, 41 series), extended (500–899, 22 series), sparse (<500, 31 series) per D-010 note (2026-11-10). Drift evaluation runs on core; all 94 kept in data (D-010) |
| 15 | Sec 6.1 | `country_calendars` is unverified; Kaggle dataset provides no warehouse country metadata | Do not guess warehouse countries. Candidate holiday/closure dates flagged from weekday activity minimums (D-003, DATA_PROFILE.md); holiday regressor mapping to be verified before M5 |
| 16 | Sec 4, 5, 7, 8 | Forecast horizon is unstated anywhere in the spec (searches for "horizon", "1-step", "step ahead" found no sentence stating the forecasting horizon) | Propose assumption: h = 1 business day (predict next business day daily demand t+1 at end of tick t; D-015, pending team confirmation) |
| 17 | Sec 6.5 vs D-003/D-014 | Sec 6.5 says "Each historical record advances the simulated clock by its actual timestamp delta", but records are aggregated to business-day granularity under D-003 | Clock advances by one tick per business day (t in 0..1304) along the business-day axis (D-014) |

Add new rows as you find them. Never silently "fix" the spec in code; record the decision here.
