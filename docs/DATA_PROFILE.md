# DATA_PROFILE — Profiling Report for Historical Product Demand.csv

Raw dataset: `data/raw/Historical Product Demand.csv`.
Profiling performed on raw data with:
- Rows with missing `Date` identified and separated.
- `Order_Demand` parenthesised values parsed as negative (`(100)` -> `-100.0`).
- Whitespace stripped from text fields.
- Series defined at `Product_Category × Warehouse` level (94 observed combinations).

---

## 1. Dataset Dimensions and Column Summary

* **Total Row Count:** 1,048,575
* **Columns and Non-Null Counts:**
  * `Product_Code`: 1,048,575 non-null (`str`)
  * `Warehouse`: 1,048,575 non-null (`str`)
  * `Product_Category`: 1,048,575 non-null (`str`)
  * `Date`: 1,037,336 non-null (`str`), 11,239 null (`NaN`)
  * `Order_Demand`: 1,048,575 non-null (`str`)
* **Distinct Entity Counts:**
  * `Product_Code`: 2,160
  * `Warehouse`: 4 (`Whse_J`: 764,447; `Whse_A`: 153,574; `Whse_S`: 88,200; `Whse_C`: 42,354)
  * `Product_Category`: 33 (`Category_001` through `Category_033`, contiguous)
  * `Product_Category × Warehouse` observed combinations: 94 (out of 132 theoretical)

---

## 2. Date Range and Annual Breakdown

* **Date Format:** `%Y/%m/%d` (100% of non-null dates parse without error)
* **Earliest Valid Date:** 2011-01-08
* **Latest Valid Date:** 2017-01-09
* **Calendar Span:** 2,194 days
* **Record Count by Year:**
  * `2011`: 640 records
  * `2012`: 203,635 records
  * `2013`: 218,298 records
  * `2014`: 216,404 records
  * `2015`: 209,661 records
  * `2016`: 188,645 records
  * `2017`: 53 records
  * *2012-01-01 through 2016-12-31 Subtotal:* 1,036,643 records (99.93% of valid-date records)
* **Series Survival in Window:** All 94 observed `Product_Category × Warehouse` series survive the 2012-01-01 through 2016-12-31 date window (100% survival rate; zero series dropped by date window filtering).

---

## 3. Missing Dates Per Series

* **Total Missing Date Records:** 11,239 (1.07% of dataset)
* **Warehouse Distribution of Missing Dates:** 11,239 of 11,239 (100.0%) occur in `Whse_A`.
* **Missing Date Representation:** Missing dates appear as empty strings or the literal string `"NA"`.
* **Net and Gross Demand Impact:** Dropping the 11,239 undated records removes only `+10,090` net signed demand against `11,159,390` gross absolute demand across `4,570` negative demand rows.
* **Complete List of Series with Missing Dates (7 of 94 series, verified independently):**

| Series | Total Raw Records | Missing-Date Records | Missing-Date Share | Net Signed Demand | Gross Abs Demand | Negative Rows |
|---|---:|---:|---:|---:|---:|---:|
| `Category_019 × Whse_A` | 73,390 | 10,833 | 14.76% | +10,000 | 11,048,348 | 4,370 |
| `Category_005 × Whse_A` | 1,563 | 44 | 2.82% | 0 | 6,800 | 22 |
| `Category_028 × Whse_A` | 11,448 | 290 | 2.53% | 0 | 94,758 | 144 |
| `Category_026 × Whse_A` | 3,377 | 32 | 0.95% | 0 | 1,124 | 16 |
| `Category_031 × Whse_A` | 1,327 | 12 | 0.90% | 0 | 270 | 6 |
| `Category_006 × Whse_A` | 3,945 | 25 | 0.63% | 0 | 8,000 | 12 |
| `Category_021 × Whse_A` | 13,589 | 3 | 0.02% | +90 | 90 | 0 |
| *Subtotal (7 series above)* | 108,639 | 11,239 | 10.35% | +10,090 | 11,159,390 | 4,570 |
| *All remaining 87 series* | 939,936 | 0 | 0.00% | 0 | 0 | 0 |
| **Total (all 94 series)** | **1,048,575** | **11,239** | **1.07%** | **+10,090** | **11,159,390** | **4,570** |

*Arithmetic:*
$$\text{Total raw records} = 1,048,575$$
$$\text{Sum of 7 affected series} = 73,390 + 1,563 + 11,448 + 3,377 + 1,327 + 3,945 + 13,589 = 108,639$$
$$\text{All remaining 87 series} = 1,048,575 - 108,639 = 939,936$$

---

## 4. Weekday Profile

Distribution of all 1,037,336 valid-date records across days of the week:

| Day of Week | Unique Calendar Dates | Record Count | Share of Records | Active (Series, Day) Pairs | Share of Pairs |
|---|---:|---:|---:|---:|---:|
| Monday | 270 | 199,826 | 19.26% | 13,472 | 19.19% |
| Tuesday | 270 | 217,320 | 20.95% | 13,880 | 19.77% |
| Wednesday | 268 | 205,423 | 19.80% | 13,684 | 19.49% |
| Thursday | 269 | 204,890 | 19.75% | 13,752 | 19.58% |
| Friday | 272 | 201,246 | 19.40% | 12,888 | 18.35% |
| Saturday | 129 | 1,608 | 0.16% | 292 | 0.42% |
| Sunday | 251 | 7,023 | 0.68% | 2,250 | 3.20% |
| **Mon–Fri Total** | 1,349 | 1,028,705 | **99.16%** | 67,676 | **96.38%** |
| **Sat–Sun Total** | 380 | 8,631 | **0.84%** | 2,542 | **3.62%** |

---

## 5. 40 Lowest-Activity Weekdays (2012–2016)

Total calendar weekdays (Monday through Friday) in 2012-01-01 through 2016-12-31: 1,305 days.
Sorted by active series count ascending, then total records ascending, then date:

| # | Date | Day of Week | Active Series Count (out of 94) | Total Records |
|---|:---:|:---:|---:|---:|
| 1 | 2016-01-01 | Friday | 0 | 0 |
| 2 | 2014-01-01 | Wednesday | 7 | 12 |
| 3 | 2016-12-30 | Friday | 8 | 32 |
| 4 | 2012-01-02 | Monday | 10 | 56 |
| 5 | 2015-01-01 | Thursday | 15 | 51 |
| 6 | 2016-12-29 | Thursday | 19 | 83 |
| 7 | 2013-01-01 | Tuesday | 19 | 131 |
| 8 | 2015-01-02 | Friday | 20 | 65 |
| 9 | 2013-01-04 | Friday | 22 | 109 |
| 10 | 2016-12-23 | Friday | 23 | 84 |
| 11 | 2014-12-31 | Wednesday | 23 | 88 |
| 12 | 2015-12-31 | Thursday | 23 | 94 |
| 13 | 2013-01-03 | Thursday | 23 | 119 |
| 14 | 2013-12-31 | Tuesday | 23 | 131 |
| 15 | 2016-02-11 | Thursday | 23 | 159 |
| 16 | 2014-01-03 | Friday | 24 | 118 |
| 17 | 2016-12-28 | Wednesday | 24 | 434 |
| 18 | 2016-03-28 | Monday | 24 | 588 |
| 19 | 2012-12-24 | Monday | 25 | 80 |
| 20 | 2016-05-05 | Thursday | 25 | 182 |
| 21 | 2013-12-27 | Friday | 25 | 210 |
| 22 | 2012-12-31 | Monday | 26 | 80 |
| 23 | 2015-12-23 | Wednesday | 26 | 132 |
| 24 | 2016-04-29 | Friday | 26 | 165 |
| 25 | 2016-12-27 | Tuesday | 26 | 471 |
| 26 | 2012-12-28 | Friday | 27 | 105 |
| 27 | 2015-12-30 | Wednesday | 27 | 111 |
| 28 | 2016-05-03 | Tuesday | 27 | 135 |
| 29 | 2014-12-29 | Monday | 27 | 136 |
| 30 | 2015-12-25 | Friday | 27 | 521 |
| 31 | 2012-01-26 | Thursday | 27 | 585 |
| 32 | 2013-12-30 | Monday | 28 | 131 |
| 33 | 2016-05-04 | Wednesday | 28 | 174 |
| 34 | 2013-12-23 | Monday | 28 | 190 |
| 35 | 2015-12-29 | Tuesday | 29 | 132 |
| 36 | 2015-04-03 | Friday | 29 | 718 |
| 37 | 2016-09-22 | Thursday | 30 | 164 |
| 38 | 2012-01-04 | Wednesday | 30 | 175 |
| 39 | 2016-02-09 | Tuesday | 30 | 789 |
| 40 | 2014-12-30 | Tuesday | 31 | 118 |

---

## 6. Net Negative Demand Days (2012–2016 Aggregation)

Aggregation level: `Product_Category × Warehouse × Date` (sum of signed `Order_Demand`):
* **Total Series-Day Aggregates:** 69,915
* **Series-Days with Net Demand < 0:** 496 (0.709% of all series-days)
* **Distinct Dates with at least one Negative Series:** 338
* **Negative Series-Days by Warehouse:**
  * `Whse_A`: 284
  * `Whse_S`: 90
  * `Whse_J`: 86
  * `Whse_C`: 36

### 10 Worst Series by Negative Net Demand Day Count
| # | Series | Negative Days Count | Minimum Daily Net Demand | Total Negative Demand Sum |
|---|---|---:|---:|---:|
| 1 | `Category_009 × Whse_A` | 41 | -8,027.0 | -37,660.0 |
| 2 | `Category_015 × Whse_A` | 28 | -286.0 | -1,398.0 |
| 3 | `Category_024 × Whse_A` | 24 | -1,211.0 | -2,880.0 |
| 4 | `Category_013 × Whse_A` | 22 | -530.0 | -2,184.0 |
| 5 | `Category_022 × Whse_A` | 18 | -883.0 | -2,555.0 |
| 6 | `Category_021 × Whse_A` | 17 | -8,323.0 | -18,481.0 |
| 7 | `Category_010 × Whse_A` | 16 | -434.0 | -624.0 |
| 8 | `Category_029 × Whse_A` | 14 | -310.0 | -806.0 |
| 9 | `Category_028 × Whse_A` | 14 | -107,497.0 | -397,742.0 |
| 10 | `Category_011 × Whse_A` | 13 | -215.0 | -386.0 |

---

## 7. Series Active-Day Survivor Thresholds (2012–2016)

Total series count: 94. Measured on calendar days in 2012–2016.
Counts represent calendar days with at least one record (weekends and zero-demand rows included), measured before decision D-010 redefines "active" as business days with net demand > 0.

| Active-Day Threshold | Surviving Series Count | Share of 94 Series |
|---|---:|---:|
| $\ge 60$ active days | 85 | 90.4% |
| $\ge 300$ active days | 70 | 74.5% |
| $\ge 500$ active days | 64 | 68.1% |
| $\ge 900$ active days | 43 | 45.7% |
| $\ge 1000$ active days | 36 | 38.3% |

*Note (2026-11-10, M1 Slice 2):* When aggregated to the business-day axis with weekend roll-forward (D-003) and applying D-010's operational definition of active business days ($\text{demand\_net} > 0$), the tier counts shift from the preliminary 43/21/30 to:
- **Core ($\ge 900$ active business days):** 41 series (43.6%)
- **Extended ($500\text{--}899$ active business days):** 22 series (23.4%)
- **Sparse ($< 500$ active business days):** 31 series (33.0%)
- **Total:** 94 series (100.0%)

*Why the preliminary counts differed:* The preliminary 43/21/30 was measured on raw calendar days with at least one record (any demand). Three boundary series shifted:
1. `Category_030 × Whse_J`: had 900 calendar days with records; 1 business day has net demand $\le 0$, leaving 899 active business days. Moves from Core ($\ge 900$) to Extended ($899$).
2. `Category_032 × Whse_S`: had 926 calendar days; weekend collapse reduces calendar days to 882 business days, and 6 days have non-positive demand, leaving 876 active business days. Moves from Core ($\ge 900$) to Extended ($876$).
   *(Core drops by 2: 43 - 2 = 41)*
3. `Category_022 × Whse_A`: had 504 calendar days; weekend collapse leaves 498 business days, and 19 days have non-positive demand (18 negative return days + 1 zero day), leaving 479 active business days. Moves from Extended ($500\text{--}899$) to Sparse ($< 500$).
   *(Extended receives 2 from core and loses 1 to sparse: 21 + 2 - 1 = 22; Sparse gains 1: 30 + 1 = 31)*

Thresholds remain fixed at $\ge 900$ and $500\text{--}899$ per D-010.

---

## 8. Late-Start and Early-End Series

### Series Starting After 2012-06-30 (14 Series)
| Series | First Recorded Date | Last Recorded Date | Total Active Days |
|---|:---:|:---:|---:|
| `Category_010 × Whse_J` | 2012-08-21 | 2016-12-20 | 126 |
| `Category_012 × Whse_A` | 2012-11-27 | 2016-12-14 | 180 |
| `Category_014 × Whse_S` | 2013-01-31 | 2016-12-23 | 25 |
| `Category_002 × Whse_S` | 2013-03-15 | 2015-12-28 | 70 |
| `Category_020 × Whse_C` | 2013-05-15 | 2016-11-28 | 35 |
| `Category_001 × Whse_A` | 2013-06-06 | 2016-12-14 | 97 |
| `Category_012 × Whse_J` | 2013-11-26 | 2016-12-22 | 149 |
| `Category_012 × Whse_S` | 2014-01-08 | 2017-01-02 | 166 |
| `Category_027 × Whse_A` | 2014-02-28 | 2016-12-20 | 22 |
| `Category_012 × Whse_C` | 2014-03-20 | 2016-12-12 | 131 |
| `Category_017 × Whse_S` | 2014-08-22 | 2016-12-23 | 17 |
| `Category_008 × Whse_C` | 2015-01-13 | 2016-12-05 | 16 |
| `Category_016 × Whse_S` | 2015-02-01 | 2016-05-23 | 14 |
| `Category_016 × Whse_A` | 2016-05-11 | 2016-12-08 | 18 |

### Series Ending Before 2016-06-30 (5 Series)
| Series | First Recorded Date | Last Recorded Date | Total Active Days |
|---|:---:|:---:|---:|
| `Category_025 × Whse_S` | 2012-02-08 | 2015-09-28 | 32 |
| `Category_002 × Whse_S` | 2013-03-15 | 2015-12-28 | 70 |
| `Category_004 × Whse_S` | 2011-12-01 | 2015-12-29 | 229 |
| `Category_010 × Whse_S` | 2012-05-30 | 2015-12-31 | 13 |
| `Category_016 × Whse_S` | 2015-02-01 | 2016-05-23 | 14 |

---

## 9. Duplicate Records and Demand Values

* **Exact 5-Column Duplicates (`Product_Code`, `Warehouse`, `Product_Category`, `Date`, `Order_Demand`):**
  * Non-first duplicate occurrences: 122,423 rows (11.68% of raw data).
  * Total rows involved in duplicate sets: 206,944 rows (19.74% of raw data).
* **Duplicates with `Order_Demand == 0`:**
  * Non-first duplicate rows with 0 demand: 9,035 / 122,423 (7.38%).
  * All duplicate rows with 0 demand: 12,931 / 206,944 (6.25%).
* **Most Frequent Quantities in Non-First Duplicates:**
  * `1,000`: 18,973 (15.50%)
  * `100`: 13,790 (11.26%)
  * `1`: 11,876 (9.70%)
  * `10,000`: 11,428 (9.33%)
  * `0`: 9,035 (7.38%)
  * `5,000`: 7,611 (6.22%)
  * `2,000`: 5,947 (4.86%)
  * `500`: 5,264 (4.30%)
  * `200`: 4,715 (3.85%)
  * `300`: 3,096 (2.53%)
* **Demand Percentiles in Non-First Duplicates:**
  * Minimum: -10,000
  * 5th percentile: 0
  * 25th percentile: 10
  * 50th percentile (median): 400
  * 75th percentile: 2,000
  * 95th percentile: 10,000
  * 99th percentile: 40,000
  * Maximum: 700,000

---

## 10. File Sort Order

* **Chronological Sorting:** Not sorted by date (`is_monotonic_increasing == False`).
* **Negative Step Transitions in Date:** 130,295 out of 1,037,335 consecutive row transitions (12.56%).
* **Physical Layout:** Grouped primarily by `Product_Code` and `Warehouse`, with local chronological sequences per group.

---

## 11. Full 94-Series Activity Table

Global dataset date range: 2011-01-08 to 2017-01-09 (2,194 calendar days).
Sorted by active days descending:

| # | Combination | Total Records | Active Days | Series Date Span | Longest Gap (Days) | In-Span Inactive % | Global Inactive % (2,194 d) |
|---|---|---:|---:|:---:|---:|---:|---:|
| 1 | `Category_019` × `Whse_A` | 62,557 | 1,452 | 2011-12-07 to 2016-12-30 | 8 | 21.6% | 33.8% |
| 2 | `Category_019` × `Whse_S` | 21,564 | 1,431 | 2011-06-24 to 2016-12-30 | 172 | 29.1% | 34.8% |
| 3 | `Category_028` × `Whse_A` | 11,158 | 1,377 | 2011-11-18 to 2016-12-23 | 12 | 26.1% | 37.2% |
| 4 | `Category_021` × `Whse_A` | 13,586 | 1,340 | 2011-11-28 to 2016-12-23 | 14 | 27.7% | 38.9% |
| 5 | `Category_007` × `Whse_A` | 15,058 | 1,339 | 2011-11-04 to 2016-12-30 | 39 | 28.9% | 39.0% |
| 6 | `Category_019` × `Whse_J` | 369,078 | 1,320 | 2011-12-15 to 2017-01-06 | 10 | 28.6% | 39.8% |
| 7 | `Category_019` × `Whse_C` | 17,067 | 1,296 | 2011-09-02 to 2017-01-09 | 59 | 33.8% | 40.9% |
| 8 | `Category_024` × `Whse_A` | 6,694 | 1,281 | 2011-12-05 to 2016-12-23 | 19 | 30.6% | 41.6% |
| 9 | `Category_005` × `Whse_J` | 91,215 | 1,276 | 2011-12-15 to 2017-01-06 | 11 | 31.0% | 41.8% |
| 10 | `Category_001` × `Whse_J` | 93,013 | 1,273 | 2011-12-13 to 2017-01-06 | 10 | 31.3% | 42.0% |
| 11 | `Category_005` × `Whse_S` | 5,117 | 1,267 | 2011-12-16 to 2016-12-30 | 8 | 31.2% | 42.3% |
| 12 | `Category_007` × `Whse_J` | 55,192 | 1,265 | 2011-11-22 to 2017-01-05 | 13 | 32.4% | 42.3% |
| 13 | `Category_021` × `Whse_J` | 31,501 | 1,255 | 2011-12-13 to 2017-01-05 | 11 | 32.2% | 42.8% |
| 14 | `Category_006` × `Whse_J` | 27,533 | 1,253 | 2011-12-07 to 2017-01-05 | 10 | 32.5% | 42.9% |
| 15 | `Category_030` × `Whse_S` | 8,548 | 1,235 | 2011-12-06 to 2016-12-30 | 17 | 33.3% | 43.7% |
| 16 | `Category_011` × `Whse_J` | 21,094 | 1,233 | 2011-12-20 to 2017-01-06 | 11 | 33.2% | 43.8% |
| 17 | `Category_024` × `Whse_J` | 7,536 | 1,233 | 2011-12-15 to 2016-12-28 | 12 | 33.0% | 43.8% |
| 18 | `Category_015` × `Whse_J` | 10,250 | 1,229 | 2011-12-05 to 2016-12-28 | 18 | 33.6% | 44.0% |
| 19 | `Category_028` × `Whse_J` | 18,009 | 1,226 | 2011-12-21 to 2017-01-04 | 11 | 33.4% | 44.1% |
| 20 | `Category_006` × `Whse_A` | 3,920 | 1,217 | 2011-01-08 to 2016-12-22 | 314 | 44.1% | 44.5% |
| 21 | `Category_026` × `Whse_J` | 10,834 | 1,213 | 2011-12-07 to 2017-01-06 | 12 | 34.7% | 44.7% |
| 22 | `Category_009` × `Whse_A` | 7,480 | 1,187 | 2011-12-06 to 2016-12-22 | 13 | 35.6% | 45.9% |
| 23 | `Category_015` × `Whse_A` | 5,688 | 1,173 | 2011-12-14 to 2016-12-23 | 14 | 36.1% | 46.5% |
| 24 | `Category_026` × `Whse_A` | 3,345 | 1,164 | 2012-01-03 to 2016-12-22 | 14 | 35.9% | 46.9% |
| 25 | `Category_007` × `Whse_S` | 6,218 | 1,153 | 2011-10-20 to 2016-12-15 | 68 | 38.8% | 47.4% |
| 26 | `Category_021` × `Whse_S` | 5,380 | 1,139 | 2011-11-18 to 2016-12-30 | 21 | 39.1% | 48.1% |
| 27 | `Category_009` × `Whse_S` | 6,547 | 1,106 | 2011-11-18 to 2016-12-26 | 24 | 40.7% | 49.6% |
| 28 | `Category_009` × `Whse_J` | 5,123 | 1,100 | 2011-12-16 to 2016-12-27 | 21 | 40.2% | 49.9% |
| 29 | `Category_007` × `Whse_C` | 5,934 | 1,091 | 2011-11-29 to 2017-01-09 | 12 | 41.6% | 50.3% |
| 30 | `Category_005` × `Whse_C` | 3,776 | 1,082 | 2011-12-20 to 2016-12-27 | 10 | 41.0% | 50.7% |
| 31 | `Category_006` × `Whse_S` | 3,152 | 1,081 | 2011-12-23 to 2016-12-29 | 14 | 41.1% | 50.7% |
| 32 | `Category_032` × `Whse_J` | 5,874 | 1,061 | 2012-01-04 to 2016-12-28 | 11 | 41.7% | 51.6% |
| 33 | `Category_024` × `Whse_S` | 4,299 | 1,056 | 2011-12-12 to 2016-12-27 | 35 | 42.7% | 51.9% |
| 34 | `Category_023` × `Whse_J` | 3,484 | 1,019 | 2011-12-26 to 2016-12-28 | 12 | 44.3% | 53.6% |
| 35 | `Category_001` × `Whse_S` | 2,470 | 1,014 | 2011-12-26 to 2016-12-30 | 12 | 44.7% | 53.8% |
| 36 | `Category_018` × `Whse_A` | 2,633 | 1,002 | 2012-01-04 to 2016-12-23 | 17 | 44.8% | 54.3% |
| 37 | `Category_015` × `Whse_S` | 4,123 | 994 | 2012-01-03 to 2016-12-29 | 23 | 45.5% | 54.7% |
| 38 | `Category_003` × `Whse_A` | 1,941 | 954 | 2011-05-31 to 2016-12-22 | 218 | 53.1% | 56.5% |
| 39 | `Category_033` × `Whse_J` | 1,849 | 946 | 2012-01-05 to 2016-12-26 | 11 | 48.0% | 56.9% |
| 40 | `Category_032` × `Whse_S` | 3,220 | 929 | 2011-12-26 to 2016-12-28 | 27 | 49.2% | 57.7% |
| 41 | `Category_013` × `Whse_J` | 2,333 | 912 | 2012-01-05 to 2016-12-26 | 12 | 49.8% | 58.4% |
| 42 | `Category_001` × `Whse_C` | 2,177 | 911 | 2011-09-27 to 2016-12-29 | 77 | 52.6% | 58.5% |
| 43 | `Category_024` × `Whse_C` | 2,356 | 900 | 2011-12-06 to 2016-12-23 | 14 | 51.2% | 59.0% |
| 44 | `Category_030` × `Whse_J` | 2,175 | 900 | 2012-01-05 to 2016-12-29 | 12 | 50.6% | 59.0% |
| 45 | `Category_022` × `Whse_S` | 5,900 | 887 | 2011-12-27 to 2016-12-27 | 15 | 51.5% | 59.6% |
| 46 | `Category_030` × `Whse_C` | 2,274 | 872 | 2011-12-20 to 2016-12-21 | 12 | 52.3% | 60.3% |
| 47 | `Category_015` × `Whse_C` | 2,893 | 862 | 2011-12-12 to 2017-01-09 | 15 | 53.6% | 60.7% |
| 48 | `Category_018` × `Whse_J` | 1,932 | 834 | 2011-12-28 to 2016-12-26 | 13 | 54.3% | 62.0% |
| 49 | `Category_020` × `Whse_S` | 3,442 | 809 | 2011-12-14 to 2017-01-03 | 84 | 56.2% | 63.1% |
| 50 | `Category_003` × `Whse_J` | 1,399 | 774 | 2012-01-23 to 2016-12-27 | 43 | 57.0% | 64.7% |
| 51 | `Category_021` × `Whse_C` | 1,541 | 759 | 2011-12-26 to 2016-12-26 | 14 | 58.5% | 65.4% |
| 52 | `Category_028` × `Whse_S` | 1,845 | 750 | 2011-12-06 to 2016-12-22 | 28 | 59.3% | 65.8% |
| 53 | `Category_005` × `Whse_A` | 1,519 | 740 | 2012-01-03 to 2016-12-16 | 21 | 59.1% | 66.3% |
| 54 | `Category_031` × `Whse_A` | 1,315 | 695 | 2012-01-03 to 2016-12-14 | 19 | 61.6% | 68.3% |
| 55 | `Category_013` × `Whse_A` | 1,118 | 685 | 2011-12-14 to 2016-12-21 | 20 | 62.7% | 68.8% |
| 56 | `Category_023` × `Whse_C` | 1,999 | 648 | 2011-09-30 to 2016-12-19 | 84 | 66.0% | 70.5% |
| 57 | `Category_008` × `Whse_J` | 1,373 | 621 | 2012-01-05 to 2016-12-28 | 21 | 65.9% | 71.7% |
| 58 | `Category_011` × `Whse_S` | 944 | 611 | 2011-10-20 to 2016-12-28 | 74 | 67.8% | 72.2% |
| 59 | `Category_031` × `Whse_J` | 953 | 601 | 2012-01-06 to 2016-12-22 | 16 | 66.9% | 72.6% |
| 60 | `Category_023` × `Whse_S` | 2,076 | 593 | 2011-12-06 to 2016-12-29 | 30 | 68.0% | 73.0% |
| 61 | `Category_011` × `Whse_A` | 799 | 572 | 2012-01-03 to 2016-12-16 | 19 | 68.4% | 73.9% |
| 62 | `Category_003` × `Whse_S` | 849 | 566 | 2011-12-08 to 2016-12-20 | 122 | 69.2% | 74.2% |
| 63 | `Category_006` × `Whse_C` | 947 | 545 | 2011-12-06 to 2017-01-04 | 21 | 70.7% | 75.2% |
| 64 | `Category_022` × `Whse_A` | 979 | 504 | 2012-01-03 to 2016-12-15 | 29 | 72.1% | 77.0% |
| 65 | `Category_010` × `Whse_A` | 737 | 467 | 2012-01-04 to 2016-12-12 | 27 | 74.1% | 78.7% |
| 66 | `Category_009` × `Whse_C` | 588 | 453 | 2011-12-26 to 2016-12-28 | 26 | 75.2% | 79.4% |
| 67 | `Category_018` × `Whse_S` | 674 | 441 | 2011-12-09 to 2016-12-25 | 57 | 76.1% | 79.9% |
| 68 | `Category_022` × `Whse_J` | 1,778 | 427 | 2011-12-28 to 2016-12-22 | 27 | 76.6% | 80.5% |
| 69 | `Category_026` × `Whse_S` | 592 | 388 | 2012-01-04 to 2016-12-22 | 42 | 78.6% | 82.3% |
| 70 | `Category_029` × `Whse_A` | 671 | 336 | 2012-01-20 to 2016-12-23 | 30 | 81.3% | 84.7% |
| 71 | `Category_023` × `Whse_A` | 340 | 282 | 2011-12-15 to 2016-12-22 | 35 | 84.6% | 87.1% |
| 72 | `Category_017` × `Whse_J` | 351 | 267 | 2012-01-05 to 2016-12-19 | 55 | 85.3% | 87.8% |
| 73 | `Category_011` × `Whse_C` | 371 | 256 | 2011-12-13 to 2016-12-29 | 36 | 86.1% | 88.3% |
| 74 | `Category_004` × `Whse_S` | 329 | 229 | 2011-12-01 to 2015-12-29 | 41 | 84.6% | 89.6% |
| 75 | `Category_013` × `Whse_S` | 292 | 222 | 2012-01-23 to 2016-07-11 | 175 | 86.4% | 89.9% |
| 76 | `Category_017` × `Whse_A` | 245 | 209 | 2012-01-24 to 2016-12-22 | 43 | 88.4% | 90.5% |
| 77 | `Category_032` × `Whse_C` | 202 | 184 | 2011-12-12 to 2016-12-09 | 71 | 89.9% | 91.6% |
| 78 | `Category_012` × `Whse_A` | 213 | 180 | 2012-11-27 to 2016-12-14 | 51 | 87.8% | 91.8% |
| 79 | `Category_012` × `Whse_S` | 407 | 166 | 2014-01-08 to 2017-01-02 | 52 | 84.8% | 92.4% |
| 80 | `Category_012` × `Whse_J` | 365 | 149 | 2013-11-26 to 2016-12-22 | 308 | 86.7% | 93.2% |
| 81 | `Category_008` × `Whse_A` | 168 | 133 | 2012-05-30 to 2016-12-05 | 188 | 91.9% | 93.9% |
| 82 | `Category_012` × `Whse_C` | 162 | 131 | 2014-03-20 to 2016-12-12 | 57 | 86.9% | 94.0% |
| 83 | `Category_010` × `Whse_J` | 203 | 126 | 2012-08-21 to 2016-12-20 | 74 | 92.0% | 94.3% |
| 84 | `Category_001` × `Whse_A` | 127 | 97 | 2013-06-06 to 2016-12-14 | 167 | 92.5% | 95.6% |
| 85 | `Category_002` × `Whse_S` | 77 | 70 | 2013-03-15 to 2015-12-28 | 90 | 93.1% | 96.8% |
| 86 | `Category_020` × `Whse_C` | 48 | 35 | 2013-05-15 to 2016-11-28 | 318 | 97.3% | 98.4% |
| 87 | `Category_025` × `Whse_S` | 35 | 32 | 2012-02-08 to 2015-09-28 | 207 | 97.6% | 98.5% |
| 88 | `Category_014` × `Whse_S` | 26 | 25 | 2013-01-31 to 2016-12-23 | 287 | 98.2% | 98.9% |
| 89 | `Category_027` × `Whse_A` | 26 | 22 | 2014-02-28 to 2016-12-20 | 453 | 97.9% | 99.0% |
| 90 | `Category_016` × `Whse_A` | 18 | 18 | 2016-05-11 to 2016-12-08 | 75 | 91.5% | 99.2% |
| 91 | `Category_017` × `Whse_S` | 19 | 17 | 2014-08-22 to 2016-12-23 | 154 | 98.0% | 99.2% |
| 92 | `Category_008` × `Whse_C` | 19 | 16 | 2015-01-13 to 2016-12-05 | 134 | 97.7% | 99.3% |
| 93 | `Category_016` × `Whse_S` | 19 | 14 | 2015-02-01 to 2016-05-23 | 128 | 97.1% | 99.4% |
| 94 | `Category_010` × `Whse_S` | 36 | 13 | 2012-05-30 to 2015-12-31 | 1199 | 99.0% | 99.4% |
