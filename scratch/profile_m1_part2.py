import re
from pathlib import Path
import pandas as pd
import numpy as np

csv_path = Path("data/raw/Historical Product Demand.csv")
df_raw = pd.read_csv(csv_path, dtype=str)

# Clean fields
df = df_raw.copy()
df["Product_Category"] = df["Product_Category"].astype(str).str.strip()
df["Warehouse"] = df["Warehouse"].astype(str).str.strip()
df["Product_Code"] = df["Product_Code"].astype(str).str.strip()
df["Series"] = df["Product_Category"] + " x " + df["Warehouse"]

# Parse demand
def parse_demand(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        try:
            return -float(inner)
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan

df["Signed_Demand"] = df["Order_Demand"].apply(parse_demand)

# Missing Date rows analysis before dropping
print("=== MISSING DATE ANALYSIS (FOR TASK 3) ===")
missing_date_mask = df["Date"].isna() | (df["Date"].astype(str).str.strip() == "")
print(f"Total rows with missing Date: {missing_date_mask.sum()}")

series_missing_date = df[missing_date_mask].groupby("Series").size()
series_total_rows = df.groupby("Series").size()

missing_date_df = pd.DataFrame({
    "Total_Rows": series_total_rows,
    "Missing_Date_Rows": series_missing_date
}).fillna(0)
missing_date_df["Missing_Date_Rows"] = missing_date_df["Missing_Date_Rows"].astype(int)
missing_date_df["Missing_Date_Share"] = missing_date_df["Missing_Date_Rows"] / missing_date_df["Total_Rows"]
missing_date_df = missing_date_df.sort_values(by="Missing_Date_Share", ascending=False)

print("\nTop 10 series by share of missing-Date rows:")
print(missing_date_df.head(10).to_string())

# Now drop missing date rows
df_valid = df[~missing_date_mask].copy()
df_valid["Parsed_Date"] = pd.to_datetime(df_valid["Date"], format="%Y/%m/%d", errors="coerce")

# Drop any parse failures if any (should be 0)
df_valid = df_valid[df_valid["Parsed_Date"].notna()].copy()
df_valid["DayOfWeek"] = df_valid["Parsed_Date"].dt.dayofweek
df_valid["DayName"] = df_valid["Parsed_Date"].dt.day_name()

print("\n=== TASK 1: WEEKDAY PROFILE ===")
# Share of records and of distinct active (series, day) pairs by day of week
total_valid_records = len(df_valid)
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

rec_by_dow = df_valid.groupby("DayName").size().reindex(weekday_order)
rec_share_dow = rec_by_dow / total_valid_records

# Distinct active (series, day) pairs: unique (Series, Parsed_Date)
series_day_pairs = df_valid.drop_duplicates(subset=["Series", "Parsed_Date"])
total_pairs = len(series_day_pairs)

pairs_by_dow = series_day_pairs.groupby("DayName").size().reindex(weekday_order)
pairs_share_dow = pairs_by_dow / total_pairs

# Also distinct calendar dates per day of week
dates_by_dow = df_valid.drop_duplicates(subset=["Parsed_Date"]).groupby("DayName").size().reindex(weekday_order)

t1_df = pd.DataFrame({
    "Day": weekday_order,
    "Calendar_Dates": dates_by_dow.values,
    "Record_Count": rec_by_dow.values,
    "Record_Share_%": (rec_share_dow.values * 100).round(2),
    "Series_Day_Pairs": pairs_by_dow.values,
    "Series_Day_Pairs_Share_%": (pairs_share_dow.values * 100).round(2)
})
print(t1_df.to_string(index=False))

print("\n=== TASK 2: 40 DATES WITH FEWEST ACTIVE SERIES ON WEEKDAYS (2012-2016) ===")
# Filter to 2012-01-01 to 2016-12-31
mask_2012_2016 = (df_valid["Parsed_Date"] >= "2012-01-01") & (df_valid["Parsed_Date"] <= "2016-12-31")
df_5yr = df_valid[mask_2012_2016].copy()

# Generate all calendar weekdays in 2012-2016
all_weekdays = pd.date_range(start="2012-01-01", end="2016-12-31", freq="B")  # business days (Mon-Fri)
print(f"Total calendar weekdays (Mon-Fri) in 2012-2016: {len(all_weekdays)}")

# Count active series per date in df_5yr
active_series_per_date = df_5yr.groupby("Parsed_Date")["Series"].nunique()
records_per_date = df_5yr.groupby("Parsed_Date").size()

weekday_activity = pd.DataFrame(index=all_weekdays)
weekday_activity["Active_Series"] = active_series_per_date.reindex(all_weekdays).fillna(0).astype(int)
weekday_activity["Total_Records"] = records_per_date.reindex(all_weekdays).fillna(0).astype(int)
weekday_activity["DayName"] = weekday_activity.index.day_name()
weekday_activity["Date_Str"] = weekday_activity.index.strftime("%Y-%m-%d")

# Sort by Active_Series ascending, then Date ascending
fewest_40 = weekday_activity.sort_values(by=["Active_Series", "Total_Records", "Date_Str"]).head(40)
print(fewest_40[["Date_Str", "DayName", "Active_Series", "Total_Records"]].to_string(index=False))

print("\n=== TASK 3: NET DEMAND < 0 (2012-2016) ===")
# Aggregate to Category x Warehouse x day as SUM of signed Order_Demand
daily_agg = df_5yr.groupby(["Product_Category", "Warehouse", "Parsed_Date"])["Signed_Demand"].agg(["sum", "count"]).reset_index()
daily_agg.rename(columns={"sum": "Net_Demand", "count": "Record_Count"}, inplace=True)
daily_agg["Series"] = daily_agg["Product_Category"] + " x " + daily_agg["Warehouse"]

total_agg_days = len(daily_agg)
neg_days = daily_agg[daily_agg["Net_Demand"] < 0]
print(f"Total series-day aggregates in 2012-2016: {total_agg_days}")
print(f"Total series-days with net demand < 0: {len(neg_days)} ({len(neg_days)/total_agg_days*100:.3f}%)")
print(f"Distinct calendar dates with at least one negative series: {neg_days['Parsed_Date'].nunique()}")

# 10 worst series by count of negative days
neg_by_series = neg_days.groupby("Series").agg(
    Neg_Day_Count=("Net_Demand", "count"),
    Min_Daily_Net_Demand=("Net_Demand", "min"),
    Total_Negative_Demand_Sum=("Net_Demand", "sum")
).sort_values(by="Neg_Day_Count", ascending=False)

print("\n10 worst series by negative day count:")
print(neg_by_series.head(10).to_string())

print("\n=== TASK 4: SURVIVAL THRESHOLDS & ONBOARDING/DISCONTINUATION (2012-2016) ===")
# Active days in 2012-2016 per series
series_active_days_5yr = df_5yr.groupby("Series")["Parsed_Date"].nunique()
# All 94 series
all_94_series = sorted(df["Series"].unique())
series_5yr_df = pd.DataFrame(index=all_94_series)
series_5yr_df["Active_Days_5yr"] = series_active_days_5yr.reindex(all_94_series).fillna(0).astype(int)

# Total 94 series
print(f"Total series count: {len(all_94_series)}")
for thresh in [60, 300, 500, 900, 1000]:
    surviving = (series_5yr_df["Active_Days_5yr"] >= thresh).sum()
    print(f"Threshold >= {thresh:4d} active days: {surviving} series survive ({surviving/94*100:.1f}%)")

# Series min and max date across whole dataset (df_valid)
series_spans = df_valid.groupby("Series")["Parsed_Date"].agg(["min", "max", "nunique"])
series_spans.rename(columns={"nunique": "Total_Active_Days"}, inplace=True)

start_late = series_spans[series_spans["min"] > "2012-06-30"].sort_values(by="min")
end_early = series_spans[series_spans["max"] < "2016-06-30"].sort_values(by="max")

print(f"\nSeries starting after 2012-06-30 (late start): {len(start_late)}")
for s, r in start_late.iterrows():
    print(f"  {s}: start={r['min'].strftime('%Y-%m-%d')}, end={r['max'].strftime('%Y-%m-%d')}, active_days={r['Total_Active_Days']}")

print(f"\nSeries ending before 2016-06-30 (early discontinuation): {len(end_early)}")
for s, r in end_early.iterrows():
    print(f"  {s}: start={r['min'].strftime('%Y-%m-%d')}, end={r['max'].strftime('%Y-%m-%d')}, active_days={r['Total_Active_Days']}")

print("\n=== TASK 5: EXACT-DUPLICATE ROWS & FILE SORT ORDER ===")
# Exact duplicate rows across all 5 raw columns
# Check duplicate rows: keep=False marks all occurrences of duplicates
# keep='first' marks 2nd, 3rd, ... occurrences
dup_all_occurrences = df_raw.duplicated(keep=False)
dup_non_first = df_raw.duplicated(keep="first")

print(f"Total duplicate rows (non-first): {dup_non_first.sum()}")
print(f"Total rows involved in duplicates (all occurrences): {dup_all_occurrences.sum()}")

# Order_Demand in duplicate rows
dup_df_non_first = df.loc[dup_non_first]
dup_zero_non_first = (dup_df_non_first["Signed_Demand"] == 0).sum()
print(f"Non-first duplicates with Order_Demand == 0: {dup_zero_non_first} / {len(dup_df_non_first)} ({dup_zero_non_first/len(dup_df_non_first)*100:.2f}%)")

dup_df_all = df.loc[dup_all_occurrences]
dup_zero_all = (dup_df_all["Signed_Demand"] == 0).sum()
print(f"All duplicate occurrences with Order_Demand == 0: {dup_zero_all} / {len(dup_df_all)} ({dup_zero_all/len(dup_df_all)*100:.2f}%)")

# Typical quantities
print("\nTop 15 most frequent quantities in duplicate rows (non-first):")
print(dup_df_non_first["Signed_Demand"].value_counts().head(15).to_string())

print("\nPercentiles of signed demand in duplicate rows:")
print(dup_df_non_first["Signed_Demand"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())

# Is file sorted by date?
print("\nIs the file sorted by date?")
# Check df_raw['Date']
raw_dates = df_raw["Date"]
# Let's inspect monotonic
# With missing dates dropped:
valid_date_series = pd.to_datetime(df_valid["Date"], format="%Y/%m/%d")
is_monotonic_inc = valid_date_series.is_monotonic_increasing
print(f"Is valid Date column monotonically increasing? {is_monotonic_inc}")

# How out of order is it?
date_diffs = (valid_date_series.diff().dt.total_seconds() < 0).sum()
print(f"Number of negative step transitions in valid Date sequence: {date_diffs} / {len(valid_date_series)-1}")

print("\nFirst 20 dates in the raw file:")
print(df_raw[["Date", "Product_Code", "Warehouse"]].head(20).to_string())

