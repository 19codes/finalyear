import sys
import re
from pathlib import Path
import pandas as pd
import numpy as np

csv_path = Path("data/raw/Historical Product Demand.csv")
if not csv_path.exists():
    print(f"File not found: {csv_path}")
    sys.exit(1)

print(f"Reading {csv_path} ...")
# Read as raw strings first to inspect raw formats
df_raw = pd.read_csv(csv_path, dtype=str)
row_count = len(df_raw)
print(f"Total raw rows: {row_count}")
print(f"Columns: {list(df_raw.columns)}")

# 1. Column names and dtypes (raw dtypes)
print("\n--- 1. COLUMNS AND DTYPES ---")
for col in df_raw.columns:
    print(f"  {col}: {df_raw[col].dtype} (non-null: {df_raw[col].notna().sum()}/{row_count})")

# 2. Date parsing & missingness
print("\n--- 2. DATE AND PRODUCT_CATEGORY MISSINGNESS ---")
date_na_count = df_raw["Date"].isna().sum()
date_blank_count = (df_raw["Date"].astype(str).str.strip() == "").sum()
# Parse dates with errors='coerce'
parsed_dates = pd.to_datetime(df_raw["Date"], format="mixed", errors="coerce")
date_unparseable = parsed_dates.isna().sum()
date_failed_parse_only = date_unparseable - date_na_count

print(f"Date is NA: {date_na_count}")
print(f"Date is blank string: {date_blank_count}")
print(f"Date total unparseable (including NA): {date_unparseable}")
print(f"Date failed parse (non-null but invalid date): {date_failed_parse_only}")

valid_dates = parsed_dates.dropna()
min_date = valid_dates.min()
max_date = valid_dates.max()
print(f"Valid date count: {len(valid_dates)}")
print(f"Min date: {min_date}")
print(f"Max date: {max_date}")

# Year distribution of valid dates
year_counts = valid_dates.dt.year.value_counts().sort_index()
print(f"Year breakdown:\n{year_counts.to_string()}")

# Product_Category missingness
cat_na_count = df_raw["Product_Category"].isna().sum()
cat_blank_count = (df_raw["Product_Category"].astype(str).str.strip() == "").sum()
print(f"\nProduct_Category is NA: {cat_na_count}")
print(f"Product_Category is blank string: {cat_blank_count}")

# 3. Distinct values of Warehouse and Product_Category
print("\n--- 3. DISTINCT WAREHOUSE AND PRODUCT_CATEGORY VALUES ---")
warehouses_raw = df_raw["Warehouse"].value_counts(dropna=False)
print("Warehouse distinct values (raw):")
for val, count in warehouses_raw.items():
    print(f"  {repr(val)}: {count}")

categories_raw = df_raw["Product_Category"].value_counts(dropna=False)
print(f"\nProduct_Category distinct values count (raw): {len(categories_raw)}")
print("Product_Category distinct values (raw):")
for val, count in categories_raw.items():
    # check for leading/trailing whitespace
    stripped = str(val).strip()
    is_odd = (stripped != str(val)) or not re.match(r"^Category_\d{3}$", stripped)
    odd_flag = " [ODD/WHITESPACE]" if is_odd else ""
    print(f"  {repr(val)}: {count}{odd_flag}")

# 4. Order_Demand formats
print("\n--- 4. ORDER_DEMAND FORMATS ---")
order_demand_raw = df_raw["Order_Demand"]
od_na = order_demand_raw.isna().sum()
print(f"Order_Demand is NA: {od_na}")

# Parentheses check
paren_pattern = re.compile(r"^\s*\(\s*\d+\s*\)\s*$")
has_paren = order_demand_raw.astype(str).str.contains(r"\(|\)", regex=True)
paren_count = has_paren.sum()
print(f"Order_Demand with parentheses: {paren_count}")

# Check exact patterns of parentheses
sample_paren = order_demand_raw[has_paren].head(10).tolist()
print(f"Sample parenthesised values: {sample_paren}")

# Other non-numeric formats
# Strip whitespace
stripped_od = order_demand_raw.astype(str).str.strip()
is_plain_digits = stripped_od.str.match(r"^\d+$")
is_paren_digits = stripped_od.str.match(r"^\(\s*\d+\s*\)$")
is_minus_digits = stripped_od.str.match(r"^-\s*\d+$")

print(f"Plain digits: {is_plain_digits.sum()}")
print(f"Parenthesised digits: {is_paren_digits.sum()}")
print(f"Negative with minus sign: {is_minus_digits.sum()}")

other_non_num = (~is_plain_digits) & (~is_paren_digits) & (~is_minus_digits)
print(f"Other non-numeric format count: {other_non_num.sum()}")
if other_non_num.sum() > 0:
    print(f"Sample other non-numeric: {stripped_od[other_non_num].value_counts().head(20)}")

# Parse to numeric: parenthesised -> negative, plain -> positive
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

parsed_numeric_demand = order_demand_raw.apply(parse_demand)

# 7. Zero demand and duplicates
print("\n--- 7. ZERO DEMAND AND DUPLICATES ---")
zero_demand_count = (parsed_numeric_demand == 0).sum()
negative_demand_count = (parsed_numeric_demand < 0).sum()
positive_demand_count = (parsed_numeric_demand > 0).sum()
nan_demand_count = parsed_numeric_demand.isna().sum()

print(f"Zero demand count (parsed == 0): {zero_demand_count}")
print(f"Negative demand count (parsed < 0): {negative_demand_count}")
print(f"Positive demand count (parsed > 0): {positive_demand_count}")
print(f"NaN demand count: {nan_demand_count}")

# Exact duplicate rows across all 5 raw columns
dup_rows = df_raw.duplicated().sum()
print(f"Exact duplicate rows across all columns: {dup_rows} ({(dup_rows/row_count)*100:.2f}%)")

# 5. Distinct Product_Code and Category x Warehouse combinations
print("\n--- 5. PRODUCT_CODE & CATEGORY x WAREHOUSE COMBINATIONS ---")
num_product_codes = df_raw["Product_Code"].nunique(dropna=False)
num_product_codes_stripped = df_raw["Product_Code"].astype(str).str.strip().nunique()
print(f"Distinct Product_Code (raw): {num_product_codes}")
print(f"Distinct Product_Code (stripped): {num_product_codes_stripped}")

# Cleaned Category and Warehouse (stripped)
df_clean = df_raw.copy()
df_clean["Category_clean"] = df_clean["Product_Category"].astype(str).str.strip()
df_clean["Warehouse_clean"] = df_clean["Warehouse"].astype(str).str.strip()
df_clean["Parsed_Date"] = parsed_dates
df_clean["Parsed_Demand"] = parsed_numeric_demand

# Drop rows with invalid date or missing category/warehouse if any
valid_rows_mask = df_clean["Parsed_Date"].notna() & df_clean["Product_Category"].notna() & df_clean["Warehouse"].notna()
print(f"Rows with valid Date, Category, and Warehouse: {valid_rows_mask.sum()} / {row_count}")

combos_raw = df_raw.groupby(["Product_Category", "Warehouse"], dropna=False).size()
print(f"Raw Category x Warehouse combinations: {len(combos_raw)}")

combos_clean = df_clean[valid_rows_mask].groupby(["Category_clean", "Warehouse_clean"]).size()
print(f"Cleaned Category x Warehouse combinations: {len(combos_clean)}")

# 6. Combinations activity analysis: active days, longest gap, sparsity
print("\n--- 6. CATEGORY x WAREHOUSE ACTIVITY ANALYSIS ---")
df_valid = df_clean[valid_rows_mask].copy()

# Global date range
global_min_date = df_valid["Parsed_Date"].min()
global_max_date = df_valid["Parsed_Date"].max()
global_total_days = (global_max_date - global_min_date).days + 1
print(f"Global valid date range: {global_min_date.date()} to {global_max_date.date()} ({global_total_days} days)")

stats = []
for (cat, wh), group in df_valid.groupby(["Category_clean", "Warehouse_clean"]):
    unique_dates = group["Parsed_Date"].drop_duplicates().sort_values()
    active_days = len(unique_dates)
    total_records = len(group)
    
    # Series specific date range
    series_min = unique_dates.min()
    series_max = unique_dates.max()
    series_span_days = (series_max - series_min).days + 1
    
    # Longest gap between active days
    if active_days > 1:
        gaps = (unique_dates.diff().dt.days).dropna()
        longest_gap = int(gaps.max())
    else:
        longest_gap = 0
        
    # Share of days with no record (global vs series span)
    no_record_days_global = global_total_days - active_days
    share_no_record_global = no_record_days_global / global_total_days
    
    no_record_days_series = series_span_days - active_days
    share_no_record_series = no_record_days_series / series_span_days if series_span_days > 0 else 0
    
    stats.append({
        "Category": cat,
        "Warehouse": wh,
        "Total_Records": total_records,
        "Active_Days": active_days,
        "Series_Span_Days": series_span_days,
        "Series_Min_Date": str(series_min.date()),
        "Series_Max_Date": str(series_max.date()),
        "Longest_Gap_Days": longest_gap,
        "Share_No_Record_Series": share_no_record_series,
        "Share_No_Record_Global": share_no_record_global,
    })

stats_df = pd.DataFrame(stats)
stats_df = stats_df.sort_values(by="Active_Days", ascending=False).reset_index(drop=True)

# Save to scratch for fast reading or inspection
stats_df.to_csv("scratch/series_activity_stats.csv", index=False)

print(f"Total series analyzed: {len(stats_df)}")
print("\nTop 10 most active series:")
print(stats_df.head(10)[["Category", "Warehouse", "Total_Records", "Active_Days", "Longest_Gap_Days", "Share_No_Record_Series", "Share_No_Record_Global"]].to_string())

print("\nBottom 10 least active series:")
print(stats_df.tail(10)[["Category", "Warehouse", "Total_Records", "Active_Days", "Longest_Gap_Days", "Share_No_Record_Series", "Share_No_Record_Global"]].to_string())

