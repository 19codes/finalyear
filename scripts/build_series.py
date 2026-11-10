from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, cast

# Add src to sys.path to ensure script can run standalone
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from driftcl.config import load_config
from driftcl.data.loader import load_and_clean_csv
from driftcl.data.series import build_series_tables, save_series_tables


def main() -> None:
    print("=" * 80)
    print("DRIFTCL: Category x Warehouse Business-Day Series Build (M1 Slice 2)")
    print("=" * 80)

    config = load_config()
    raw_csv_path = config.paths.raw_dir / "Historical Product Demand.csv"

    print(f"Loading and cleaning raw data from: {raw_csv_path}")
    clean_df, cleaning_report = load_and_clean_csv(
        raw_csv_path,
        window_start=config.data.window_start,
        window_end=config.data.window_end,
    )
    clean_demand_sum = int(cast(int, clean_df["demand_signed"].sum()))
    print(f"Cleaned records in window: {len(clean_df):,}")
    print(f"Total signed demand in cleaned table: {clean_demand_sum:,}")

    print("\nBuilding business-day series table and metadata...")
    series_df, meta_df, overflow_report = build_series_tables(
        clean_df,
        cleaning_report=cleaning_report,
        config=config.data,
    )

    series_path, meta_path = save_series_tables(
        series_df,
        meta_df,
        output_dir=config.paths.processed_dir,
    )
    print(f"Saved: {series_path}")
    print(f"Saved: {meta_path}")

    # 1. Executive Summary
    b_range = pd.date_range(config.data.window_start, config.data.window_end, freq="B")
    axis_start = b_range[0].strftime("%Y-%m-%d")
    axis_end = b_range[-1].strftime("%Y-%m-%d")
    axis_len = len(b_range)

    print("\n" + "-" * 80)
    print("1. EXECUTIVE SUMMARY")
    print("-" * 80)
    print(f"Date axis: {axis_start} to {axis_end} ({axis_len:,} business days)")
    print(f"Total distinct series: {len(meta_df)}")
    print(f"Total rows in series.parquet: {len(series_df):,}")

    # 2. Demand Conservation & Overflow Check
    clean_sum = int(cast(int, clean_df["demand_signed"].sum()))
    series_sum = int(cast(int, series_df["demand_net"].sum()))
    overflow_records = overflow_report.dropped_records
    overflow_net = overflow_report.dropped_net_demand
    conservation_holds = (series_sum + overflow_net) == clean_sum

    print("\n" + "-" * 80)
    print("2. DEMAND CONSERVATION & OVERFLOW AUDIT")
    print("-" * 80)
    print(f"Cleaned table signed demand sum : {clean_sum:,}")
    print(f"Series.parquet demand_net sum   : {series_sum:,}")
    print(f"Weekend overflow dropped records: {overflow_records:,}")
    print(f"Weekend overflow dropped net sum: {overflow_net:,}")
    print(f"Conservation identity holds     : {conservation_holds}")
    if not conservation_holds:
        print(f"WARNING: Discrepancy = {clean_sum - (series_sum + overflow_net):,}")

    # 3. Series Tier Breakdown
    tier_counts = meta_df["tier"].value_counts().to_dict()
    core_count = tier_counts.get("core", 0)
    ext_count = tier_counts.get("extended", 0)
    sparse_count = tier_counts.get("sparse", 0)
    total_series = len(meta_df)

    print("\n" + "-" * 80)
    print("3. SERIES TIER BREAKDOWN (D-010: active business days with net demand > 0)")
    print("-" * 80)
    print(
        f"Core (>= {config.data.tier_threshold_core} days)     : "
        f"{core_count:2d} series ({core_count / total_series:6.2%})"
    )
    print(
        f"Extended ({config.data.tier_threshold_extended}-"
        f"{config.data.tier_threshold_core - 1} days): "
        f"{ext_count:2d} series ({ext_count / total_series:6.2%})"
    )
    print(
        f"Sparse (< {config.data.tier_threshold_extended} days)     : "
        f"{sparse_count:2d} series ({sparse_count / total_series:6.2%})"
    )
    print(f"Total                         : {total_series:2d} series (100.00%)")

    # 4. Negative Net Business Days
    series_net_demand = cast(pd.Series, series_df["demand_net"])
    total_neg_days = int(cast(int, (series_net_demand < 0).sum()))
    series_with_neg = meta_df[meta_df["negative_days"] > 0]
    num_series_neg = len(series_with_neg)

    print("\n" + "-" * 80)
    print("4. NEGATIVE NET BUSINESS DAYS AUDIT (D-009)")
    print("-" * 80)
    print(f"Total series-days with demand_net < 0: {total_neg_days:,}")
    print(f"Series with at least 1 negative day  : {num_series_neg} of {total_series}")
    print("\nTop 5 series by negative business days count:")
    top5_neg = meta_df.sort_values(by=["negative_days"], ascending=False).head(5)
    for cat_val, whse_val, neg_days in top5_neg[
        ["category", "warehouse", "negative_days"]
    ].itertuples(index=False):
        print(f"  {cat_val} x {whse_val}: {neg_days} negative days")

    # 5. Boundary Series
    near_core = meta_df[
        (meta_df["active_days"] >= config.data.tier_threshold_core - 20)
        & (meta_df["active_days"] <= config.data.tier_threshold_core + 20)
    ]
    near_extended = meta_df[
        (meta_df["active_days"] >= config.data.tier_threshold_extended - 20)
        & (meta_df["active_days"] <= config.data.tier_threshold_extended + 20)
    ]

    print("\n" + "-" * 80)
    print("5. SERIES NEAR TIER BOUNDARIES (+/- 20 active days)")
    print("-" * 80)
    print(f"Near Core boundary ({config.data.tier_threshold_core} +/- 20 days):")
    near_core_sorted = cast(
        pd.DataFrame, cast(Any, near_core).sort_values(by="active_days", ascending=False)
    )
    for cat_val, whse_val, act_days, tier_val in near_core_sorted[
        ["category", "warehouse", "active_days", "tier"]
    ].itertuples(index=False):
        print(f"  {cat_val} x {whse_val}: {act_days} active days -> {tier_val}")

    print(f"\nNear Extended boundary ({config.data.tier_threshold_extended} +/- 20 days):")
    if near_extended.empty:
        print("  (None)")
    else:
        near_ext_sorted = cast(
            pd.DataFrame, cast(Any, near_extended).sort_values(by="active_days", ascending=False)
        )
        for cat_val, whse_val, act_days, tier_val in near_ext_sorted[
            ["category", "warehouse", "active_days", "tier"]
        ].itertuples(index=False):
            print(f"  {cat_val} x {whse_val}: {act_days} active days -> {tier_val}")

    # 6. Early-Ending Series (>30 business days before axis end)
    early_ending = cast(
        pd.DataFrame,
        cast(Any, meta_df[meta_df["trailing_zero_days"] > 30]).sort_values(
            by="trailing_zero_days", ascending=False
        ),
    )

    print("\n" + "-" * 80)
    print("6. EARLY-ENDING SERIES (Last non-zero record > 30 bdays before axis end)")
    print("-" * 80)
    print(f"Count: {len(early_ending)} series")
    for cat_val, whse_val, last_d, tz_days in early_ending[
        ["category", "warehouse", "last_date", "trailing_zero_days"]
    ].itertuples(index=False):
        last_d_ts = cast(pd.Timestamp, last_d)
        last_d_str = last_d_ts.strftime("%Y-%m-%d")
        print(
            f"  {cat_val} x {whse_val}: last non-zero record {last_d_str}, "
            f"trailing zero days: {tz_days}"
        )

    # 7. Undated Row Flagged Series (D-007)
    flagged_undated = cast(
        pd.DataFrame,
        cast(Any, meta_df[meta_df["undated_flag"]]).sort_values(
            by="undated_share", ascending=False
        ),
    )
    print("\n" + "-" * 80)
    print(f"7. UNDATED ROW FLAGGED SERIES (undated_share > {config.data.undated_flag_share:.1%})")
    print("-" * 80)
    print(f"Flagged series count: {len(flagged_undated)}")
    for cat_val, whse_val, u_rows, u_share in flagged_undated[
        ["category", "warehouse", "undated_rows_dropped", "undated_share"]
    ].itertuples(index=False):
        print(f"  {cat_val} x {whse_val}: {u_rows:,} rows dropped ({u_share:.2%} share)")

    # 8. Missing-Date Series Output Status
    output_series_set = set(zip(meta_df["category"], meta_df["warehouse"], strict=False))
    missing_report_series = [
        (item.category, item.warehouse) for item in cleaning_report.missing_date_by_series
    ]
    unoutputted_series = [s for s in missing_report_series if s not in output_series_set]

    print("\n" + "-" * 80)
    print("8. MISSING-DATE SERIES OUTPUT STATUS")
    print("-" * 80)
    print(f"Missing-date series absent from output: {len(unoutputted_series)}")
    if unoutputted_series:
        for cat_val, whse_val in unoutputted_series:
            print(f"  {cat_val} x {whse_val}")
    else:
        print("  (None)")

    print("\n" + "=" * 80)
    print("REPORT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
