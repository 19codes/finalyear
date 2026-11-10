"""Business-day series aggregation, D-012 lifecycle zero-fill, and tier assignment.

Tier, first_date, and last_date live only in series_meta.parquet and are for cohort selection,
never for model inputs.

last_date is defined as the last business day with non-zero net demand (a recorded net-zero day
is indistinguishable from a filled zero), and trailing_zero_days is measured strictly from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from driftcl.config import DataConfig
from driftcl.data.loader import CleaningReport

REQUIRED_CLEAN_COLUMNS = [
    "product_code",
    "warehouse",
    "category",
    "date",
    "demand_signed",
]

SERIES_PARQUET_COLUMNS = [
    "category",
    "warehouse",
    "date",
    "demand_net",
    "demand",
]

SERIES_META_COLUMNS = [
    "category",
    "warehouse",
    "tier",
    "first_date",
    "last_date",
    "active_days",
    "total_days",
    "trailing_zero_days",
    "negative_days",
    "zero_days",
    "undated_rows_dropped",
    "undated_share",
    "undated_flag",
]

SERIES_ARROW_SCHEMA = pa.schema(
    [
        ("category", pa.string()),
        ("warehouse", pa.string()),
        ("date", pa.timestamp("ns")),
        ("demand_net", pa.int64()),
        ("demand", pa.int64()),
    ]
)

SERIES_META_ARROW_SCHEMA = pa.schema(
    [
        ("category", pa.string()),
        ("warehouse", pa.string()),
        ("tier", pa.string()),
        ("first_date", pa.timestamp("ns")),
        ("last_date", pa.timestamp("ns")),
        ("active_days", pa.int64()),
        ("total_days", pa.int64()),
        ("trailing_zero_days", pa.int64()),
        ("negative_days", pa.int64()),
        ("zero_days", pa.int64()),
        ("undated_rows_dropped", pa.int64()),
        ("undated_share", pa.float64()),
        ("undated_flag", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class OverflowDroppedReport:
    """Audit report for records dropped because weekend roll-forward exceeded axis end."""

    dropped_records: int
    dropped_net_demand: int
    dropped_by_series: dict[tuple[str, str], int]


def roll_weekend_to_business_day(dates: pd.Series) -> pd.Series:
    """Roll Saturday (+2 days) and Sunday (+1 day) to the next business day (Monday).

    Weekdays (Mon–Fri) remain unchanged. Implements D-003.
    """
    if dates.empty:
        return dates.copy()

    # Ensure datetime64[ns]
    d = dates.astype("datetime64[ns]")
    # pandas day_of_week: Mon=0, ..., Fri=4, Sat=5, Sun=6
    dow = d.dt.day_of_week
    offset = pd.Series(pd.Timedelta(0), index=d.index)
    offset.loc[dow == 5] = pd.Timedelta(days=2)
    offset.loc[dow == 6] = pd.Timedelta(days=1)
    return (d + offset).astype("datetime64[ns]")


def aggregate_series_daily(
    df: pd.DataFrame,
    window_start: str | date = "2012-01-01",
    window_end: str | date = "2016-12-31",
) -> tuple[pd.DataFrame, OverflowDroppedReport]:
    """Aggregate cleaned demand to Category x Warehouse x business day with D-012 zero-fill.

    - Rolls Saturday/Sunday records into the next business day (Monday).
    - Drops records whose roll-forward exceeds the axis end business day and reports them.
    - Sums signed demand to `demand_net` (D-009).
    - Sets forecasting target `demand = max(demand_net, 0)` (D-009).
    - Each series is absent before its first record and zero-filled after (D-012).
    - Sorts deterministically by ["date", "warehouse", "category"].
    """
    missing_cols = [c for c in REQUIRED_CLEAN_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in cleaned DataFrame: {missing_cols}")

    b_range = pd.date_range(window_start, window_end, freq="B")
    if b_range.empty:
        raise ValueError(f"No business days found between {window_start} and {window_end}")
    axis_start = b_range[0]
    axis_end = b_range[-1]

    if df.empty:
        empty_series = pd.DataFrame(
            {
                "category": pd.Series(dtype="object"),
                "warehouse": pd.Series(dtype="object"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "demand_net": pd.Series(dtype="int64"),
                "demand": pd.Series(dtype="int64"),
            }
        )
        report = OverflowDroppedReport(
            dropped_records=0,
            dropped_net_demand=0,
            dropped_by_series={},
        )
        return empty_series, report

    # Roll weekend records forward
    df_work = df.copy()
    raw_dates = cast(pd.Series, df_work["date"])
    bdate = roll_weekend_to_business_day(raw_dates)
    df_work["bdate"] = bdate

    # Validate that no rolled business date is earlier than axis_start
    is_underflow = df_work["bdate"] < axis_start
    underflow_count = int(cast(int, is_underflow.sum()))
    if underflow_count > 0:
        raise ValueError(
            f"Found {underflow_count} records with rolled business date earlier than "
            f"axis start {axis_start}"
        )

    # Identify records whose rolled business date exceeds axis_end
    is_overflow = df_work["bdate"] > axis_end
    overflow_count = int(cast(int, is_overflow.sum()))
    overflow_net = int(cast(int, df_work.loc[is_overflow, "demand_signed"].sum()))
    overflow_by_series: dict[tuple[str, str], int] = {}

    if overflow_count > 0:
        overflow_df = df_work[is_overflow]
        agg_overflow = cast(
            pd.DataFrame,
            overflow_df.groupby(["category", "warehouse"], as_index=False)["demand_signed"].sum(),
        )
        for c_val, w_val, net_sum in agg_overflow.itertuples(index=False):
            overflow_by_series[(str(c_val), str(w_val))] = int(cast(int, net_sum))
        df_work = df_work[~is_overflow]

    report = OverflowDroppedReport(
        dropped_records=overflow_count,
        dropped_net_demand=overflow_net,
        dropped_by_series=overflow_by_series,
    )

    if df_work.empty:
        empty_series = pd.DataFrame(
            {
                "category": pd.Series(dtype="object"),
                "warehouse": pd.Series(dtype="object"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "demand_net": pd.Series(dtype="int64"),
                "demand": pd.Series(dtype="int64"),
            }
        )
        return empty_series, report

    # Sum signed demand per Category x Warehouse x bdate
    agg_grouped = cast(
        pd.DataFrame,
        df_work.groupby(["category", "warehouse", "bdate"], as_index=False)["demand_signed"].sum(),
    )
    agg = agg_grouped.rename(columns={"demand_signed": "demand_net", "bdate": "date"})
    agg["demand_net"] = agg["demand_net"].astype("int64")
    agg["demand"] = agg["demand_net"].clip(lower=0).astype("int64")

    # Implement D-012: series absent before first record, zero-filled from first record to axis_end
    unique_keys = cast(pd.DataFrame, agg[["category", "warehouse"]].drop_duplicates())
    all_series_keys = unique_keys.sort_values(by=["category", "warehouse"])
    first_dates_df = cast(
        pd.DataFrame,
        agg.groupby(["category", "warehouse"], as_index=False)["date"].min(),
    )
    first_dates: dict[tuple[str, str], pd.Timestamp] = {}
    for c_val, w_val, d_val in first_dates_df.itertuples(index=False):
        first_dates[(str(c_val), str(w_val))] = cast(pd.Timestamp, d_val)

    series_dfs: list[pd.DataFrame] = []
    agg_indexed = agg.set_index(["category", "warehouse", "date"])

    for cat_val, whse_val in all_series_keys.itertuples(index=False):
        c_str = str(cat_val)
        w_str = str(whse_val)
        first_d = first_dates[(c_str, w_str)]
        series_bdays = b_range[(b_range >= first_d) & (b_range <= axis_end)]

        # Construct full business day grid for this series
        full_grid = pd.DataFrame(
            {
                "category": c_str,
                "warehouse": w_str,
                "date": series_bdays,
            }
        )
        full_grid_indexed = full_grid.set_index(["category", "warehouse", "date"])
        joined = full_grid_indexed.join(agg_indexed[["demand_net", "demand"]]).fillna(0)
        joined["demand_net"] = joined["demand_net"].astype("int64")
        joined["demand"] = joined["demand"].astype("int64")
        series_dfs.append(joined.reset_index())

    result_df = pd.concat(series_dfs, ignore_index=True)

    # Sort deterministically by [date, warehouse, category] (chronological simulator order)
    result_df = result_df.sort_values(
        by=["date", "warehouse", "category"],
        kind="stable",
        ignore_index=True,
    )
    return cast(pd.DataFrame, result_df[SERIES_PARQUET_COLUMNS]), report


def compute_series_metadata(
    series_df: pd.DataFrame,
    config: DataConfig,
    clean_df: pd.DataFrame | None = None,
    cleaning_report: CleaningReport | None = None,
) -> pd.DataFrame:
    """Compute series metadata table including tiers, trailing zero days, and undated row stats.

    Tier, first_date, and last_date live only in series_meta.parquet and are for cohort selection,
    never for model inputs.

    last_date is defined as the last business day with non-zero net demand (a recorded net-zero day
    is indistinguishable from a filled zero), and trailing_zero_days is measured strictly from it.

    undated_share denominator = clean_rows_for_series + undated_rows_dropped (total observed rows).
    """
    if cleaning_report is not None and clean_df is None:
        raise ValueError(
            "clean_df must be provided when cleaning_report is given to compute undated_share"
        )

    if series_df.empty:
        return pd.DataFrame({col: pd.Series(dtype="object") for col in SERIES_META_COLUMNS})

    b_range = pd.date_range(series_df["date"].min(), config.window_end, freq="B")

    # Pre-extract clean row counts per series if clean_df is provided
    clean_rows_map: dict[tuple[str, str], int] = {}
    if clean_df is not None and not clean_df.empty:
        clean_counts_df = cast(
            pd.DataFrame,
            clean_df.groupby(["category", "warehouse"], as_index=False).size(),
        )
        for c_val, w_val, cnt in clean_counts_df.itertuples(index=False):
            clean_rows_map[(str(c_val), str(w_val))] = int(cast(int, cnt))

    # Pre-extract dropped undated rows per series from cleaning_report
    dropped_undated_map: dict[tuple[str, str], int] = {}
    if cleaning_report is not None:
        for item in cleaning_report.missing_date_by_series:
            dropped_undated_map[(str(item.category), str(item.warehouse))] = int(item.dropped_rows)

    meta_records = []
    # Group by category, warehouse
    grouped = series_df.groupby(["category", "warehouse"], sort=True)

    for key_tuple, group_df in grouped:
        key = cast(tuple[str, str], key_tuple)
        c_str = str(key[0])
        w_str = str(key[1])
        group = cast(pd.DataFrame, group_df)

        first_date = cast(pd.Timestamp, group["date"].min())
        total_days = len(group)

        # Find last recorded non-zero demand date prior to zero fill
        # If a series has all zero demand, last_date defaults to first_date
        non_zero_days = group[group["demand_net"] != 0]
        last_date = (
            first_date if non_zero_days.empty else cast(pd.Timestamp, non_zero_days["date"].max())
        )

        # trailing_zero_days = business days strictly after last_date through axis_end
        trailing_zero_days = sum(1 for d in b_range if d > last_date)

        # Count active days (net demand > 0 per D-010)
        net_demand_series = cast(pd.Series, group["demand_net"])
        active_days = int(cast(int, (net_demand_series > 0).sum()))
        negative_days = int(cast(int, (net_demand_series < 0).sum()))
        zero_days = int(cast(int, (net_demand_series == 0).sum()))

        # Tier assignment (D-010)
        if active_days >= config.tier_threshold_core:
            tier = "core"
        elif active_days >= config.tier_threshold_extended:
            tier = "extended"
        else:
            tier = "sparse"

        # Undated rows computation (D-007)
        undated_rows_dropped = dropped_undated_map.get(key, 0)
        clean_rows = clean_rows_map.get(key, 0)
        total_raw_rows = clean_rows + undated_rows_dropped

        undated_share = float(undated_rows_dropped / total_raw_rows) if total_raw_rows > 0 else 0.0
        undated_flag = bool(undated_share > config.undated_flag_share)

        meta_records.append(
            {
                "category": c_str,
                "warehouse": w_str,
                "tier": tier,
                "first_date": first_date,
                "last_date": last_date,
                "active_days": active_days,
                "total_days": total_days,
                "trailing_zero_days": trailing_zero_days,
                "negative_days": negative_days,
                "zero_days": zero_days,
                "undated_rows_dropped": undated_rows_dropped,
                "undated_share": undated_share,
                "undated_flag": undated_flag,
            }
        )

    meta_df = pd.DataFrame(meta_records)
    meta_df = meta_df.sort_values(by=["category", "warehouse"], kind="stable", ignore_index=True)
    return cast(pd.DataFrame, meta_df[SERIES_META_COLUMNS])


def build_series_tables(
    clean_df: pd.DataFrame,
    cleaning_report: CleaningReport | None = None,
    config: DataConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, OverflowDroppedReport]:
    """Orchestrate business-day aggregation and metadata generation."""
    cfg = config or DataConfig()
    series_df, overflow_report = aggregate_series_daily(
        clean_df,
        window_start=cfg.window_start,
        window_end=cfg.window_end,
    )
    meta_df = compute_series_metadata(
        series_df,
        config=cfg,
        clean_df=clean_df,
        cleaning_report=cleaning_report,
    )
    return series_df, meta_df, overflow_report


def save_series_tables(
    series_df: pd.DataFrame,
    series_meta_df: pd.DataFrame,
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Write series.parquet and series_meta.parquet deterministically using PyArrow."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    series_parquet_path = out_path / "series.parquet"
    meta_parquet_path = out_path / "series_meta.parquet"

    # Write series.parquet with explicit schema (string, timestamp[ns], int64)
    series_table = pa.Table.from_pandas(series_df, schema=SERIES_ARROW_SCHEMA, preserve_index=False)
    pq.write_table(series_table, series_parquet_path)

    # Write series_meta.parquet with explicit schema
    meta_table = pa.Table.from_pandas(
        series_meta_df, schema=SERIES_META_ARROW_SCHEMA, preserve_index=False
    )
    pq.write_table(meta_table, meta_parquet_path)

    return series_parquet_path, meta_parquet_path
