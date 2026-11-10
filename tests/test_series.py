from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from driftcl.config import DataConfig
from driftcl.data.loader import (
    CleaningReport,
    MissingDateSeriesReport,
    clean_demand_dataframe,
    load_and_clean_csv,
)
from driftcl.data.series import (
    SERIES_META_COLUMNS,
    SERIES_PARQUET_COLUMNS,
    aggregate_series_daily,
    build_series_tables,
    compute_series_metadata,
    roll_weekend_to_business_day,
    save_series_tables,
)


def _make_clean_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Helper to construct a valid cleaned DataFrame for series testing."""
    if not records:
        return pd.DataFrame(
            {
                "product_code": pd.Series(dtype="object"),
                "warehouse": pd.Series(dtype="object"),
                "category": pd.Series(dtype="object"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "demand_signed": pd.Series(dtype="int64"),
            }
        )
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["demand_signed"] = df["demand_signed"].astype("int64")
    return df


# 1. Weekend roll-forward pure function
def test_roll_weekend_to_business_day() -> None:
    dates = pd.Series(
        pd.to_datetime(
            [
                "2016-12-09",  # Friday -> Friday
                "2016-12-10",  # Saturday -> Monday 2016-12-12 (+2 days)
                "2016-12-11",  # Sunday -> Monday 2016-12-12 (+1 day)
                "2016-12-12",  # Monday -> Monday
            ]
        )
    ).astype("datetime64[ns]")
    rolled = roll_weekend_to_business_day(dates)
    expected = pd.Series(
        pd.to_datetime(
            [
                "2016-12-09",
                "2016-12-12",
                "2016-12-12",
                "2016-12-12",
            ]
        )
    ).astype("datetime64[ns]")
    pd.testing.assert_series_equal(rolled, expected)


# 2. Weekend roll-forward aggregation into Monday
def test_weekend_roll_forward_aggregation() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-09",
            "demand_signed": 10,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-10",
            "demand_signed": 20,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-11",
            "demand_signed": 30,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-12",
            "demand_signed": 40,
        },
    ]
    df = _make_clean_df(records)
    series_df, overflow_report = aggregate_series_daily(
        df, window_start="2016-12-09", window_end="2016-12-16"
    )
    assert overflow_report.dropped_records == 0

    date_s = cast(pd.Series, series_df["date"])
    fri_row = series_df[date_s == pd.Timestamp("2016-12-09")].iloc[0]
    assert fri_row["demand_net"] == 10
    assert fri_row["demand"] == 10

    mon_row = series_df[date_s == pd.Timestamp("2016-12-12")].iloc[0]
    # Saturday (20) + Sunday (30) + Monday (40) = 90
    assert mon_row["demand_net"] == 90
    assert mon_row["demand"] == 90


# 3. Overflow drop when roll-forward exceeds axis end
def test_weekend_roll_overflow_axis_end() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-30",
            "demand_signed": 100,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-31",
            "demand_signed": 25,
        },
    ]
    df = _make_clean_df(records)
    series_df, overflow_report = aggregate_series_daily(
        df, window_start="2016-12-01", window_end="2016-12-31"
    )
    assert overflow_report.dropped_records == 1
    assert overflow_report.dropped_net_demand == 25
    assert overflow_report.dropped_by_series[("C1", "W1")] == 25

    date_s = cast(pd.Series, series_df["date"])
    assert date_s.max() == pd.Timestamp("2016-12-30")
    assert len(series_df[date_s == pd.Timestamp("2016-12-30")]) == 1
    assert series_df.loc[date_s == pd.Timestamp("2016-12-30"), "demand_net"].iloc[0] == 100


# 4. Underflow raises ValueError when a record rolls earlier than axis start
def test_underflow_axis_start_raises() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2011-12-30",  # Friday before window_start 2012-01-01
            "demand_signed": 100,
        },
    ]
    df = _make_clean_df(records)
    with pytest.raises(ValueError, match="rolled business date earlier than axis start"):
        aggregate_series_daily(df, window_start="2012-01-01", window_end="2016-12-31")


# 5. Series whose first record is on a weekend
def test_series_first_record_on_weekend() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-10",
            "demand_signed": 50,
        },
    ]
    df = _make_clean_df(records)
    series_df, meta_df, _ = build_series_tables(
        df, config=DataConfig(window_start="2016-12-05", window_end="2016-12-16")
    )
    meta_row = meta_df.iloc[0]
    assert meta_row["first_date"] == pd.Timestamp("2016-12-12")

    series_dates = cast(pd.Series, series_df["date"])
    assert series_dates.min() == pd.Timestamp("2016-12-12")
    assert bool((series_dates < pd.Timestamp("2016-12-12")).any()) is False

    mon_row = series_df[series_dates == pd.Timestamp("2016-12-12")].iloc[0]
    assert mon_row["demand_net"] == 50
    assert mon_row["demand"] == 50


# 6. Target clipping: max(demand_net, 0)
def test_target_clip() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-12",
            "demand_signed": -50,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-13",
            "demand_signed": 100,
        },
    ]
    df = _make_clean_df(records)
    series_df, _ = aggregate_series_daily(df, window_start="2016-12-12", window_end="2016-12-16")
    date_s = cast(pd.Series, series_df["date"])
    neg_row = series_df[date_s == pd.Timestamp("2016-12-12")].iloc[0]
    assert neg_row["demand_net"] == -50
    assert neg_row["demand"] == 0

    pos_row = series_df[date_s == pd.Timestamp("2016-12-13")].iloc[0]
    assert pos_row["demand_net"] == 100
    assert pos_row["demand"] == 100


# 7. D-012 Lifecycle zero-fill: absent before first record, zero-filled after
def test_zero_fill_lifecycle_absent_before_first_record() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-07",
            "demand_signed": 15,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-09",
            "demand_signed": 30,
        },
    ]
    df = _make_clean_df(records)
    series_df, _ = aggregate_series_daily(df, window_start="2016-12-05", window_end="2016-12-16")

    dates = [pd.Timestamp(d) for d in series_df["date"]]
    assert pd.Timestamp("2016-12-05") not in dates
    assert pd.Timestamp("2016-12-06") not in dates
    date_s = cast(pd.Series, series_df["date"])
    assert date_s.min() == pd.Timestamp("2016-12-07")

    expected_bdays = pd.date_range("2016-12-07", "2016-12-16", freq="B")
    assert len(series_df) == len(expected_bdays) == 8

    day8 = series_df[date_s == pd.Timestamp("2016-12-08")].iloc[0]
    assert day8["demand_net"] == 0
    assert day8["demand"] == 0


# 8. Multiple series with different start dates
def test_multiple_series_different_start_dates() -> None:
    # Window: 2016-12-05 (Mon) to 2016-12-16 (Fri) -> 10 business days
    records = [
        # Series 1 (C1 x W1): starts Day 1 (2016-12-05), shared day (12-08),
        # weekend record (Sat 12-10)
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-05",
            "demand_signed": 10,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-08",
            "demand_signed": 20,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-10",
            "demand_signed": 30,
        },
        # Series 2 (C2 x W2): starts Day 4 (2016-12-08), later record (12-14)
        {
            "product_code": "P2",
            "warehouse": "W2",
            "category": "C2",
            "date": "2016-12-08",
            "demand_signed": 50,
        },
        {
            "product_code": "P2",
            "warehouse": "W2",
            "category": "C2",
            "date": "2016-12-14",
            "demand_signed": 60,
        },
    ]
    df = _make_clean_df(records)
    series_df, _ = aggregate_series_daily(df, window_start="2016-12-05", window_end="2016-12-16")

    s1_df = series_df[(series_df["category"] == "C1") & (series_df["warehouse"] == "W1")]
    s2_df = series_df[(series_df["category"] == "C2") & (series_df["warehouse"] == "W2")]

    # S1 has 10 business days (full window)
    assert len(s1_df) == 10
    s1_dates = cast(pd.Series, s1_df["date"])
    assert s1_dates.min() == pd.Timestamp("2016-12-05")

    # S2 has 7 business days (2016-12-08 through 2016-12-16)
    assert len(s2_df) == 7
    s2_dates = cast(pd.Series, s2_df["date"])
    assert s2_dates.min() == pd.Timestamp("2016-12-08")
    assert bool((s2_dates < pd.Timestamp("2016-12-08")).any()) is False

    # Check shared day (2016-12-08): S1 has 20, S2 has 50 (no cross-series contamination)
    s1_net = dict(zip(s1_df["date"], s1_df["demand_net"], strict=True))
    s2_net = dict(zip(s2_df["date"], s2_df["demand_net"], strict=True))
    assert s1_net[pd.Timestamp("2016-12-08")] == 20
    assert s2_net[pd.Timestamp("2016-12-08")] == 50

    # S1's rolled weekend demand (30 on Monday 12-12) does not appear in S2 (0 on 12-12)
    assert s1_net[pd.Timestamp("2016-12-12")] == 30
    assert s2_net[pd.Timestamp("2016-12-12")] == 0


# 9. Hand-computed literal trailing_zero_days
def test_trailing_zero_days_hand_computed() -> None:
    # Business day window: 2016-12-05 (Mon) to 2016-12-16 (Fri) -> 10 business days
    # Series C1 x W1 has records on 2016-12-05 and 2016-12-08 -> last_date = 2016-12-08.
    # Hand-computed business days strictly after 2016-12-08 through 2016-12-16:
    # 12-09 (Fri), 12-12 (Mon), 12-13 (Tue), 12-14 (Wed), 12-15 (Thu), 12-16 (Fri)
    # -> exactly 6 days.
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-05",
            "demand_signed": 10,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-08",
            "demand_signed": 20,
        },
    ]
    df = _make_clean_df(records)
    _, meta_df, _ = build_series_tables(
        df, config=DataConfig(window_start="2016-12-05", window_end="2016-12-16")
    )
    meta_row = meta_df.iloc[0]
    assert meta_row["last_date"] == pd.Timestamp("2016-12-08")
    assert meta_row["trailing_zero_days"] == 6  # Hand-computed literal


# 10. Hand-computed metadata counts (active, negative, zero, total, last_date, trailing_zero_days)
def test_metadata_counts_hand_computed() -> None:
    # 10 business days: 2016-12-05 (Mon) to 2016-12-16 (Fri)
    # Hand-chosen daily net demands: +10, 0, -5, +20, 0, 0, -1, +3, 0, +7
    # Non-zero days recorded; zero days absent (filled automatically as net 0)
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-05",
            "demand_signed": 10,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-07",
            "demand_signed": -5,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-08",
            "demand_signed": 20,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-13",
            "demand_signed": -1,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-14",
            "demand_signed": 3,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-16",
            "demand_signed": 7,
        },
    ]
    df = _make_clean_df(records)
    # Core threshold = 5, extended threshold = 3
    # If active_days counts demand_net > 0: active_days = 4 -> tier is 'extended'
    # If active_days wrongly counted demand_net != 0: active_days = 6 -> tier would be 'core'
    config = DataConfig(
        window_start="2016-12-05",
        window_end="2016-12-16",
        tier_threshold_core=5,
        tier_threshold_extended=3,
    )
    _, meta_df, _ = build_series_tables(df, config=config)
    assert len(meta_df) == 1
    meta_row = meta_df.iloc[0]

    # Literal hand-computed expected counts
    assert int(meta_row["active_days"]) == 4
    assert int(meta_row["negative_days"]) == 2
    assert int(meta_row["zero_days"]) == 4
    assert int(meta_row["total_days"]) == 10
    assert meta_row["last_date"] == pd.Timestamp("2016-12-16")
    assert int(meta_row["trailing_zero_days"]) == 0
    assert meta_row["tier"] == "extended"


# 11. Demand conservation on synthetic data
def test_demand_conservation_synthetic() -> None:
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-05",
            "demand_signed": 100,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-06",
            "demand_signed": -30,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-10",
            "demand_signed": 40,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-16",
            "demand_signed": 50,
        },
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": "2016-12-17",
            "demand_signed": 75,
        },
    ]
    df = _make_clean_df(records)
    series_df, overflow_report = aggregate_series_daily(
        df, window_start="2016-12-05", window_end="2016-12-16"
    )
    clean_signed_sum = int(cast(int, df["demand_signed"].sum()))
    series_net_sum = int(cast(int, series_df["demand_net"].sum()))
    overflow_net = overflow_report.dropped_net_demand

    assert overflow_report.dropped_records == 1
    assert overflow_net == 75
    assert series_net_sum + overflow_net == clean_signed_sum


# 11. Tier boundaries
def test_tier_boundaries() -> None:
    dates = pd.date_range("2012-01-02", periods=950, freq="B")
    records: list[dict[str, Any]] = []

    # S1 (Core): 900 active days
    for i in range(900):
        records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[i], "demand_net": 10, "demand": 10}
        )
    for i in range(900, 950):
        records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    # S2 (Extended): 899 active days
    for i in range(899):
        records.append(
            {"category": "C2", "warehouse": "W2", "date": dates[i], "demand_net": 10, "demand": 10}
        )
    for i in range(899, 950):
        records.append(
            {"category": "C2", "warehouse": "W2", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    # S3 (Extended): 500 active days
    for i in range(500):
        records.append(
            {"category": "C3", "warehouse": "W3", "date": dates[i], "demand_net": 10, "demand": 10}
        )
    for i in range(500, 950):
        records.append(
            {"category": "C3", "warehouse": "W3", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    # S4 (Sparse): 499 active days
    for i in range(499):
        records.append(
            {"category": "C4", "warehouse": "W4", "date": dates[i], "demand_net": 10, "demand": 10}
        )
    for i in range(499, 950):
        records.append(
            {"category": "C4", "warehouse": "W4", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    # S5 (Sparse): 0 active days
    for i in range(950):
        records.append(
            {"category": "C5", "warehouse": "W5", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    series_df = pd.DataFrame(records)
    meta_df = compute_series_metadata(
        series_df,
        config=DataConfig(
            tier_threshold_core=900, tier_threshold_extended=500, window_end="2016-12-31"
        ),
    )
    meta_by_key = {
        (str(row[0]), str(row[1])): str(row[2])
        for row in meta_df[["category", "warehouse", "tier"]].itertuples(index=False)
    }
    assert meta_by_key[("C1", "W1")] == "core"
    assert meta_by_key[("C2", "W2")] == "extended"
    assert meta_by_key[("C3", "W3")] == "extended"
    assert meta_by_key[("C4", "W4")] == "sparse"
    assert meta_by_key[("C5", "W5")] == "sparse"


# 12. Thresholds configurable via config
def test_thresholds_from_config() -> None:
    dates = pd.date_range("2016-12-05", periods=10, freq="B")
    records: list[dict[str, Any]] = []
    for i in range(5):
        records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[i], "demand_net": 10, "demand": 10}
        )
    for i in range(5, 10):
        records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[i], "demand_net": 0, "demand": 0}
        )

    series_df = pd.DataFrame(records)

    meta_core = compute_series_metadata(
        series_df,
        config=DataConfig(
            tier_threshold_core=5, tier_threshold_extended=3, window_end="2016-12-16"
        ),
    )
    assert meta_core.iloc[0]["tier"] == "core"

    meta_ext = compute_series_metadata(
        series_df,
        config=DataConfig(
            tier_threshold_core=6, tier_threshold_extended=4, window_end="2016-12-16"
        ),
    )
    assert meta_ext.iloc[0]["tier"] == "extended"


# 13. compute_series_metadata raises ValueError when cleaning_report is given and clean_df is None
def test_compute_metadata_cleaning_report_without_clean_df_raises() -> None:
    series_df = pd.DataFrame(
        [
            {
                "category": "C1",
                "warehouse": "W1",
                "date": pd.Timestamp("2016-12-05"),
                "demand_net": 10,
                "demand": 10,
            }
        ]
    )
    report = CleaningReport(
        rows_read=1,
        dropped_missing_date=0,
        dropped_outside_window=0,
        clean_rows=1,
        clean_negative_rows=0,
        missing_date_signed_demand_total=0,
        missing_date_abs_demand_total=0,
        missing_date_negative_rows=0,
        missing_date_by_series=[],
    )
    with pytest.raises(ValueError, match="clean_df must be provided when cleaning_report is given"):
        compute_series_metadata(
            series_df, config=DataConfig(), cleaning_report=report, clean_df=None
        )


# 14. Fully undated series is absent from tables and tracked in missing-date report
def test_fully_undated_series_absent_and_flagged() -> None:
    # Raw dataframe where S2 (C2 x W2) has only undated rows
    raw_df = pd.DataFrame(
        [
            {
                "Product_Code": "P1",
                "Warehouse": "W1",
                "Product_Category": "C1",
                "Date": "2016/12/05",
                "Order_Demand": "100",
            },
            {
                "Product_Code": "P2",
                "Warehouse": "W2",
                "Product_Category": "C2",
                "Date": "NA",
                "Order_Demand": "50",
            },
            {
                "Product_Code": "P2",
                "Warehouse": "W2",
                "Product_Category": "C2",
                "Date": "",
                "Order_Demand": "50",
            },
        ]
    )
    clean_df, cleaning_report = clean_demand_dataframe(
        raw_df, window_start="2016-12-01", window_end="2016-12-31"
    )
    series_df, meta_df, _ = build_series_tables(
        clean_df,
        cleaning_report=cleaning_report,
        config=DataConfig(window_start="2016-12-01", window_end="2016-12-31"),
    )

    # S2 is absent from cleaned tables
    assert len(meta_df) == 1
    assert meta_df.iloc[0]["category"] == "C1"
    assert "C2" not in series_df["category"].tolist()

    # S2 is tracked in cleaning report
    missing_series_keys = [
        (item.category, item.warehouse) for item in cleaning_report.missing_date_by_series
    ]
    assert ("C2", "W2") in missing_series_keys

    # Output audit detects S2 as absent
    output_keys = set(zip(meta_df["category"], meta_df["warehouse"], strict=False))
    absent = [s for s in missing_series_keys if s not in output_keys]
    assert absent == [("C2", "W2")]


# 15. Undated share and flag computation
def test_undated_share_and_flag_computation() -> None:
    dates = pd.date_range("2016-12-05", periods=5, freq="B")
    series_records = [
        {"category": "C1", "warehouse": "W1", "date": dates[0], "demand_net": 10, "demand": 10},
        {"category": "C2", "warehouse": "W2", "date": dates[0], "demand_net": 10, "demand": 10},
    ]
    series_df = pd.DataFrame(series_records)

    clean_records: list[dict[str, Any]] = []
    for _ in range(100):
        clean_records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[0], "demand_signed": 1}
        )
        clean_records.append(
            {"category": "C2", "warehouse": "W2", "date": dates[0], "demand_signed": 1}
        )
    clean_df = pd.DataFrame(clean_records)

    cleaning_report = CleaningReport(
        rows_read=212,
        dropped_missing_date=12,
        dropped_outside_window=0,
        clean_rows=200,
        clean_negative_rows=0,
        missing_date_signed_demand_total=0,
        missing_date_abs_demand_total=0,
        missing_date_negative_rows=0,
        missing_date_by_series=[
            MissingDateSeriesReport("C1", "W1", 10, 0, 0, 0),
            MissingDateSeriesReport("C2", "W2", 2, 0, 0, 0),
        ],
    )

    meta_df = compute_series_metadata(
        series_df,
        config=DataConfig(undated_flag_share=0.05, window_end="2016-12-09"),
        clean_df=clean_df,
        cleaning_report=cleaning_report,
    )
    s1_meta = meta_df[(meta_df["category"] == "C1") & (meta_df["warehouse"] == "W1")].iloc[0]
    s2_meta = meta_df[(meta_df["category"] == "C2") & (meta_df["warehouse"] == "W2")].iloc[0]

    expected_s1_share = 10 / 110
    assert abs(s1_meta["undated_share"] - expected_s1_share) < 1e-6
    assert bool(s1_meta["undated_flag"]) is True

    expected_s2_share = 2 / 102
    assert abs(s2_meta["undated_share"] - expected_s2_share) < 1e-6
    assert bool(s2_meta["undated_flag"]) is False


# 16. Undated flag behavior exactly at threshold (undated_share > 0.05)
def test_undated_flag_exactly_at_threshold() -> None:
    dates = pd.date_range("2016-12-05", periods=5, freq="B")
    series_records = [
        {"category": "C1", "warehouse": "W1", "date": dates[0], "demand_net": 10, "demand": 10},
        {"category": "C2", "warehouse": "W2", "date": dates[0], "demand_net": 10, "demand": 10},
    ]
    series_df = pd.DataFrame(series_records)

    # Series 1 (C1 x W1): 95 clean rows + 5 undated = 100 total -> share = 0.05
    # Series 2 (C2 x W2): 94 clean rows + 6 undated = 100 total -> share = 0.06
    clean_records: list[dict[str, Any]] = []
    for _ in range(95):
        clean_records.append(
            {"category": "C1", "warehouse": "W1", "date": dates[0], "demand_signed": 1}
        )
    for _ in range(94):
        clean_records.append(
            {"category": "C2", "warehouse": "W2", "date": dates[0], "demand_signed": 1}
        )
    clean_df = pd.DataFrame(clean_records)

    cleaning_report = CleaningReport(
        rows_read=200,
        dropped_missing_date=11,
        dropped_outside_window=0,
        clean_rows=189,
        clean_negative_rows=0,
        missing_date_signed_demand_total=0,
        missing_date_abs_demand_total=0,
        missing_date_negative_rows=0,
        missing_date_by_series=[
            MissingDateSeriesReport("C1", "W1", 5, 0, 0, 0),
            MissingDateSeriesReport("C2", "W2", 6, 0, 0, 0),
        ],
    )

    meta_df = compute_series_metadata(
        series_df,
        config=DataConfig(undated_flag_share=0.05, window_end="2016-12-09"),
        clean_df=clean_df,
        cleaning_report=cleaning_report,
    )
    s1_meta = meta_df[(meta_df["category"] == "C1") & (meta_df["warehouse"] == "W1")].iloc[0]
    s2_meta = meta_df[(meta_df["category"] == "C2") & (meta_df["warehouse"] == "W2")].iloc[0]

    # Exactly 0.05 -> undated_share > 0.05 is False
    assert abs(float(s1_meta["undated_share"]) - 0.05) < 1e-6
    assert bool(s1_meta["undated_flag"]) is False

    # Exactly 0.06 -> undated_share > 0.05 is True
    assert abs(float(s2_meta["undated_share"]) - 0.06) < 1e-6
    assert bool(s2_meta["undated_flag"]) is True


# 17. Pipeline determinism with shuffled cleaned input rows
def test_pipeline_determinism_shuffled_input(tmp_path: Path) -> None:
    dates = pd.date_range("2016-12-05", periods=5, freq="B")
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": dates[0],
            "demand_signed": 10,
        },
        {
            "product_code": "P2",
            "warehouse": "W1",
            "category": "C1",
            "date": dates[1],
            "demand_signed": 20,
        },
        {
            "product_code": "P3",
            "warehouse": "W2",
            "category": "C2",
            "date": dates[2],
            "demand_signed": 30,
        },
        {
            "product_code": "P4",
            "warehouse": "W2",
            "category": "C2",
            "date": dates[3],
            "demand_signed": -5,
        },
    ]
    clean_df = _make_clean_df(records)

    # Two differently shuffled row orders
    shuffled_1 = clean_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuffled_2 = clean_df.sample(frac=1.0, random_state=99).reset_index(drop=True)

    s1_df, m1_df, _ = build_series_tables(
        shuffled_1, config=DataConfig(window_start="2016-12-05", window_end="2016-12-09")
    )
    s2_df, m2_df, _ = build_series_tables(
        shuffled_2, config=DataConfig(window_start="2016-12-05", window_end="2016-12-09")
    )

    pd.testing.assert_frame_equal(s1_df, s2_df)
    pd.testing.assert_frame_equal(m1_df, m2_df)

    dir1 = tmp_path / "shuffled1"
    dir2 = tmp_path / "shuffled2"
    s1_path, m1_path = save_series_tables(s1_df, m1_df, dir1)
    s2_path, m2_path = save_series_tables(s2_df, m2_df, dir2)

    assert (
        hashlib.sha256(s1_path.read_bytes()).hexdigest()
        == hashlib.sha256(s2_path.read_bytes()).hexdigest()
    )
    assert (
        hashlib.sha256(m1_path.read_bytes()).hexdigest()
        == hashlib.sha256(m2_path.read_bytes()).hexdigest()
    )


# 17. PyArrow parquet schema and dtype verification
def test_parquet_pyarrow_schema_and_dtypes(tmp_path: Path) -> None:
    dates = pd.date_range("2016-12-05", periods=3, freq="B")
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": dates[0],
            "demand_signed": 10,
        },
    ]
    df = _make_clean_df(records)
    series_df, meta_df, _ = build_series_tables(
        df, config=DataConfig(window_start="2016-12-05", window_end="2016-12-09")
    )

    s_path, m_path = save_series_tables(series_df, meta_df, tmp_path)
    series_table = pq.read_table(s_path)
    meta_table = pq.read_table(m_path)

    # Verify series.parquet schema
    assert series_table.schema.field("category").type == pa.string()
    assert series_table.schema.field("warehouse").type == pa.string()
    assert series_table.schema.field("date").type == pa.timestamp("ns")
    assert series_table.schema.field("demand_net").type == pa.int64()
    assert series_table.schema.field("demand").type == pa.int64()

    # Verify series_meta.parquet schema
    assert meta_table.schema.field("category").type == pa.string()
    assert meta_table.schema.field("warehouse").type == pa.string()
    assert meta_table.schema.field("tier").type == pa.string()
    assert meta_table.schema.field("first_date").type == pa.timestamp("ns")
    assert meta_table.schema.field("last_date").type == pa.timestamp("ns")
    assert meta_table.schema.field("active_days").type == pa.int64()
    assert meta_table.schema.field("total_days").type == pa.int64()
    assert meta_table.schema.field("trailing_zero_days").type == pa.int64()
    assert meta_table.schema.field("negative_days").type == pa.int64()
    assert meta_table.schema.field("zero_days").type == pa.int64()
    assert meta_table.schema.field("undated_rows_dropped").type == pa.int64()
    assert meta_table.schema.field("undated_share").type == pa.float64()
    assert meta_table.schema.field("undated_flag").type == pa.bool_()


# 18. Save series tables produces bitwise-identical parquet files on reruns
def test_save_series_tables_deterministic_rerun(tmp_path: Path) -> None:
    dates = pd.date_range("2016-12-05", periods=5, freq="B")
    series_df = pd.DataFrame(
        [
            {"category": "C1", "warehouse": "W1", "date": dates[0], "demand_net": 10, "demand": 10},
            {"category": "C2", "warehouse": "W2", "date": dates[1], "demand_net": 20, "demand": 20},
        ]
    )
    meta_df = compute_series_metadata(series_df, config=DataConfig(window_end="2016-12-09"))

    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"

    s1_path, m1_path = save_series_tables(series_df, meta_df, dir1)
    s2_path, m2_path = save_series_tables(series_df, meta_df, dir2)

    s1_hash = hashlib.sha256(s1_path.read_bytes()).hexdigest()
    s2_hash = hashlib.sha256(s2_path.read_bytes()).hexdigest()
    assert s1_hash == s2_hash

    m1_hash = hashlib.sha256(m1_path.read_bytes()).hexdigest()
    m2_hash = hashlib.sha256(m2_path.read_bytes()).hexdigest()
    assert m1_hash == m2_hash


# 19. Verify series.parquet schema does not contain tier (cohort selection only in metadata)
def test_series_parquet_no_tier_column() -> None:
    dates = pd.date_range("2016-12-05", periods=2, freq="B")
    records = [
        {
            "product_code": "P1",
            "warehouse": "W1",
            "category": "C1",
            "date": dates[0],
            "demand_signed": 10,
        },
    ]
    df = _make_clean_df(records)
    series_df, meta_df, _ = build_series_tables(
        df, config=DataConfig(window_start="2016-12-05", window_end="2016-12-09")
    )
    assert "tier" not in series_df.columns
    assert list(series_df.columns) == SERIES_PARQUET_COLUMNS
    assert "tier" in meta_df.columns
    assert list(meta_df.columns) == SERIES_META_COLUMNS


# 20. Real-data integration test with anchored path via Path(__file__)
@pytest.mark.integration
def test_build_series_real_data_integration() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_csv = repo_root / "data" / "raw" / "Historical Product Demand.csv"
    if not raw_csv.is_file():
        pytest.skip(f"Raw data file not found at {raw_csv}")

    clean_df, cleaning_report = load_and_clean_csv(raw_csv)
    series_df, meta_df, overflow_report = build_series_tables(
        clean_df, cleaning_report=cleaning_report, config=DataConfig()
    )

    # 1. Total distinct series
    assert len(meta_df) == 94

    # 2. Total rows in series.parquet under D-012
    assert len(series_df) == 114897

    # 3. Date axis length
    date_s = cast(pd.Series, series_df["date"])
    unique_dates = date_s.unique()
    assert len(unique_dates) == 1305
    assert date_s.min() == pd.Timestamp("2012-01-02")
    assert date_s.max() == pd.Timestamp("2016-12-30")

    # 4. Overflow check and demand conservation
    assert overflow_report.dropped_records == 0
    assert overflow_report.dropped_net_demand == 0
    clean_signed_sum = int(cast(int, clean_df["demand_signed"].sum()))
    series_net_sum = int(cast(int, series_df["demand_net"].sum()))
    assert clean_signed_sum == series_net_sum == 5096047278

    # 5. Tiers: 41 Core, 22 Extended, 31 Sparse
    tier_counts = meta_df["tier"].value_counts().to_dict()
    assert tier_counts["core"] == 41
    assert tier_counts["extended"] == 22
    assert tier_counts["sparse"] == 31

    # 6. Negative net days count and series count
    series_net_demand = cast(pd.Series, series_df["demand_net"])
    meta_neg_days = cast(pd.Series, meta_df["negative_days"])
    neg_days_total = int(cast(int, (series_net_demand < 0).sum()))
    neg_series_total = int(cast(int, (meta_neg_days > 0).sum()))
    assert neg_days_total == 484
    assert neg_series_total == 78

    # 7. Exactly 6 early-ending series with trailing zero days > 30 (all in Whse_S)
    early_ending = cast(
        pd.DataFrame,
        cast(Any, meta_df[meta_df["trailing_zero_days"] > 30]).sort_values(
            by="trailing_zero_days", ascending=False
        ),
    )
    assert len(early_ending) == 6
    assert set(early_ending["warehouse"]) == {"Whse_S"}
    expected_early = {
        ("Category_025", "Whse_S"): 329,
        ("Category_002", "Whse_S"): 264,
        ("Category_004", "Whse_S"): 263,
        ("Category_010", "Whse_S"): 261,
        ("Category_016", "Whse_S"): 159,
        ("Category_013", "Whse_S"): 124,
    }
    for cat_val, whse_val, tz_days in early_ending[
        ["category", "warehouse", "trailing_zero_days"]
    ].itertuples(index=False):
        key = (str(cat_val), str(whse_val))
        assert expected_early[key] == tz_days

    # 8. Undated flag: exactly 1 series flagged (Category_019 x Whse_A)
    flagged = meta_df[meta_df["undated_flag"]]
    assert len(flagged) == 1
    assert flagged.iloc[0]["category"] == "Category_019"
    assert flagged.iloc[0]["warehouse"] == "Whse_A"
