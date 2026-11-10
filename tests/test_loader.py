from __future__ import annotations

from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from driftcl.data.loader import (
    REQUIRED_RAW_COLUMNS,
    clean_demand_dataframe,
    load_and_clean_csv,
    parse_order_demand,
)


def test_parse_order_demand_parentheses() -> None:
    raw = pd.Series(["(123)", "(1)", " (500) ", "(0)"])
    parsed = parse_order_demand(raw)
    assert parsed.tolist() == [-123, -1, -500, 0]
    assert pd.api.types.is_integer_dtype(parsed.dtype)


def test_parse_order_demand_positive_and_whitespace() -> None:
    raw = pd.Series(["100 ", " 200", "  300  ", "0"])
    parsed = parse_order_demand(raw)
    assert parsed.tolist() == [100, 200, 300, 0]
    assert pd.api.types.is_integer_dtype(parsed.dtype)


def test_parse_order_demand_unparseable_raises() -> None:
    # Extended unparseable list covering negative without parens, empty parens,
    # unclosed/unopened parens, commas, superscripts
    bad_values = [
        "abc",
        "(abc)",
        "",
        "--",
        "12.34",
        "(12.34)",
        "-5",
        "()",
        "(5",
        "5)",
        "1,000",
        "²",
    ]
    for bad in bad_values:
        with pytest.raises(ValueError, match="Unparseable Order_Demand"):
            parse_order_demand(pd.Series([bad]))


def test_clean_demand_dataframe_strips_text() -> None:
    df = pd.DataFrame(
        {
            "Product_Code": ["  Product_001  "],
            "Warehouse": [" Whse_A "],
            "Product_Category": ["  Category_001  "],
            "Date": [" 2012/5/10 "],
            "Order_Demand": [" 100 "],
        }
    )
    clean_df, report = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")
    assert clean_df.iloc[0]["product_code"] == "Product_001"
    assert clean_df.iloc[0]["warehouse"] == "Whse_A"
    assert clean_df.iloc[0]["category"] == "Category_001"
    assert clean_df.iloc[0]["demand_signed"] == 100
    assert report.clean_rows == 1


def test_clean_demand_dataframe_empty_required_text_raises() -> None:
    # Empty product_code
    df_empty_prod = pd.DataFrame(
        {
            "Product_Code": ["   "],
            "Warehouse": ["Whse_A"],
            "Product_Category": ["Category_001"],
            "Date": ["2012/1/1"],
            "Order_Demand": ["100"],
        }
    )
    with pytest.raises(ValueError, match="Empty or whitespace-only values in column: product_code"):
        clean_demand_dataframe(df_empty_prod, "2012-01-01", "2016-12-31")

    # Empty warehouse
    df_empty_whse = pd.DataFrame(
        {
            "Product_Code": ["Product_001"],
            "Warehouse": [""],
            "Product_Category": ["Category_001"],
            "Date": ["2012/1/1"],
            "Order_Demand": ["100"],
        }
    )
    with pytest.raises(ValueError, match="Empty or whitespace-only values in column: warehouse"):
        clean_demand_dataframe(df_empty_whse, "2012-01-01", "2016-12-31")

    # Empty category
    df_empty_cat = pd.DataFrame(
        {
            "Product_Code": ["Product_001"],
            "Warehouse": ["Whse_A"],
            "Product_Category": ["\t"],
            "Date": ["2012/1/1"],
            "Order_Demand": ["100"],
        }
    )
    with pytest.raises(ValueError, match="Empty or whitespace-only values in column: category"):
        clean_demand_dataframe(df_empty_cat, "2012-01-01", "2016-12-31")


def test_missing_required_column_raises() -> None:
    base_dict = {
        "Product_Code": ["Product_001"],
        "Warehouse": ["Whse_A"],
        "Product_Category": ["Category_001"],
        "Date": ["2012/1/1"],
        "Order_Demand": ["100"],
    }
    for col in REQUIRED_RAW_COLUMNS:
        incomplete_dict = {k: v for k, v in base_dict.items() if k != col}
        incomplete_df = pd.DataFrame(incomplete_dict)
        with pytest.raises(ValueError, match=f"Missing required raw columns.*{col}"):
            clean_demand_dataframe(incomplete_df, "2012-01-01", "2016-12-31")


def test_unparseable_date_raises() -> None:
    df_bad_date = pd.DataFrame(
        {
            "Product_Code": ["Product_001"],
            "Warehouse": ["Whse_A"],
            "Product_Category": ["Category_001"],
            "Date": ["2012/13/45"],
            "Order_Demand": ["100"],
        }
    )
    with pytest.raises(ValueError, match="Unparseable Date values found"):
        clean_demand_dataframe(df_bad_date, "2012-01-01", "2016-12-31")


def test_date_window_boundaries() -> None:
    df = pd.DataFrame(
        {
            "Product_Code": [f"Product_{i:03d}" for i in range(5)],
            "Warehouse": ["Whse_A"] * 5,
            "Product_Category": ["Category_001"] * 5,
            "Date": [
                "2011/12/31",  # Before start (drop)
                "2012/1/1",  # Boundary start (keep)
                "2014/6/15",  # Mid-window (keep)
                "2016/12/31",  # Boundary end (keep)
                "2017/1/1",  # After end (drop)
            ],
            "Order_Demand": ["10", "20", "30", "40", "50"],
        }
    )
    clean_df, report = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")
    assert report.rows_read == 5
    assert report.dropped_outside_window == 2
    assert report.clean_rows == 3
    dates_col = cast(pd.Series, clean_df["date"])
    assert set(dates_col.dt.strftime("%Y-%m-%d")) == {
        "2012-01-01",
        "2014-06-15",
        "2016-12-31",
    }


def test_dropped_row_counts_and_arithmetic_invariant() -> None:
    df = pd.DataFrame(
        {
            "Product_Code": [f"Product_{i:03d}" for i in range(7)],
            "Warehouse": ["Whse_A"] * 7,
            "Product_Category": ["Category_001"] * 7,
            "Date": [
                "",  # Missing
                "NA",  # Missing
                "2011/5/1",  # Outside
                "2012/5/1",  # Clean pos
                "2013/5/1",  # Clean neg
                "2016/12/31",  # Clean pos
                "2017/2/1",  # Outside
            ],
            "Order_Demand": ["(10)", "20", "30", "40", "(50)", "60", "70"],
        }
    )
    clean_df, report = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")
    assert report.rows_read == 7
    assert report.dropped_missing_date == 2
    assert report.dropped_outside_window == 2
    assert report.clean_rows == 3
    assert report.clean_negative_rows == 1
    assert report.rows_read == (
        report.clean_rows + report.dropped_missing_date + report.dropped_outside_window
    )
    assert len(clean_df) == report.clean_rows
    demand_col = cast(pd.Series, clean_df["demand_signed"])
    assert int((demand_col < 0).sum()) == report.clean_negative_rows


def test_missing_date_per_series_report() -> None:
    df = pd.DataFrame(
        {
            "Product_Code": [f"Product_{i:03d}" for i in range(5)],
            "Warehouse": ["Whse_A", "Whse_A", "Whse_B", "Whse_B", "Whse_A"],
            "Product_Category": [
                "Category_001",
                "Category_001",
                "Category_002",
                "Category_002",
                "Category_001",
            ],
            "Date": ["", "NA", "", "2013/1/1", "2014/1/1"],
            "Order_Demand": ["(100)", "300", "(50)", "10", "20"],
        }
    )
    _, report = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")
    assert report.dropped_missing_date == 3
    assert report.missing_date_signed_demand_total == 150  # -100 + 300 - 50 = 150
    assert report.missing_date_abs_demand_total == 450  # 100 + 300 + 50 = 450
    assert report.missing_date_negative_rows == 2  # -100 and -50

    by_series = {(rep.category, rep.warehouse): rep for rep in report.missing_date_by_series}
    assert ("Category_001", "Whse_A") in by_series
    s1 = by_series[("Category_001", "Whse_A")]
    assert s1.dropped_rows == 2
    assert s1.signed_demand_total == 200  # -100 + 300
    assert s1.abs_demand_total == 400
    assert s1.negative_rows == 1

    assert ("Category_002", "Whse_B") in by_series
    s2 = by_series[("Category_002", "Whse_B")]
    assert s2.dropped_rows == 1
    assert s2.signed_demand_total == -50
    assert s2.abs_demand_total == 50
    assert s2.negative_rows == 1


def test_sort_tie_break_exact_order() -> None:
    """Rows that tie on date, warehouse, category differ only in product_code,

    plus rows that also tie on product_code differ only in demand_signed, plus two categories.
    Asserts exact full expected row order.
    """
    df = pd.DataFrame(
        {
            "Product_Code": ["Product_B", "Product_A", "Product_A", "Product_A", "Product_C"],
            "Warehouse": ["Whse_A", "Whse_A", "Whse_A", "Whse_A", "Whse_A"],
            "Product_Category": [
                "Category_002",  # Different category
                "Category_001",  # Product_A demand 50
                "Category_001",  # Product_A demand -20
                "Category_001",  # Product_A demand 100
                "Category_001",  # Product_C demand 10 (different product)
            ],
            "Date": ["2012/1/1"] * 5,
            "Order_Demand": ["10", "50", "(20)", "100", "10"],
        }
    )
    clean_df, _ = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")

    # Expected order:
    # 1. Category_001, Prod_A, demand -20
    # 2. Category_001, Prod_A, demand 50
    # 3. Category_001, Prod_A, demand 100
    # 4. Category_001, Prod_C, demand 10
    # 5. Category_002, Prod_B, demand 10
    expected_tuples = [
        ("Product_A", "Whse_A", "Category_001", pd.Timestamp("2012-01-01"), -20),
        ("Product_A", "Whse_A", "Category_001", pd.Timestamp("2012-01-01"), 50),
        ("Product_A", "Whse_A", "Category_001", pd.Timestamp("2012-01-01"), 100),
        ("Product_C", "Whse_A", "Category_001", pd.Timestamp("2012-01-01"), 10),
        ("Product_B", "Whse_A", "Category_002", pd.Timestamp("2012-01-01"), 10),
    ]
    # Check exact row order
    assert [
        (p, w, c, d, s) for p, w, c, d, s in clean_df.itertuples(index=False)
    ] == expected_tuples


def test_sort_tie_break_warehouse_only() -> None:
    """Two rows identical in date, category, product, demand differing only in warehouse.

    Whse_B is listed first in the input; asserts Whse_A is sorted first,
    and shuffling the input gives an identical frame.
    """
    df = pd.DataFrame(
        {
            "Product_Code": ["Product_001", "Product_001"],
            "Warehouse": ["Whse_B", "Whse_A"],
            "Product_Category": ["Category_001", "Category_001"],
            "Date": ["2012/1/1", "2012/1/1"],
            "Order_Demand": ["100", "100"],
        }
    )
    clean_df, _ = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")

    # Whse_A must come first
    assert clean_df.iloc[0]["warehouse"] == "Whse_A"
    assert clean_df.iloc[1]["warehouse"] == "Whse_B"

    # Shuffling (reversing input rows) must produce the exact same result
    shuffled = df.iloc[::-1].reset_index(drop=True)
    clean_shuffled, _ = clean_demand_dataframe(shuffled, "2012-01-01", "2016-12-31")
    pd.testing.assert_frame_equal(clean_df, clean_shuffled)


def test_sort_reverse_dates_and_warehouse_tie() -> None:
    """Rows on three dates listed in reverse chronological order with a warehouse tie.

    Asserts exact chronological output order with warehouse tie-break.
    """
    df = pd.DataFrame(
        {
            "Product_Code": ["Product_001"] * 4,
            "Warehouse": ["Whse_A", "Whse_B", "Whse_A", "Whse_A"],
            "Product_Category": ["Category_001"] * 4,
            "Date": ["2012/1/3", "2012/1/2", "2012/1/2", "2012/1/1"],
            "Order_Demand": ["100", "200", "150", "50"],
        }
    )
    clean_df, _ = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")

    expected_tuples = [
        ("Product_001", "Whse_A", "Category_001", pd.Timestamp("2012-01-01"), 50),
        ("Product_001", "Whse_A", "Category_001", pd.Timestamp("2012-01-02"), 150),
        ("Product_001", "Whse_B", "Category_001", pd.Timestamp("2012-01-02"), 200),
        ("Product_001", "Whse_A", "Category_001", pd.Timestamp("2012-01-03"), 100),
    ]

    assert [
        (p, w, c, d, s) for p, w, c, d, s in clean_df.itertuples(index=False)
    ] == expected_tuples


def test_shuffle_with_ties_multiple_seeds() -> None:
    """Deliberate ties on first 4 keys with varying demands shuffled under multiple seeds."""
    df = pd.DataFrame(
        {
            "Product_Code": ["Prod_001", "Prod_001", "Prod_001", "Prod_002", "Prod_002"],
            "Warehouse": ["Whse_A", "Whse_A", "Whse_A", "Whse_A", "Whse_A"],
            "Product_Category": ["Category_001"] * 5,
            "Date": ["2012/1/1"] * 5,
            "Order_Demand": ["100", "(50)", "200", "30", "(10)"],
        }
    )
    clean_base, rep_base = clean_demand_dataframe(df, "2012-01-01", "2016-12-31")

    for seed in [42, 123, 999]:
        shuffled = df.sample(frac=1.0, random_state=seed)
        clean_shuffled, rep_shuffled = clean_demand_dataframe(shuffled, "2012-01-01", "2016-12-31")
        pd.testing.assert_frame_equal(clean_base, clean_shuffled)
        assert rep_base == rep_shuffled


def test_non_unique_input_index() -> None:
    """Non-unique input index gives same output and report as clean index."""
    df_clean = pd.DataFrame(
        {
            "Product_Code": ["Prod_001", "Prod_002", "Prod_003"],
            "Warehouse": ["Whse_A", "Whse_A", "Whse_A"],
            "Product_Category": ["Category_001", "Category_001", "Category_001"],
            "Date": ["2012/1/1", "2012/1/2", "2012/1/3"],
            "Order_Demand": ["100", "200", "300"],
        },
        index=[0, 1, 2],
    )
    clean_expected, rep_expected = clean_demand_dataframe(df_clean, "2012-01-01", "2016-12-31")

    # Non-unique duplicate index
    df_duplicate_index = df_clean.copy()
    df_duplicate_index.index = pd.Index([0, 0, 1])

    clean_actual, rep_actual = clean_demand_dataframe(
        df_duplicate_index, "2012-01-01", "2016-12-31"
    )

    pd.testing.assert_frame_equal(clean_expected, clean_actual)
    assert rep_expected == rep_actual


def test_empty_and_all_dates_missing_typed_dataframe() -> None:
    # 1. Empty input
    empty_input = pd.DataFrame(columns=REQUIRED_RAW_COLUMNS)
    clean_empty, rep_empty = clean_demand_dataframe(empty_input, "2012-01-01", "2016-12-31")

    assert clean_empty.columns.tolist() == [
        "product_code",
        "warehouse",
        "category",
        "date",
        "demand_signed",
    ]
    assert len(clean_empty) == 0
    assert clean_empty["date"].dtype == "datetime64[ns]"
    assert clean_empty["demand_signed"].dtype == "int64"
    assert clean_empty["product_code"].dtype == "object"
    assert rep_empty.rows_read == 0
    assert rep_empty.clean_rows == 0

    # 2. All-dates-missing input
    all_missing_input = pd.DataFrame(
        {
            "Product_Code": ["Prod_001", "Prod_002"],
            "Warehouse": ["Whse_A", "Whse_A"],
            "Product_Category": ["Category_001", "Category_001"],
            "Date": ["", "NA"],
            "Order_Demand": ["100", "(50)"],
        }
    )
    clean_missing, rep_missing = clean_demand_dataframe(
        all_missing_input, "2012-01-01", "2016-12-31"
    )

    assert clean_missing.columns.tolist() == [
        "product_code",
        "warehouse",
        "category",
        "date",
        "demand_signed",
    ]
    assert len(clean_missing) == 0
    assert clean_missing["date"].dtype == "datetime64[ns]"
    assert clean_missing["demand_signed"].dtype == "int64"
    assert clean_missing["product_code"].dtype == "object"
    assert rep_missing.rows_read == 2
    assert rep_missing.dropped_missing_date == 2
    assert rep_missing.clean_rows == 0
    assert rep_missing.missing_date_signed_demand_total == 50


@pytest.mark.integration
def test_raw_csv_profile_integration() -> None:
    # Locate relative to repo root via Path(__file__)
    repo_root = Path(__file__).resolve().parent.parent
    raw_path = repo_root / "data" / "raw" / "Historical Product Demand.csv"
    if not raw_path.exists():
        pytest.skip(f"Raw CSV not found at {raw_path}")

    clean_df, report = load_and_clean_csv(raw_path, "2012-01-01", "2016-12-31")

    # Counts from docs/DATA_PROFILE.md and verified counts
    assert report.rows_read == 1_048_575
    assert report.dropped_missing_date == 11_239
    assert report.dropped_outside_window == 693
    assert report.clean_rows == 1_036_643
    assert report.clean_negative_rows == 5_859
    assert report.missing_date_signed_demand_total == 10_090
    assert report.missing_date_abs_demand_total == 11_159_390
    assert report.missing_date_negative_rows == 4_570
    assert len(report.missing_date_by_series) == 7

    assert len(clean_df) == 1_036_643
    assert clean_df.columns.tolist() == [
        "product_code",
        "warehouse",
        "category",
        "date",
        "demand_signed",
    ]

    # Dtype and null checks
    assert clean_df["date"].dtype == "datetime64[ns]"
    assert clean_df["demand_signed"].dtype == "int64"
    assert clean_df.isna().sum().sum() == 0

    # Output is sorted
    dates = cast(pd.Series, clean_df["date"])
    assert bool(dates.is_monotonic_increasing)
