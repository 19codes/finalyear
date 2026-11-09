from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import cast

import pandas as pd

REQUIRED_RAW_COLUMNS = [
    "Product_Code",
    "Warehouse",
    "Product_Category",
    "Date",
    "Order_Demand",
]


@dataclass(frozen=True)
class MissingDateSeriesReport:
    """Summary of missing-date rows dropped for one (category, warehouse) series (D-007)."""

    category: str
    warehouse: str
    dropped_rows: int
    signed_demand_total: int
    abs_demand_total: int
    negative_rows: int


@dataclass(frozen=True)
class CleaningReport:
    """Audit report of rows read, dropped, and negative counts across cleaning stages."""

    rows_read: int
    dropped_missing_date: int
    dropped_outside_window: int
    clean_rows: int
    clean_negative_rows: int
    missing_date_signed_demand_total: int
    missing_date_abs_demand_total: int
    missing_date_negative_rows: int
    missing_date_by_series: list[MissingDateSeriesReport]


def _empty_clean_dataframe() -> pd.DataFrame:
    """Build an empty cleaned DataFrame with standard column dtypes."""
    return pd.DataFrame(
        {
            "product_code": pd.Series(dtype="object"),
            "warehouse": pd.Series(dtype="object"),
            "category": pd.Series(dtype="object"),
            "date": pd.Series(dtype="datetime64[ns]"),
            "demand_signed": pd.Series(dtype="int64"),
        }
    )


def parse_order_demand(series: pd.Series) -> pd.Series:
    """Parse raw Order_Demand strings into signed 64-bit integers.

    Strips whitespace and parses parenthesized values like '(123)' as -123 and
    '100 ' as 100. Raises ValueError on any unparseable value (never silently coerces).
    Implements spec 5.1 and decisions D-008, D-009.
    """
    if series.empty:
        return pd.Series(dtype="int64")

    s = series.astype(str).str.strip()
    is_paren = s.str.startswith("(") & s.str.endswith(")")
    digits = s.where(~is_paren, s.str.slice(1, -1))

    # Reject non-digits via fullmatch to strictly match ASCII decimal digits
    # (rejects superscripts, commas, decimals, etc.)
    is_valid = digits.str.fullmatch(r"[0-9]+", na=False)
    if not bool(is_valid.all()):
        invalid_samples = s[~is_valid].head(5).tolist()
        raise ValueError(f"Unparseable Order_Demand values found: {invalid_samples}")

    vals = digits.astype("int64")
    vals = vals.where(~is_paren, -vals)
    return vals


def clean_demand_dataframe(
    df: pd.DataFrame,
    window_start: str | date = "2012-01-01",
    window_end: str | date = "2016-12-31",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean in-memory raw demand data and return a sorted table with an audit report.

    Implements decisions D-006 to D-011 and spec sections 5.1 and 5.2:
    - Strips whitespace from text columns.
    - Raises ValueError if product_code, warehouse, or category is empty after stripping.
    - Parses Order_Demand into signed int64, raising ValueError on unparseable values.
    - Identifies missing dates (empty string or 'NA'), dropping them without imputation (D-007)
      and recording per-series lost row and demand totals.
    - Parses dates with format %Y/%m/%d, raising ValueError on unparseable dates.
    - Filters to [window_start, window_end] (D-006).
    - Sorts output by [date, warehouse, category, product_code, demand_signed] (D-011).
    """
    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required raw columns: {missing_cols}")

    # Reset index to eliminate non-unique or misaligned index lookups
    df = df.reset_index(drop=True)

    rows_read = len(df)
    if rows_read == 0:
        report = CleaningReport(
            rows_read=0,
            dropped_missing_date=0,
            dropped_outside_window=0,
            clean_rows=0,
            clean_negative_rows=0,
            missing_date_signed_demand_total=0,
            missing_date_abs_demand_total=0,
            missing_date_negative_rows=0,
            missing_date_by_series=[],
        )
        return _empty_clean_dataframe(), report

    # Strip and validate text columns
    text_cols = {
        "Product_Code": "product_code",
        "Warehouse": "warehouse",
        "Product_Category": "category",
    }
    stripped_text: dict[str, pd.Series] = {}
    for raw_col, clean_name in text_cols.items():
        raw_series = cast(pd.Series, df[raw_col])
        stripped = raw_series.astype(str).str.strip()
        if bool((stripped == "").any()):
            raise ValueError(f"Empty or whitespace-only values in column: {clean_name}")
        stripped_text[clean_name] = stripped

    # Parse demand
    raw_demand = cast(pd.Series, df["Order_Demand"])
    parsed_demand = parse_order_demand(raw_demand)

    # Identify missing dates (D-007)
    raw_date = cast(pd.Series, df["Date"])
    date_str = raw_date.astype(str).str.strip()
    is_missing_date = raw_date.isna() | date_str.isin(["", "NA"])
    dropped_missing_date = int(is_missing_date.sum())

    # Build per-series missing date report
    missing_series_list: list[MissingDateSeriesReport] = []
    missing_signed_total = 0
    missing_abs_total = 0
    missing_neg_rows = 0

    if dropped_missing_date > 0:
        missing_demand = cast(pd.Series, parsed_demand.loc[is_missing_date])
        missing_signed_total = int(missing_demand.sum())
        missing_abs_demand = cast(pd.Series, missing_demand.abs())
        missing_abs_total = int(missing_abs_demand.sum())
        missing_neg_rows = int((missing_demand < 0).sum())

        temp_missing = pd.DataFrame(
            {
                "category": stripped_text["category"].loc[is_missing_date],
                "warehouse": stripped_text["warehouse"].loc[is_missing_date],
                "demand_signed": missing_demand,
                "demand_abs": missing_abs_demand,
                "is_neg": missing_demand < 0,
            }
        )
        agg_missing = (
            temp_missing.groupby(["category", "warehouse"], sort=True)
            .agg(
                dropped_rows=("demand_signed", "count"),
                signed_demand_total=("demand_signed", "sum"),
                abs_demand_total=("demand_abs", "sum"),
                negative_rows=("is_neg", "sum"),
            )
            .reset_index()
        )
        for cat_val, whse_val, drop_val, sign_val, abs_val, neg_val in agg_missing.itertuples(
            index=False
        ):
            missing_series_list.append(
                MissingDateSeriesReport(
                    category=str(cat_val),
                    warehouse=str(whse_val),
                    dropped_rows=int(drop_val),
                    signed_demand_total=int(sign_val),
                    abs_demand_total=int(abs_val),
                    negative_rows=int(neg_val),
                )
            )

    # Process valid dates
    valid_mask = ~is_missing_date
    if not bool(valid_mask.any()):
        report = CleaningReport(
            rows_read=rows_read,
            dropped_missing_date=dropped_missing_date,
            dropped_outside_window=0,
            clean_rows=0,
            clean_negative_rows=0,
            missing_date_signed_demand_total=missing_signed_total,
            missing_date_abs_demand_total=missing_abs_total,
            missing_date_negative_rows=missing_neg_rows,
            missing_date_by_series=missing_series_list,
        )
        return _empty_clean_dataframe(), report

    valid_date_strings = date_str[valid_mask]
    try:
        parsed_dates = cast(
            pd.Series,
            pd.to_datetime(valid_date_strings, format="%Y/%m/%d", errors="raise").astype(
                "datetime64[ns]"
            ),
        )
    except Exception as exc:
        raise ValueError(f"Unparseable Date values found: {exc}") from exc

    # Filter to date window (D-006)
    start_ts = pd.Timestamp(window_start)
    end_ts = pd.Timestamp(window_end)
    in_window_mask = (parsed_dates >= start_ts) & (parsed_dates <= end_ts)
    dropped_outside_window = int((~in_window_mask).sum())

    kept_indices = parsed_dates.loc[in_window_mask].index

    clean_df = pd.DataFrame(
        {
            "product_code": stripped_text["product_code"].loc[kept_indices],
            "warehouse": stripped_text["warehouse"].loc[kept_indices],
            "category": stripped_text["category"].loc[kept_indices],
            "date": parsed_dates.loc[kept_indices],
            "demand_signed": parsed_demand.loc[kept_indices],
        }
    )

    # Sort deterministically with stable tie-break (D-011)
    clean_df = clean_df.sort_values(
        by=["date", "warehouse", "category", "product_code", "demand_signed"],
        kind="stable",
        ignore_index=True,
    )

    clean_rows = len(clean_df)
    clean_demand_series = cast(pd.Series, clean_df["demand_signed"])
    clean_negative_rows = int((clean_demand_series < 0).sum())

    report = CleaningReport(
        rows_read=rows_read,
        dropped_missing_date=dropped_missing_date,
        dropped_outside_window=dropped_outside_window,
        clean_rows=clean_rows,
        clean_negative_rows=clean_negative_rows,
        missing_date_signed_demand_total=missing_signed_total,
        missing_date_abs_demand_total=missing_abs_total,
        missing_date_negative_rows=missing_neg_rows,
        missing_date_by_series=missing_series_list,
    )

    return clean_df, report


def load_and_clean_csv(
    csv_path: Path | str,
    window_start: str | date = "2012-01-01",
    window_end: str | date = "2016-12-31",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Read raw demand CSV with keep_default_na=False and return cleaned table + report."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw CSV file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return clean_demand_dataframe(df, window_start=window_start, window_end=window_end)
