"""Analysis panels, absolute error matrices, and series metadata (D-026 items 2, 4)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from driftcl.evaluation.metrics import SeriesMetrics

SeriesKey: TypeAlias = tuple[str, str]


@dataclass(frozen=True)
class SeriesInfo:
    """Pre-evaluation properties and inclusion flags per series (D-026 items 2, 4)."""

    series_ids: tuple[SeriesKey, ...]
    tiers: tuple[str, ...]
    scale: NDArray[np.float64]
    mae_included: NDArray[np.bool_]
    mase_included: NDArray[np.bool_]
    volume: NDArray[np.float64]


def build_abs_error_matrix(
    forecasts: pd.DataFrame,
    ticks: Sequence[int],
    series_ids: Sequence[SeriesKey],
) -> NDArray[np.float64]:
    """Build a (T, S) absolute error matrix indexed by ticks and series (D-026 items 2, 4).

    Cell is abs(y_true - y_pred) for rows with scored == True, else NaN.
    Raises ValueError on duplicate (tick, category, warehouse) rows, on a row
    whose tick or series is not in the given index, and on a scored row with non-finite y_pred.
    """
    req_cols = {"tick", "category", "warehouse", "y_true", "y_pred", "scored"}
    missing = req_cols - set(forecasts.columns)
    if missing:
        raise ValueError(f"forecasts DataFrame missing required columns: {sorted(missing)}")

    if forecasts.duplicated(subset=["tick", "category", "warehouse"]).any():
        raise ValueError("Duplicate (tick, category, warehouse) row found in forecasts DataFrame")

    tick_to_idx = {int(t): i for i, t in enumerate(ticks)}
    series_to_idx = {(str(s[0]), str(s[1])): j for j, s in enumerate(series_ids)}

    scored_mask = forecasts["scored"].to_numpy(dtype=bool)
    scored_y_pred = forecasts["y_pred"].to_numpy(dtype=np.float64)[scored_mask]
    if not np.all(np.isfinite(scored_y_pred)):
        raise ValueError("Scored row with non-finite y_pred found in forecasts DataFrame")

    # Validate that all rows have tick and series in index
    for t_val, c_val, w_val in zip(
        forecasts["tick"], forecasts["category"], forecasts["warehouse"], strict=True
    ):
        if int(t_val) not in tick_to_idx:
            raise ValueError(f"Tick {t_val} not in given ticks index")
        sid = (str(c_val), str(w_val))
        if sid not in series_to_idx:
            raise ValueError(f"Series {sid} not in given series_ids index")

    mat = np.full((len(ticks), len(series_ids)), np.nan, dtype=np.float64)

    scored_df = forecasts[scored_mask]
    if not scored_df.empty:
        row_indices = [tick_to_idx[int(t)] for t in scored_df["tick"]]
        col_indices = [
            series_to_idx[(str(c), str(w))]
            for c, w in zip(scored_df["category"], scored_df["warehouse"], strict=True)
        ]
        errs = np.abs(
            np.asarray(scored_df["y_true"], dtype=np.float64)
            - np.asarray(scored_df["y_pred"], dtype=np.float64)
        )
        mat[row_indices, col_indices] = errs

    return mat


def assert_same_valid_pattern(matrices: Mapping[str, NDArray[np.float64]]) -> None:
    """Verify that all matrices have identical shapes and NaN patterns (D-026 item 4).

    Raises ValueError if the mapping is empty, if any two shapes differ, or if any
    NaN pattern differs from the first one. The error message names the first offending key.
    """
    if not matrices:
        raise ValueError("matrices mapping must not be empty")

    items = list(matrices.items())
    first_key, first_mat = items[0]
    shape0 = first_mat.shape
    nan_mask0 = np.isnan(first_mat)

    for k, m in items[1:]:
        if m.shape != shape0:
            raise ValueError(
                f"Matrix '{k}' shape {m.shape} does not match '{first_key}' shape {shape0}"
            )
        if not np.array_equal(np.isnan(m), nan_mask0):
            raise ValueError(f"Matrix '{k}' has differing NaN pattern from '{first_key}'")


def average_abs_errors(matrices: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Elementwise mean over seed error matrices with identical NaN patterns (D-026 item 4).

    Raises ValueError if the sequence is empty, shapes differ, or NaN patterns differ.
    """
    if len(matrices) == 0:
        raise ValueError("matrices sequence must not be empty")

    shape0 = matrices[0].shape
    nan_mask0 = np.isnan(matrices[0])

    for i, m in enumerate(matrices[1:], start=1):
        if m.shape != shape0:
            raise ValueError(f"Matrix at index {i} shape {m.shape} does not match {shape0}")
        if not np.array_equal(np.isnan(m), nan_mask0):
            raise ValueError(f"Matrix at index {i} has differing NaN pattern from index 0")

    stacked = np.stack(matrices, axis=0)
    return np.mean(stacked, axis=0)


def build_series_info(
    per_series: Sequence[SeriesMetrics],
    series_ids: Sequence[SeriesKey],
    tiers: Mapping[SeriesKey, str],
    history_by_series: Mapping[SeriesKey, NDArray[np.float64]],
) -> SeriesInfo:
    """Extract SeriesInfo and inclusion flags directly from official SeriesMetrics.

    Implements D-026 items 2, 4. Inclusion comes ONLY from the SeriesMetrics of the official scorer:
    mae_included = not series_excluded; mase_included = not series_excluded and not mase_excluded;
    scale = mase_scale. volume = mean of the pre-evaluation history (NaN if empty).
    Raises ValueError if a series in series_ids is missing from per_series, tiers, or history.
    """
    sm_map: dict[SeriesKey, SeriesMetrics] = {}
    for sm in per_series:
        if isinstance(sm.series_id, tuple):
            sid: SeriesKey = (str(sm.series_id[0]), str(sm.series_id[1]))
            sm_map[sid] = sm

    S = len(series_ids)
    tier_list: list[str] = []
    scale_arr = np.full(S, np.nan, dtype=np.float64)
    mae_inc = np.zeros(S, dtype=np.bool_)
    mase_inc = np.zeros(S, dtype=np.bool_)
    vol_arr = np.full(S, np.nan, dtype=np.float64)

    for i, sid in enumerate(series_ids):
        norm_sid = (str(sid[0]), str(sid[1]))
        if norm_sid not in sm_map:
            raise ValueError(f"Series {norm_sid} missing from per_series metrics")
        if norm_sid not in tiers:
            raise ValueError(f"Series {norm_sid} missing from tiers mapping")
        if norm_sid not in history_by_series:
            raise ValueError(f"Series {norm_sid} missing from history_by_series mapping")

        sm = sm_map[norm_sid]
        tier_list.append(tiers[norm_sid])
        scale_val = sm.mase_scale
        scale_arr[i] = scale_val if math.isfinite(scale_val) else np.nan
        mae_inc[i] = not sm.series_excluded
        mase_inc[i] = (not sm.series_excluded) and (not sm.mase_excluded)

        hist = history_by_series[norm_sid]
        if hist.size > 0:
            vol_arr[i] = float(np.mean(hist))
        else:
            vol_arr[i] = np.nan

    return SeriesInfo(
        series_ids=tuple(series_ids),
        tiers=tuple(tier_list),
        scale=scale_arr,
        mae_included=mae_inc,
        mase_included=mase_inc,
        volume=vol_arr,
    )


def tier_mask(info: SeriesInfo, tier: str) -> NDArray[np.bool_]:
    """Return boolean mask of series belonging to tier, or all True for 'all' (D-026 items 2, 4)."""
    if tier == "all":
        return np.ones(len(info.series_ids), dtype=np.bool_)
    return np.array([t == tier for t in info.tiers], dtype=np.bool_)
