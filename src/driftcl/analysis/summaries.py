"""Summary statistics, quantiles, and calendar breakdown (D-026 items 6, 7)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def quantile_summary(values: NDArray[np.float64]) -> dict[str, float]:
    """Compute distribution percentiles min, p10, p25, p50, p75, p90, max (D-026 item 7).

    Evaluated on finite values only. Raises ValueError if no finite values exist.
    """
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        raise ValueError("values contains no finite entries")

    q = np.percentile(fin, [0, 10, 25, 50, 75, 90, 100], method="linear")
    return {
        "min": float(q[0]),
        "p10": float(q[1]),
        "p25": float(q[2]),
        "p50": float(q[3]),
        "p75": float(q[4]),
        "p90": float(q[5]),
        "max": float(q[6]),
    }


def top_k_share(values: NDArray[np.float64], k: int = 3) -> float:
    """Compute share of sum contributed by k largest finite values (D-026 item 7).

    Raises ValueError if sum is 0 or k < 1 or no finite values exist.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        raise ValueError("values contains no finite entries")

    total_sum = float(np.sum(fin))
    if total_sum == 0.0:
        raise ValueError("Sum of finite values is 0")

    sorted_desc = np.sort(fin)[::-1]
    top_sum = float(np.sum(sorted_desc[:k]))
    return top_sum / total_sum


def win_counts(
    mae_a: NDArray[np.float64],
    mae_b: NDArray[np.float64],
    include: NDArray[np.bool_],
) -> tuple[int, int, int]:
    """Count pairwise wins (a_lower, b_lower, ties) on included series (D-026 item 7).

    Strict comparisons over included series with finite values.
    """
    a = np.asarray(mae_a, dtype=np.float64)
    b = np.asarray(mae_b, dtype=np.float64)
    inc = np.asarray(include, dtype=np.bool_)
    if a.shape != b.shape or a.shape != inc.shape:
        raise ValueError(f"Shape mismatch: {a.shape}, {b.shape}, {inc.shape}")

    a_lower = 0
    b_lower = 0
    ties = 0

    for i in range(len(a)):
        if not inc[i]:
            continue
        val_a = a[i]
        val_b = b[i]
        if not math.isfinite(val_a) or not math.isfinite(val_b):
            continue
        if val_a < val_b:
            a_lower += 1
        elif val_b < val_a:
            b_lower += 1
        else:
            ties += 1

    return (a_lower, b_lower, ties)


def yearly_macro_mase(
    abs_err: NDArray[np.float64],
    tick_years: NDArray[np.integer[Any]],
    include: NDArray[np.bool_],
    scale: NDArray[np.float64],
    years: Sequence[int],
) -> dict[int, tuple[float, int]]:
    """Compute per-year macro-MASE and series count over included series (D-026 item 6).

    For each year, calculates macro-MASE over included series having at least one valid tick
    in that year, and the number of series used (NaN, 0 if none).
    """
    T, S = abs_err.shape
    ty = np.asarray(tick_years)
    if ty.shape != (T,):
        raise ValueError(f"tick_years shape {ty.shape} does not match ticks {T}")
    inc = np.asarray(include, dtype=np.bool_)
    if inc.shape != (S,):
        raise ValueError(f"include shape {inc.shape} does not match series count {S}")
    sc = np.asarray(scale, dtype=np.float64)
    if sc.shape != (S,):
        raise ValueError(f"scale shape {sc.shape} does not match series count {S}")

    result: dict[int, tuple[float, int]] = {}
    for yr in years:
        year_mask = ty == yr
        if not np.any(year_mask):
            result[yr] = (float("nan"), 0)
            continue

        abs_err_yr = abs_err[year_mask, :]
        mase_vals: list[float] = []

        for s in range(S):
            if not inc[s]:
                continue
            scale_s = float(sc[s])
            if not math.isfinite(scale_s) or scale_s <= 0.0:
                continue
            col = abs_err_yr[:, s]
            fin = col[~np.isnan(col)]
            if fin.size == 0:
                continue
            mae_s = float(np.mean(fin))
            mase_vals.append(mae_s / scale_s)

        if mase_vals:
            result[yr] = (float(np.mean(mase_vals)), len(mase_vals))
        else:
            result[yr] = (float("nan"), 0)

    return result
