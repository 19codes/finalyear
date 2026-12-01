"""Moving-block bootstrap, paired differences, and rank statistics (D-026 items 5, 7, 8)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def make_block_weights(
    n_ticks: int,
    block_length: int,
    n_resamples: int,
    rng: np.random.Generator,
) -> NDArray[np.int32]:
    """Generate moving-block bootstrap integer weights shape (B, T) (D-026 item 5).

    Algorithm EXACTLY (pre-registered):
    n_blocks = ceil(n_ticks / block_length);
    starts = rng.integers(0, n_ticks - block_length + 1, size=(n_resamples, n_blocks));
    resampled tick sequence of a row is concatenation of [start, start + block_length)
    for its blocks, truncated to n_ticks; weights[row, t] = number of times tick index t occurs.
    Raises ValueError if block_length < 1 or block_length > n_ticks or n_resamples < 1.
    """
    if n_ticks < 1:
        raise ValueError(f"n_ticks must be >= 1, got {n_ticks}")
    if block_length < 1:
        raise ValueError(f"block_length must be >= 1, got {block_length}")
    if block_length > n_ticks:
        raise ValueError(f"block_length ({block_length}) cannot exceed n_ticks ({n_ticks})")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    n_blocks = math.ceil(n_ticks / block_length)
    starts = rng.integers(0, n_ticks - block_length + 1, size=(n_resamples, n_blocks))

    block_offsets = np.arange(block_length, dtype=np.int32)
    ticks_matrix = starts[:, :, None] + block_offsets[None, None, :]
    ticks_flat = ticks_matrix.reshape(n_resamples, -1)
    resampled_ticks = ticks_flat[:, :n_ticks]

    weights = np.zeros((n_resamples, n_ticks), dtype=np.int32)
    row_idx = np.repeat(np.arange(n_resamples, dtype=np.int32), n_ticks)
    col_idx = resampled_ticks.reshape(-1)
    np.add.at(weights, (row_idx, col_idx), 1)

    return weights


def weighted_series_mae(
    abs_err: NDArray[np.float64],
    weights: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Compute resampled series MAE via vectorised matrix multiplication (D-026 item 5).

    abs_err has shape (T, S); weights has shape (B, T).
    Returns (B, S): per series sum(w * err over valid ticks) / sum(w over valid ticks);
    NaN where the weight sum is 0. Vectorised without Python loops over resamples.
    """
    if abs_err.ndim != 2:
        raise ValueError(f"abs_err must be 2D array, got shape {abs_err.shape}")
    if weights.ndim != 2:
        raise ValueError(f"weights must be 2D array, got shape {weights.shape}")
    T, S = abs_err.shape
    B, Tw = weights.shape
    if Tw != T:
        raise ValueError(f"Tick dimension mismatch: abs_err has {T} ticks, weights has {Tw}")

    valid_mask = ~np.isnan(abs_err)
    err_zero = np.where(valid_mask, abs_err, 0.0)

    numer = weights.astype(np.float64) @ err_zero
    denom = weights.astype(np.float64) @ valid_mask.astype(np.float64)

    out = np.full((B, S), np.nan, dtype=np.float64)
    np.divide(numer, denom, out=out, where=(denom > 0))
    return out


def macro_metric_point(
    abs_err: NDArray[np.float64],
    include: NDArray[np.bool_],
    scale: NDArray[np.float64] | None = None,
) -> float:
    """Compute unweighted macro point estimate (MAE or MASE) over included series.

    Implements D-026 items 2, 4, 5. Unweighted point estimate: mean over included series
    of (series MAE / scale if scale is given else series MAE). Series with no valid tick
    are skipped. When scale is given, series with scale <= 0.0 or non-finite are treated as
    not included before division. Matches evaluate_cohort's macro_mae (scale None) and
    macro_mase (scale given).
    """
    if abs_err.ndim != 2:
        raise ValueError(f"abs_err must be 2D array, got shape {abs_err.shape}")
    T, S = abs_err.shape
    if include.shape != (S,):
        raise ValueError(f"include shape {include.shape} does not match series count {S}")
    if scale is not None and scale.shape != (S,):
        raise ValueError(f"scale shape {scale.shape} does not match series count {S}")

    if scale is not None:
        valid_scale = np.isfinite(scale) & (scale > 0.0)
        eff_include = include & valid_scale
    else:
        eff_include = include

    series_vals: list[float] = []
    for s in range(S):
        if not eff_include[s]:
            continue
        col = abs_err[:, s]
        valid = col[~np.isnan(col)]
        if valid.size == 0:
            continue
        s_mae = float(np.mean(valid))
        if scale is not None:
            series_vals.append(s_mae / float(scale[s]))
        else:
            series_vals.append(s_mae)

    if not series_vals:
        return float("nan")
    return float(np.mean(series_vals))


def macro_metric_samples(
    series_mae: NDArray[np.float64],
    include: NDArray[np.bool_],
    scale: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute per-resample macro metric samples across included, finite series (D-026 item 5).

    series_mae has shape (B, S). For each row, computes the mean over included series with a
    finite value (series with zero weight in that resample are dropped). When scale is given,
    series with scale <= 0.0 or non-finite are treated as not included before division.
    Raises ValueError if a row has no finite series.
    """
    if series_mae.ndim != 2:
        raise ValueError(f"series_mae must be 2D, got shape {series_mae.shape}")
    B, S = series_mae.shape
    if include.shape != (S,):
        raise ValueError(f"include shape {include.shape} does not match series count {S}")
    if scale is not None and scale.shape != (S,):
        raise ValueError(f"scale shape {scale.shape} does not match series count {S}")

    if scale is not None:
        valid_scale = np.isfinite(scale) & (scale > 0.0)
        eff_include = include & valid_scale
        safe_scale = np.where(valid_scale, scale, 1.0)
        scaled = series_mae / safe_scale[None, :]
    else:
        eff_include = include
        scaled = series_mae

    inc_mask = eff_include[None, :]
    finite_mask = np.isfinite(scaled) & inc_mask

    counts = np.sum(finite_mask, axis=1)
    zero_rows = np.where(counts == 0)[0]
    if zero_rows.size > 0:
        raise ValueError(f"Row {zero_rows[0]} has no finite included series in bootstrap resample")

    sum_vals = np.sum(np.where(finite_mask, scaled, 0.0), axis=1)
    return sum_vals / counts


def percentile_interval(
    samples: NDArray[np.float64],
    lower: float = 2.5,
    upper: float = 97.5,
) -> tuple[float, float]:
    """Compute empirical percentile interval (np.percentile, linear) (D-026 item 5).

    Raises ValueError on non-finite samples or empty input.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("samples array must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples array contains non-finite values")
    if lower < 0.0 or upper > 100.0 or lower > upper:
        raise ValueError(f"Invalid percentile bounds: lower={lower}, upper={upper}")

    low = float(np.percentile(arr, lower, method="linear"))
    high = float(np.percentile(arr, upper, method="linear"))
    return (low, high)


def paired_difference(
    samples_a: NDArray[np.float64],
    samples_b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute elementwise paired differences A minus B (D-026 item 5).

    Raises ValueError if shapes differ.
    """
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return a - b


def paired_macro_samples(
    abs_err_a: NDArray[np.float64],
    abs_err_b: NDArray[np.float64],
    weights: NDArray[np.int32],
    include: NDArray[np.bool_],
    scale: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Compute paired macro metric difference point estimate and bootstrap samples (D-026 item 5).

    Raises ValueError if shapes differ or if the NaN patterns of abs_err_a and abs_err_b differ.
    Returns (point, samples) where point = macro_metric_point(a) - macro_metric_point(b) and
    samples = macro_metric_samples(a) - macro_metric_samples(b).
    """
    if abs_err_a.shape != abs_err_b.shape:
        raise ValueError(
            f"Shape mismatch: abs_err_a {abs_err_a.shape} vs abs_err_b {abs_err_b.shape}"
        )
    if not np.array_equal(np.isnan(abs_err_a), np.isnan(abs_err_b)):
        raise ValueError("NaN patterns of abs_err_a and abs_err_b differ")

    point = macro_metric_point(abs_err_a, include, scale) - macro_metric_point(
        abs_err_b, include, scale
    )
    samples_a = macro_metric_samples(weighted_series_mae(abs_err_a, weights), include, scale)
    samples_b = macro_metric_samples(weighted_series_mae(abs_err_b, weights), include, scale)
    samples = samples_a - samples_b
    return (float(point), samples)


def _rankdata_1d(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute 1-based average fractional ranks for ties using pure numpy."""
    vals, inverse_indices, counts = np.unique(a, return_inverse=True, return_counts=True)
    cum_counts = np.cumsum(counts)
    avg_ranks = cum_counts - (counts - 1.0) / 2.0
    return avg_ranks[inverse_indices]


def spearman_rho(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Spearman rank correlation on pairs where both are finite (D-026 item 8).

    Returns NaN if fewer than 3 valid pairs or either rank vector is constant.
    Uses pure numpy with average ranks for ties.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    if xa.ndim != 1:
        raise ValueError(f"Expected 1D arrays, got shape {xa.shape}")

    valid_mask = np.isfinite(xa) & np.isfinite(ya)
    if np.sum(valid_mask) < 3:
        return float("nan")

    xv = xa[valid_mask]
    yv = ya[valid_mask]

    rx = _rankdata_1d(xv)
    ry = _rankdata_1d(yv)

    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    ss_x = float(np.sum(dx * dx))
    ss_y = float(np.sum(dy * dy))

    if ss_x == 0.0 or ss_y == 0.0:
        return float("nan")

    cov = float(np.sum(dx * dy))
    rho = cov / math.sqrt(ss_x * ss_y)
    return max(-1.0, min(1.0, rho))


def log_mae_ratio(
    mae_a: NDArray[np.float64],
    mae_b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute log(mae_a / mae_b), NaN where either is not finite or <= 0 (D-026 item 8)."""
    a = np.asarray(mae_a, dtype=np.float64)
    b = np.asarray(mae_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    valid = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    out[valid] = np.log(a[valid] / b[valid])
    return out


def spearman_rows(
    x: NDArray[np.float64],
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute Spearman rho of vector x against each row of values (D-026 item 8)."""
    if x.ndim != 1:
        raise ValueError(f"x must be 1D, got shape {x.shape}")
    if values.ndim != 2:
        raise ValueError(f"values must be 2D, got shape {values.shape}")
    B, S = values.shape
    if x.shape[0] != S:
        raise ValueError(f"x length {x.shape[0]} does not match values columns {S}")

    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        out[b] = spearman_rho(x, values[b])
    return out


def lower_volume_point(
    abs_err_a: NDArray[np.float64],
    abs_err_b: NDArray[np.float64],
    volume: NDArray[np.float64],
    include: NDArray[np.bool_],
) -> tuple[float, int, int]:
    """Evaluate Spearman rho between volume and log MAE ratio (D-026 item 8).

    Uses unweighted series MAE; candidate series restricted to include and finite volume.
    Dropped series = candidate series whose MAE ratio is NaN (e.g. zero or non-finite MAE).
    Returns (rho, n_used, n_dropped).
    """
    if abs_err_a.ndim != 2 or abs_err_b.ndim != 2:
        raise ValueError("abs_err_a and abs_err_b must be 2D arrays")
    T, S = abs_err_a.shape
    if abs_err_b.shape != (T, S):
        raise ValueError(
            f"Shape mismatch: abs_err_a {abs_err_a.shape} vs abs_err_b {abs_err_b.shape}"
        )
    if volume.shape != (S,):
        raise ValueError(f"volume shape {volume.shape} must match series count {S}")
    if include.shape != (S,):
        raise ValueError(f"include shape {include.shape} must match series count {S}")

    v_used: list[float] = []
    r_used: list[float] = []
    n_dropped = 0

    for s in range(S):
        if not include[s] or not math.isfinite(volume[s]):
            continue

        col_a = abs_err_a[:, s]
        fin_a = col_a[~np.isnan(col_a)]
        col_b = abs_err_b[:, s]
        fin_b = col_b[~np.isnan(col_b)]

        if fin_a.size == 0 or fin_b.size == 0:
            n_dropped += 1
            continue

        m_a = float(np.mean(fin_a))
        m_b = float(np.mean(fin_b))

        if m_a <= 0.0 or m_b <= 0.0 or not math.isfinite(m_a) or not math.isfinite(m_b):
            n_dropped += 1
            continue

        r_s = math.log(m_a / m_b)
        v_used.append(float(volume[s]))
        r_used.append(r_s)

    n_used = len(v_used)
    if n_used < 3:
        rho = float("nan")
    else:
        rho = spearman_rho(np.array(v_used, dtype=np.float64), np.array(r_used, dtype=np.float64))

    return (rho, n_used, n_dropped)


def lower_volume_samples(
    abs_err_a: NDArray[np.float64],
    abs_err_b: NDArray[np.float64],
    volume: NDArray[np.float64],
    include: NDArray[np.bool_],
    weights: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Compute bootstrap samples of Spearman rho between volume and log MAE ratio (D-026 item 8).

    Candidate series are those where include is True and volume is finite.
    In each resample, series MAEs are computed via weighted_series_mae,
    r = log_mae_ratio(mae_a, mae_b), and rho = spearman_rho(volume[candidates], r[candidates]).
    Returns an array of shape (B,); may contain NaN entries when fewer than 3 valid pairs exist.
    """
    if abs_err_a.ndim != 2 or abs_err_b.ndim != 2:
        raise ValueError("abs_err_a and abs_err_b must be 2D arrays")
    T, S = abs_err_a.shape
    if abs_err_b.shape != (T, S):
        raise ValueError(
            f"Shape mismatch: abs_err_a {abs_err_a.shape} vs abs_err_b {abs_err_b.shape}"
        )
    if volume.shape != (S,):
        raise ValueError(f"volume shape {volume.shape} must match series count {S}")
    if include.shape != (S,):
        raise ValueError(f"include shape {include.shape} must match series count {S}")
    if weights.ndim != 2:
        raise ValueError(f"weights must be 2D, got shape {weights.shape}")
    B, Tw = weights.shape
    if Tw != T:
        raise ValueError(f"Tick dimension mismatch: abs_err has {T} ticks, weights has {Tw}")

    candidates = include & np.isfinite(volume)
    v_cand = volume[candidates]

    mae_a = weighted_series_mae(abs_err_a, weights)
    mae_b = weighted_series_mae(abs_err_b, weights)
    r_all = log_mae_ratio(mae_a, mae_b)
    r_cand = r_all[:, candidates]

    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        out[b] = spearman_rho(v_cand, r_cand[b])

    return out
