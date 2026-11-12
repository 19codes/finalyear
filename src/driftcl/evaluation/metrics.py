"""Pure forecast evaluation metrics (MAE, RMSE, WAPE, MASE) and cohort aggregation.

Implements spec §8 and §12 #26, Rule 22 (`03-ml-invariants.md`), and decision D-016:
- Unitless WAPE ratio = sum(|y_true - y_pred|) / sum(|y_true|).
- Frozen pre-evaluation lag-5 seasonal-naive MASE scale without future leakage.
- Explicit NaN + exclusion flags and counts (never silently dropped or filled with 0.0).
- Per-series evaluation first, then macro and pooled cohort aggregations.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from driftcl.config import EvaluationConfig

SeriesKey: TypeAlias = tuple[str, str] | str


@dataclass(frozen=True)
class SeriesEvalInput:
    """Inputs required to evaluate forecast accuracy for a single series."""

    series_id: SeriesKey
    y_true: ArrayLike
    y_pred: ArrayLike
    history_y: ArrayLike | None = None
    mase_scale: float | None = None
    history_length: int | None = None
    eval_mask: ArrayLike | None = None
    include: bool = True
    exclusion_tag: str | None = None
    tier: str | None = None


@dataclass(frozen=True)
class SeriesMetrics:
    """Per-series metrics, sufficient statistics, and explicit exclusion flags."""

    series_id: SeriesKey
    tier: str | None
    n_eval: int
    history_length: int
    mae: float
    rmse: float
    wape: float
    mase: float
    mase_scale: float
    abs_error_sum: float
    sq_error_sum: float
    abs_actual_sum: float
    series_excluded: bool
    series_exclusion_reason: str | None
    wape_excluded: bool
    wape_exclusion_reason: str | None
    mase_excluded: bool
    mase_exclusion_reason: str | None


@dataclass(frozen=True)
class CohortMetrics:
    """Cohort-level macro and pooled summaries aggregated from per-series metrics."""

    selected_tiers: tuple[str, ...] | None
    n_series_input: int
    n_series_in_cohort: int
    n_series_outside_cohort: int
    n_series_valid_mae: int
    n_series_valid_wape: int
    n_series_valid_mase: int
    n_series_excluded: int
    n_wape_excluded: int
    n_mase_excluded: int
    macro_mae: float
    pooled_mae: float
    macro_rmse: float
    pooled_rmse: float
    pooled_wape: float
    macro_wape: float
    macro_mase: float
    macro_mase_median: float
    series_exclusion_counts: dict[str, int]
    wape_exclusion_counts: dict[str, int]
    mase_exclusion_counts: dict[str, int]
    per_series: tuple[SeriesMetrics, ...]


def _to_1d_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert array-like to a 1D float64 array and reject non-1D inputs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    return arr


def _prepare_eval_arrays(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    allow_empty: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate shapes, apply optional boolean mask, and check active entries for finiteness."""
    yt = _to_1d_float_array(y_true, "y_true")
    yp = _to_1d_float_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have identical shape, got {yt.shape} vs {yp.shape}"
        )

    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 1:
            raise ValueError(f"mask must be a 1D array, got shape {mask_arr.shape}")
        if mask_arr.dtype != np.bool_:
            raise ValueError(f"mask must have boolean dtype, got {mask_arr.dtype}")
        if mask_arr.shape != yt.shape:
            raise ValueError(
                f"mask must have identical shape to y_true, got {mask_arr.shape} vs {yt.shape}"
            )
        yt = yt[mask_arr]
        yp = yp[mask_arr]

    if yt.size == 0:
        if allow_empty:
            return yt, yp
        raise ValueError("Input arrays must be non-empty after masking")

    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("Unmasked y_true and y_pred must contain only finite values")

    return yt, yp


def _validate_scale(scale: float) -> float:
    """Validate that MASE scale is finite and non-negative."""
    scale_f = float(scale)
    if not math.isfinite(scale_f):
        raise ValueError(f"MASE scale must be finite, got {scale}")
    if scale_f < 0.0:
        raise ValueError(f"MASE scale must be non-negative, got {scale}")
    return scale_f


def mae(y_true: ArrayLike, y_pred: ArrayLike, *, mask: ArrayLike | None = None) -> float:
    """Compute Mean Absolute Error on active (unmasked) observations."""
    yt, yp = _prepare_eval_arrays(y_true, y_pred, mask=mask)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike, *, mask: ArrayLike | None = None) -> float:
    """Compute Root Mean Squared Error on active (unmasked) observations."""
    yt, yp = _prepare_eval_arrays(y_true, y_pred, mask=mask)
    return float(np.sqrt(np.mean(np.square(yt - yp))))


def wape(y_true: ArrayLike, y_pred: ArrayLike, *, mask: ArrayLike | None = None) -> float:
    """Compute unitless Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|).

    Returns NaN when sum(|y|) == 0.0 (including 0 / 0), never 0.0 or inf.
    """
    yt, yp = _prepare_eval_arrays(y_true, y_pred, mask=mask)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return float("nan")
    numer = float(np.sum(np.abs(yt - yp)))
    return numer / denom


def compute_mase_scale(
    history_y: ArrayLike,
    *,
    seasonal_period: int = 5,
    warmup_days: int | None = None,
) -> float:
    """Compute frozen pre-evaluation seasonal-naive MAE denominator for MASE.

    Leakage contract: `history_y` must end strictly before the first evaluated tick
    (for first evaluated tick t0, `history_y` ends at t0 - 1) and must start at the
    series' first record, never including zero-filled days before it (D-012).

    When `warmup_days` is provided, only the trailing `warmup_days` observations of
    `history_y` are used. Raises ValueError on short or non-finite history.
    """
    if seasonal_period < 1:
        raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}")
    if warmup_days is not None and warmup_days <= seasonal_period:
        raise ValueError(
            f"warmup_days ({warmup_days}) must be > seasonal_period ({seasonal_period})"
        )

    hist = _to_1d_float_array(history_y, "history_y")
    if hist.size == 0:
        raise ValueError("history_y length must be greater than seasonal_period, got 0")
    if not np.all(np.isfinite(hist)):
        raise ValueError("history_y must contain only finite values")

    window = hist[-warmup_days:] if warmup_days is not None and hist.size > warmup_days else hist
    if window.size <= seasonal_period:
        raise ValueError(
            f"history_y window length ({window.size}) must be greater than "
            f"seasonal_period ({seasonal_period})"
        )

    diffs = np.abs(window[seasonal_period:] - window[:-seasonal_period])
    return float(np.mean(diffs))


def mase(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    scale: float,
    mask: ArrayLike | None = None,
) -> float:
    """Compute Mean Absolute Scaled Error = MAE / scale.

    Returns NaN when scale == 0.0 (including 0 / 0), never 0.0 or inf.
    """
    scale_f = _validate_scale(scale)
    err_mae = mae(y_true, y_pred, mask=mask)
    if scale_f == 0.0:
        return float("nan")
    return err_mae / scale_f


def _resolve_history(
    series_input: SeriesEvalInput,
) -> tuple[NDArray[np.float64] | None, int | None]:
    """Validate optional history_y and history_length consistency."""
    hist_arr: NDArray[np.float64] | None = None
    if series_input.history_y is not None:
        hist_arr = _to_1d_float_array(series_input.history_y, "history_y")
        if hist_arr.size > 0 and not np.all(np.isfinite(hist_arr)):
            raise ValueError("history_y must contain only finite values")

    if series_input.history_length is not None:
        if series_input.history_length < 0:
            raise ValueError(
                f"history_length must be non-negative, got {series_input.history_length}"
            )
        if hist_arr is not None and hist_arr.size != series_input.history_length:
            raise ValueError(
                f"history_length ({series_input.history_length}) disagrees with "
                f"len(history_y) ({hist_arr.size})"
            )

    if hist_arr is not None:
        return hist_arr, int(hist_arr.size)
    return None, series_input.history_length


def _excluded_series_metrics(
    series_input: SeriesEvalInput,
    *,
    n_eval: int,
    history_length: int,
    reason: str,
) -> SeriesMetrics:
    """Construct a SeriesMetrics record when the entire series is excluded."""
    nan = float("nan")
    return SeriesMetrics(
        series_id=series_input.series_id,
        tier=series_input.tier,
        n_eval=n_eval,
        history_length=history_length,
        mae=nan,
        rmse=nan,
        wape=nan,
        mase=nan,
        mase_scale=nan,
        abs_error_sum=0.0,
        sq_error_sum=0.0,
        abs_actual_sum=0.0,
        series_excluded=True,
        series_exclusion_reason=reason,
        wape_excluded=True,
        wape_exclusion_reason=reason,
        mase_excluded=True,
        mase_exclusion_reason=reason,
    )


def evaluate_series(
    series_input: SeriesEvalInput,
    config: EvaluationConfig | None = None,
) -> SeriesMetrics:
    """Evaluate MAE, RMSE, WAPE, and MASE for a single series with exclusion accounting.

    Caller-excluded series (`include=False`) are returned immediately as excluded with
    `n_eval=0` (and `history_length=0`) without validating arrays or history.

    Leakage contract: `series_input.history_y` must end strictly before the first evaluated
    tick (for first evaluated tick t0, `history_y` ends at t0 - 1) and must start at the
    series' first record, never including zero-filled days before it (D-012).
    """
    if not series_input.include:
        reason = series_input.exclusion_tag or "caller_excluded"
        return _excluded_series_metrics(
            series_input,
            n_eval=0,
            history_length=0,
            reason=reason,
        )

    cfg = config or EvaluationConfig()
    yt, yp = _prepare_eval_arrays(
        series_input.y_true,
        series_input.y_pred,
        mask=series_input.eval_mask,
        allow_empty=True,
    )
    hist_arr, resolved_hist_len = _resolve_history(series_input)

    if series_input.mase_scale is not None:
        _validate_scale(series_input.mase_scale)

    n_eval = int(yt.size)

    if n_eval == 0:
        return _excluded_series_metrics(
            series_input,
            n_eval=0,
            history_length=0 if resolved_hist_len is None else resolved_hist_len,
            reason="empty_or_masked",
        )

    if resolved_hist_len is None:
        raise ValueError(
            "history_length is required when history_y is absent to enforce min_history_days"
        )

    errors = yt - yp
    abs_errors = np.abs(errors)
    abs_error_sum = float(np.sum(abs_errors))
    sq_error_sum = float(np.sum(np.square(errors)))
    abs_actual_sum = float(np.sum(np.abs(yt)))

    mae_val = abs_error_sum / n_eval
    rmse_val = math.sqrt(sq_error_sum / n_eval)

    short_reason: str | None = None
    if resolved_hist_len < cfg.min_history_days:
        short_reason = "insufficient_history"
    elif n_eval < cfg.min_eval_days:
        short_reason = "insufficient_eval_days"

    nan = float("nan")
    if short_reason is not None:
        wape_val = nan
        wape_excluded = True
        wape_reason: str | None = short_reason

        mase_scale_val = nan
        mase_val = nan
        mase_excluded = True
        mase_reason: str | None = short_reason
    else:
        if abs_actual_sum == 0.0:
            wape_val = nan
            wape_excluded = True
            wape_reason = "zero_demand"
        else:
            wape_val = abs_error_sum / abs_actual_sum
            wape_excluded = False
            wape_reason = None

        if series_input.mase_scale is not None:
            mase_scale_val = float(series_input.mase_scale)
        elif hist_arr is not None:
            mase_scale_val = compute_mase_scale(
                hist_arr,
                seasonal_period=cfg.mase_seasonal_period,
                warmup_days=cfg.mase_warmup_days,
            )
        else:
            raise ValueError(
                "mase_scale must be provided when history_y is absent and "
                "history_length >= min_history_days"
            )

        if mase_scale_val == 0.0:
            mase_val = nan
            mase_excluded = True
            mase_reason = "zero_scale"
        else:
            mase_val = mae_val / mase_scale_val
            mase_excluded = False
            mase_reason = None

    return SeriesMetrics(
        series_id=series_input.series_id,
        tier=series_input.tier,
        n_eval=n_eval,
        history_length=resolved_hist_len,
        mae=mae_val,
        rmse=rmse_val,
        wape=wape_val,
        mase=mase_val,
        mase_scale=mase_scale_val,
        abs_error_sum=abs_error_sum,
        sq_error_sum=sq_error_sum,
        abs_actual_sum=abs_actual_sum,
        series_excluded=False,
        series_exclusion_reason=None,
        wape_excluded=wape_excluded,
        wape_exclusion_reason=wape_reason,
        mase_excluded=mase_excluded,
        mase_exclusion_reason=mase_reason,
    )


def _count_reasons(reasons: Sequence[str | None]) -> dict[str, int]:
    """Count non-None exclusion reasons deterministically."""
    counts = Counter(r for r in reasons if r is not None)
    return dict(sorted(counts.items()))


def evaluate_cohort(
    series_inputs: Sequence[SeriesEvalInput],
    config: EvaluationConfig | None = None,
    *,
    tiers: Collection[str] | None = None,
) -> CohortMetrics:
    """Evaluate each series first, then compute macro and pooled cohort aggregates."""
    cfg = config or EvaluationConfig()
    seen_ids: set[SeriesKey] = set()
    for item in series_inputs:
        if item.series_id in seen_ids:
            raise ValueError(f"Duplicate series_id in cohort: {item.series_id!r}")
        seen_ids.add(item.series_id)

    selected_tiers: tuple[str, ...] | None = None
    if tiers is not None:
        if isinstance(tiers, (str, bytes)):
            raise ValueError("tiers must be a collection of tier names, not str or bytes")
        allowed_tiers = set(tiers)
        selected_tiers = tuple(sorted(allowed_tiers))
        in_cohort_inputs: list[SeriesEvalInput] = []
        for item in series_inputs:
            if item.tier is None:
                raise ValueError(
                    f"Series {item.series_id!r} must specify tier when filtering by tiers"
                )
            if item.tier in allowed_tiers:
                in_cohort_inputs.append(item)
        if series_inputs and not in_cohort_inputs:
            raise ValueError(f"Requested tiers {selected_tiers} matched no series")
    else:
        in_cohort_inputs = list(series_inputs)

    per_series = tuple(evaluate_series(item, config=cfg) for item in in_cohort_inputs)

    mae_valid = [s for s in per_series if not s.series_excluded]
    wape_valid = [s for s in per_series if not s.series_excluded and not s.wape_excluded]
    mase_valid = [s for s in per_series if not s.series_excluded and not s.mase_excluded]

    nan = float("nan")
    if mae_valid:
        total_eval = sum(s.n_eval for s in mae_valid)
        macro_mae = float(np.mean([s.mae for s in mae_valid]))
        pooled_mae = sum(s.abs_error_sum for s in mae_valid) / total_eval
        macro_rmse = float(np.mean([s.rmse for s in mae_valid]))
        pooled_rmse = math.sqrt(sum(s.sq_error_sum for s in mae_valid) / total_eval)
    else:
        macro_mae = nan
        pooled_mae = nan
        macro_rmse = nan
        pooled_rmse = nan

    if wape_valid:
        total_abs_actual = sum(s.abs_actual_sum for s in wape_valid)
        pooled_wape = sum(s.abs_error_sum for s in wape_valid) / total_abs_actual
        macro_wape = float(np.mean([s.wape for s in wape_valid]))
    else:
        pooled_wape = nan
        macro_wape = nan

    if mase_valid:
        mase_values = [s.mase for s in mase_valid]
        macro_mase = float(np.mean(mase_values))
        macro_mase_median = float(np.median(mase_values))
    else:
        macro_mase = nan
        macro_mase_median = nan

    excluded_series = [s for s in per_series if s.series_excluded]
    excluded_wape = [s for s in per_series if s.wape_excluded]
    excluded_mase = [s for s in per_series if s.mase_excluded]

    return CohortMetrics(
        selected_tiers=selected_tiers,
        n_series_input=len(series_inputs),
        n_series_in_cohort=len(per_series),
        n_series_outside_cohort=len(series_inputs) - len(per_series),
        n_series_valid_mae=len(mae_valid),
        n_series_valid_wape=len(wape_valid),
        n_series_valid_mase=len(mase_valid),
        n_series_excluded=len(excluded_series),
        n_wape_excluded=len(excluded_wape),
        n_mase_excluded=len(excluded_mase),
        macro_mae=macro_mae,
        pooled_mae=pooled_mae,
        macro_rmse=macro_rmse,
        pooled_rmse=pooled_rmse,
        pooled_wape=pooled_wape,
        macro_wape=macro_wape,
        macro_mase=macro_mase,
        macro_mase_median=macro_mase_median,
        series_exclusion_counts=_count_reasons(
            [s.series_exclusion_reason for s in excluded_series]
        ),
        wape_exclusion_counts=_count_reasons([s.wape_exclusion_reason for s in excluded_wape]),
        mase_exclusion_counts=_count_reasons([s.mase_exclusion_reason for s in excluded_mase]),
        per_series=per_series,
    )
