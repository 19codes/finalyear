"""Unit tests for forecast evaluation metrics (MAE, RMSE, WAPE, MASE)."""

from __future__ import annotations

import math
from collections.abc import Collection
from typing import cast

import numpy as np
import pytest

from driftcl.config import EvaluationConfig
from driftcl.evaluation import (
    CohortMetrics,
    SeriesEvalInput,
    SeriesMetrics,
    compute_mase_scale,
    evaluate_cohort,
    evaluate_series,
    mae,
    mase,
    rmse,
    wape,
)


def test_mae_hand_computed() -> None:
    y_true = np.array([10.0, 0.0, 4.0, 2.0])
    y_pred = np.array([12.0, 3.0, 4.0, 0.0])
    # |10-12| + |0-3| + |4-4| + |2-0| = 2 + 3 + 0 + 2 = 7; 7 / 4 = 1.75
    assert mae(y_true, y_pred) == pytest.approx(1.75, rel=1e-12, abs=1e-12)


def test_rmse_hand_computed() -> None:
    y_true_a = np.array([10.0, 20.0])
    y_pred_a = np.array([9.0, 13.0])
    # errors: [1, 7] -> squared: [1, 49] -> mean: 25.0 -> sqrt: 5.0 (MAE would be 4.0)
    assert rmse(y_true_a, y_pred_a) == pytest.approx(5.0, rel=1e-12, abs=1e-12)

    y_true_b = np.array([10.0, 0.0, 4.0, 2.0])
    y_pred_b = np.array([12.0, 3.0, 4.0, 0.0])
    # squared errors: [4, 9, 0, 4] -> sum: 17 -> mean: 4.25 -> sqrt(4.25)
    assert rmse(y_true_b, y_pred_b) == pytest.approx(math.sqrt(4.25), rel=1e-12, abs=1e-12)


def test_wape_hand_computed() -> None:
    y_true = np.array([10.0, 0.0, 4.0, 6.0])
    y_pred = np.array([12.0, 2.0, 3.0, 3.0])
    # abs errors: 2 + 2 + 1 + 3 = 8; abs actuals: 10 + 0 + 4 + 6 = 20; 8 / 20 = 0.4
    assert wape(y_true, y_pred) == pytest.approx(0.4, rel=1e-12, abs=1e-12)


def test_compute_mase_scale_and_mase_hand_computed() -> None:
    # Weekly lag m=5 over 10 business days:
    # t=5: |13-10|=3, t=6: |12-12|=0, t=7: |19-14|=5, t=8: |15-16|=1, t=9: |22-18|=4
    # sum = 13, count = 5 -> scale = 2.6 (note lag-1 would give 32/9 != 2.6)
    history = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 13.0, 12.0, 19.0, 15.0, 22.0])
    scale = compute_mase_scale(history, seasonal_period=5)
    assert scale == pytest.approx(2.6, rel=1e-12, abs=1e-12)

    y_true = np.array([20.0, 25.0])
    y_pred = np.array([17.4, 22.4])
    # errors: [2.6, 2.6] -> MAE = 2.6 -> MASE = 2.6 / 2.6 = 1.0
    assert mase(y_true, y_pred, scale=scale) == pytest.approx(1.0, rel=1e-12, abs=1e-12)

    # Frozen trailing warmup window ignores older history
    longer_history = np.concatenate([np.array([1000.0, 0.0, 1000.0, 0.0, 1000.0]), history])
    truncated_scale = compute_mase_scale(longer_history, seasonal_period=5, warmup_days=10)
    assert truncated_scale == pytest.approx(2.6, rel=1e-12, abs=1e-12)


def test_masking_ignores_excluded_positions_and_masked_nans() -> None:
    y_true = np.array([10.0, 9999.0, 4.0, float("nan")])
    y_pred = np.array([12.0, -500.0, 6.0, float("inf")])
    mask = np.array([True, False, True, False], dtype=bool)
    # Active slice: y_true=[10, 4], y_pred=[12, 6] -> errors=[2, 2], abs_actual=14
    assert mae(y_true, y_pred, mask=mask) == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert rmse(y_true, y_pred, mask=mask) == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert wape(y_true, y_pred, mask=mask) == pytest.approx(4.0 / 14.0, rel=1e-12, abs=1e-12)
    assert mase(y_true, y_pred, scale=2.0, mask=mask) == pytest.approx(1.0, rel=1e-12, abs=1e-12)


def test_zero_denominators_return_nan() -> None:
    assert math.isnan(wape(np.array([0.0, 0.0, 0.0]), np.array([1.0, 2.0, 0.0])))
    # 0 / 0 must still be NaN, never 0.0
    assert math.isnan(wape(np.array([0.0, 0.0]), np.array([0.0, 0.0])))

    const_history = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    scale = compute_mase_scale(const_history, seasonal_period=5)
    assert scale == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(mase(np.array([5.0, 6.0]), np.array([5.0, 5.0]), scale=scale))
    # 0 / 0 must still be NaN, never 0.0
    assert math.isnan(mase(np.array([5.0, 5.0]), np.array([5.0, 5.0]), scale=0.0))


def test_invalid_inputs_raise_value_error() -> None:
    empty = np.array([], dtype=np.float64)
    with pytest.raises(ValueError, match="non-empty"):
        mae(empty, empty)
    with pytest.raises(ValueError, match="non-empty"):
        rmse(empty, empty)
    with pytest.raises(ValueError, match="non-empty"):
        wape(empty, empty)
    with pytest.raises(ValueError, match="non-empty"):
        mase(empty, empty, scale=1.0)

    all_false = np.array([False, False], dtype=bool)
    a2 = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty"):
        mae(a2, a2, mask=all_false)
    with pytest.raises(ValueError, match="non-empty"):
        wape(a2, a2, mask=all_false)

    # Length / shape mismatches
    with pytest.raises(ValueError, match="shape"):
        mae(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="shape"):
        rmse(a2, a2, mask=np.array([True], dtype=bool))
    with pytest.raises(ValueError, match="1D"):
        mae(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))

    # Non-boolean mask
    with pytest.raises(ValueError, match="boolean"):
        mae(a2, a2, mask=np.array([1, 0]))
    with pytest.raises(ValueError, match="boolean"):
        wape(a2, a2, mask=np.array([1.0, 0.0]))

    # Non-finite unmasked values
    with pytest.raises(ValueError, match="finite"):
        mae(np.array([1.0, float("nan")]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        rmse(np.array([1.0, 2.0]), np.array([1.0, float("inf")]))
    with pytest.raises(ValueError, match="finite"):
        wape(np.array([1.0, float("nan")]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        mase(a2, a2, scale=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        compute_mase_scale(np.array([1.0, 2.0, 3.0, 4.0, 5.0, float("nan")]), seasonal_period=5)

    # Negative scale and short history
    with pytest.raises(ValueError, match="non-negative"):
        mase(a2, a2, scale=-1.0)
    with pytest.raises(ValueError, match="greater than seasonal_period"):
        compute_mase_scale(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), seasonal_period=5)


def test_evaluate_series_exclusions_eval_mask_and_validation() -> None:
    cfg = EvaluationConfig(
        min_history_days=8,
        min_eval_days=2,
        mase_seasonal_period=5,
        mase_warmup_days=8,
    )

    # Short history (7 < 8): MAE & RMSE computed, WAPE & MASE excluded
    short_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            y_true=np.array([10.0, 20.0]),
            y_pred=np.array([12.0, 18.0]),
            history_y=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ),
        config=cfg,
    )
    assert isinstance(short_res, SeriesMetrics)
    assert not short_res.series_excluded
    assert short_res.mae == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert short_res.rmse == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert short_res.wape_excluded
    assert short_res.wape_exclusion_reason == "insufficient_history"
    assert math.isnan(short_res.wape)
    assert short_res.mase_excluded
    assert short_res.mase_exclusion_reason == "insufficient_history"
    assert math.isnan(short_res.mase)

    # Sufficient history (8 == 8) but short eval (1 < min_eval_days=2) -> insufficient_eval_days
    short_eval_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            y_true=np.array([10.0]),
            y_pred=np.array([12.0]),
            history_y=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0]),
        ),
        config=cfg,
    )
    assert not short_eval_res.series_excluded
    assert short_eval_res.mae == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert short_eval_res.wape_excluded
    assert short_eval_res.wape_exclusion_reason == "insufficient_eval_days"
    assert short_eval_res.mase_excluded
    assert short_eval_res.mase_exclusion_reason == "insufficient_eval_days"

    # Exact min_history_days boundary (8 == 8): included for both WAPE & MASE
    # history=[10,10,10,10,10, 12,12,12] -> diffs t=5..7: |12-10|*3 / 3 = 2.0
    exact_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            y_true=np.array([10.0, 20.0]),
            y_pred=np.array([12.0, 18.0]),
            history_y=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0]),
        ),
        config=cfg,
    )
    assert not exact_res.wape_excluded
    assert not exact_res.mase_excluded
    assert exact_res.wape == pytest.approx(4.0 / 30.0, rel=1e-12, abs=1e-12)
    assert exact_res.mase_scale == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert exact_res.mase == pytest.approx(1.0, rel=1e-12, abs=1e-12)

    # eval_mask filters timesteps in evaluate_series
    masked_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            y_true=np.array([10.0, 999.0, 20.0]),
            y_pred=np.array([12.0, 0.0, 16.0]),
            history_y=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0]),
            eval_mask=np.array([True, False, True], dtype=bool),
        ),
        config=cfg,
    )
    assert masked_res.n_eval == 2
    assert masked_res.mae == pytest.approx(3.0, rel=1e-12, abs=1e-12)
    assert masked_res.rmse == pytest.approx(math.sqrt(10.0), rel=1e-12, abs=1e-12)
    assert masked_res.wape == pytest.approx(6.0 / 30.0, rel=1e-12, abs=1e-12)
    assert masked_res.mase == pytest.approx(1.5, rel=1e-12, abs=1e-12)

    # Zero eval demand -> WAPE excluded ("zero_demand"), MASE still computed
    zero_dem_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_002", "Whse_S"),
            y_true=np.array([0.0, 0.0]),
            y_pred=np.array([1.0, 3.0]),
            history_y=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 12.0, 12.0]),
        ),
        config=cfg,
    )
    assert zero_dem_res.mae == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert zero_dem_res.rmse == pytest.approx(math.sqrt(5.0), rel=1e-12, abs=1e-12)
    assert zero_dem_res.wape_excluded
    assert zero_dem_res.wape_exclusion_reason == "zero_demand"
    assert math.isnan(zero_dem_res.wape)
    assert not zero_dem_res.mase_excluded
    assert zero_dem_res.mase == pytest.approx(1.0, rel=1e-12, abs=1e-12)

    # Constant history -> zero scale -> MASE excluded ("zero_scale"), WAPE computed
    zero_scale_res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_003", "Whse_S"),
            y_true=np.array([5.0, 7.0]),
            y_pred=np.array([5.0, 5.0]),
            history_y=np.array([5.0] * 8),
        ),
        config=cfg,
    )
    assert zero_scale_res.wape == pytest.approx(2.0 / 12.0, rel=1e-12, abs=1e-12)
    assert zero_scale_res.mase_excluded
    assert zero_scale_res.mase_exclusion_reason == "zero_scale"
    assert math.isnan(zero_scale_res.mase)

    # Caller exclusion (e.g. D-013 retired series without hard-coding)
    caller_excl = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_010", "Whse_S"),
            y_true=np.array([0.0, 0.0]),
            y_pred=np.array([5.0, 5.0]),
            include=False,
            exclusion_tag="retired_d013",
        ),
        config=cfg,
    )
    assert caller_excl.series_excluded
    assert caller_excl.series_exclusion_reason == "retired_d013"
    assert math.isnan(caller_excl.mae)
    assert math.isnan(caller_excl.rmse)
    assert math.isnan(caller_excl.wape)
    assert math.isnan(caller_excl.mase)

    # All eval points masked out -> empty_or_masked
    masked_empty = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_011", "Whse_S"),
            y_true=np.array([1.0, 2.0]),
            y_pred=np.array([1.0, 2.0]),
            eval_mask=np.array([False, False], dtype=bool),
        ),
        config=cfg,
    )
    assert masked_empty.series_excluded
    assert masked_empty.series_exclusion_reason == "empty_or_masked"
    assert masked_empty.n_eval == 0

    # History consistency checks (Amendment 3)
    with pytest.raises(ValueError, match="history_length"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_bad_len",
                y_true=np.array([1.0, 2.0]),
                y_pred=np.array([1.0, 2.0]),
                history_y=np.array([1.0] * 8),
                history_length=7,
            ),
            config=cfg,
        )

    with pytest.raises(ValueError, match="history_length"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_missing_hist",
                y_true=np.array([1.0, 2.0]),
                y_pred=np.array([1.0, 2.0]),
            ),
            config=cfg,
        )

    # Precomputed mase_scale without history_y works when history_length is provided
    precomputed = evaluate_series(
        SeriesEvalInput(
            series_id="S_precomputed",
            y_true=np.array([10.0, 20.0]),
            y_pred=np.array([12.0, 18.0]),
            mase_scale=4.0,
            history_length=8,
        ),
        config=cfg,
    )
    assert precomputed.mase == pytest.approx(0.5, rel=1e-12, abs=1e-12)

    # Absent history_y with sufficient history_length but missing mase_scale -> raises ValueError
    with pytest.raises(ValueError, match="mase_scale"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_no_scale",
                y_true=np.array([10.0, 20.0]),
                y_pred=np.array([12.0, 18.0]),
                history_length=8,
            ),
            config=cfg,
        )

    # Negative history_length -> raises ValueError
    with pytest.raises(ValueError, match="history_length"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_neg_hist",
                y_true=np.array([10.0, 20.0]),
                y_pred=np.array([12.0, 18.0]),
                history_length=-1,
            ),
            config=cfg,
        )


def test_evaluate_cohort_per_series_first_pooled_vs_macro_hand_computed() -> None:
    cfg = EvaluationConfig(
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
    )
    series_inputs = [
        # S1: scale=|12-10|=2, n=2, err=20, sq=200, act=200 -> MAE=10, RMSE=10, WAPE=0.1, MASE=5.0
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            tier="core",
            history_y=np.array([10.0, 10.0, 10.0, 10.0, 10.0, 12.0]),
            y_true=np.array([100.0, 100.0]),
            y_pred=np.array([110.0, 90.0]),
        ),
        # S2: scale=|2-1|=1, n=4, err=4, sq=4, act=8 -> MAE=1, RMSE=1, WAPE=0.5, MASE=1.0
        SeriesEvalInput(
            series_id=("Category_002", "Whse_A"),
            tier="core",
            history_y=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]),
            y_true=np.array([2.0, 2.0, 2.0, 2.0]),
            y_pred=np.array([3.0, 3.0, 3.0, 3.0]),
        ),
        # S3: scale=|6-4|=2, n=2, err=6, sq=18, act=20 -> MAE=3, RMSE=3, WAPE=0.3, MASE=1.5
        SeriesEvalInput(
            series_id=("Category_003", "Whse_A"),
            tier="core",
            history_y=np.array([4.0, 4.0, 4.0, 4.0, 4.0, 6.0]),
            y_true=np.array([10.0, 10.0]),
            y_pred=np.array([7.0, 7.0]),
        ),
        # S4: short history (3 < 6) -> valid MAE=2, RMSE=2; excluded from WAPE & MASE
        SeriesEvalInput(
            series_id=("Category_004", "Whse_A"),
            tier="core",
            history_y=np.array([1.0, 2.0, 3.0]),
            y_true=np.array([10.0, 10.0]),
            y_pred=np.array([12.0, 12.0]),
        ),
        # S5: caller excluded (D-013 simulation) -> excluded from all metrics
        SeriesEvalInput(
            series_id=("Category_010", "Whse_S"),
            tier="core",
            y_true=np.array([0.0, 0.0]),
            y_pred=np.array([5.0, 5.0]),
            include=False,
            exclusion_tag="retired_d013",
        ),
        # S6: extended tier -> filtered out when tiers={"core"}
        SeriesEvalInput(
            series_id=("Category_030", "Whse_J"),
            tier="extended",
            history_y=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]),
            y_true=np.array([5.0, 5.0]),
            y_pred=np.array([5.0, 5.0]),
        ),
    ]

    cohort = evaluate_cohort(series_inputs, config=cfg, tiers={"core"})
    assert isinstance(cohort, CohortMetrics)
    assert cohort.selected_tiers == ("core",)
    assert cohort.n_series_input == 6
    assert cohort.n_series_in_cohort == 5
    assert cohort.n_series_outside_cohort == 1
    assert cohort.n_series_excluded == 1
    assert cohort.n_series_valid_mae == 4
    assert cohort.n_series_valid_wape == 3
    assert cohort.n_series_valid_mase == 3
    assert cohort.n_wape_excluded == 2
    assert cohort.n_mase_excluded == 2
    assert cohort.series_exclusion_counts == {"retired_d013": 1}
    assert cohort.wape_exclusion_counts == {"insufficient_history": 1, "retired_d013": 1}
    assert cohort.mase_exclusion_counts == {"insufficient_history": 1, "retired_d013": 1}

    # Macro MAE = (10 + 1 + 3 + 2) / 4 = 4.0; Pooled MAE = (20 + 4 + 6 + 4) / 10 = 3.4
    assert cohort.macro_mae == pytest.approx(4.0, rel=1e-12, abs=1e-12)
    assert cohort.pooled_mae == pytest.approx(3.4, rel=1e-12, abs=1e-12)

    # Macro RMSE = (10 + 1 + 3 + 2) / 4 = 4.0; Pooled RMSE = sqrt((200 + 4 + 18 + 8) / 10)
    assert cohort.macro_rmse == pytest.approx(4.0, rel=1e-12, abs=1e-12)
    assert cohort.pooled_rmse == pytest.approx(math.sqrt(23.0), rel=1e-12, abs=1e-12)

    # Pooled WAPE = (20 + 4 + 6) / (200 + 8 + 20) = 30 / 228;
    # Macro WAPE = (0.1 + 0.5 + 0.3) / 3 = 0.3
    assert cohort.pooled_wape == pytest.approx(30.0 / 228.0, rel=1e-12, abs=1e-12)
    assert cohort.macro_wape == pytest.approx(0.3, rel=1e-12, abs=1e-12)

    # Macro MASE mean = (5.0 + 1.0 + 1.5) / 3 = 2.5; median([1.0, 1.5, 5.0]) = 1.5
    assert cohort.macro_mase == pytest.approx(2.5, rel=1e-12, abs=1e-12)
    assert cohort.macro_mase_median == pytest.approx(1.5, rel=1e-12, abs=1e-12)


def test_mase_scale_no_future_leakage() -> None:
    cfg = EvaluationConfig(
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
    )
    history = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 13.0, 12.0, 19.0, 15.0, 22.0])
    res_baseline = evaluate_series(
        SeriesEvalInput(
            series_id="S_leak",
            history_y=history,
            y_true=np.array([20.0, 21.0]),
            y_pred=np.array([19.0, 20.0]),
        ),
        config=cfg,
    )
    res_extreme_eval = evaluate_series(
        SeriesEvalInput(
            series_id="S_leak",
            history_y=history,
            y_true=np.array([1e6, 2e6]),
            y_pred=np.array([0.0, 0.0]),
        ),
        config=cfg,
    )
    assert res_baseline.mase_scale == pytest.approx(
        res_extreme_eval.mase_scale, rel=1e-12, abs=1e-12
    )


def test_evaluate_cohort_empty_and_duplicate_id() -> None:
    empty_cohort = evaluate_cohort([])
    assert empty_cohort.n_series_input == 0
    assert empty_cohort.n_series_in_cohort == 0
    assert empty_cohort.n_series_valid_mae == 0
    assert math.isnan(empty_cohort.macro_mae)
    assert math.isnan(empty_cohort.pooled_mae)
    assert math.isnan(empty_cohort.macro_rmse)
    assert math.isnan(empty_cohort.pooled_rmse)
    assert math.isnan(empty_cohort.pooled_wape)
    assert math.isnan(empty_cohort.macro_wape)
    assert math.isnan(empty_cohort.macro_mase)
    assert math.isnan(empty_cohort.macro_mase_median)

    dup = SeriesEvalInput(
        series_id=("Category_001", "Whse_A"),
        y_true=np.array([1.0, 2.0]),
        y_pred=np.array([1.0, 2.0]),
        history_length=0,
    )
    with pytest.raises(ValueError, match="Duplicate series_id"):
        evaluate_cohort([dup, dup])

    with pytest.raises(ValueError, match="must specify tier when filtering by tiers"):
        evaluate_cohort([dup], tiers={"core"})


def test_evaluate_cohort_tiers_guards() -> None:
    sample = [
        SeriesEvalInput(
            series_id=("Category_001", "Whse_A"),
            tier="core",
            history_y=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            y_true=np.array([5.0, 5.0]),
            y_pred=np.array([5.0, 5.0]),
        )
    ]

    # Bare str or bytes tiers must raise ValueError (not iterate characters)
    with pytest.raises(ValueError, match="str or bytes"):
        evaluate_cohort(sample, tiers="core")
    with pytest.raises(ValueError, match="str or bytes"):
        evaluate_cohort(sample, tiers=cast(Collection[str], b"core"))
    with pytest.raises(ValueError, match="str or bytes"):
        evaluate_cohort([], tiers="core")

    # Non-empty inputs matching zero series in requested tiers must raise naming the tiers
    with pytest.raises(ValueError, match="nonexistent_tier"):
        evaluate_cohort(sample, tiers={"nonexistent_tier"})

    # Empty series_inputs with valid tiers collection must NOT raise
    empty_res = evaluate_cohort([], tiers={"nonexistent_tier"})
    assert empty_res.n_series_input == 0
    assert empty_res.n_series_in_cohort == 0
    assert math.isnan(empty_res.macro_mae)


def test_evaluate_series_caller_excluded_skips_validation() -> None:
    cfg = EvaluationConfig(min_history_days=8, mase_seasonal_period=5, mase_warmup_days=8)
    res = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_010", "Whse_S"),
            y_true=np.array([10.0, 20.0]),
            y_pred=np.array([float("nan"), float("nan")]),
            history_y=np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            include=False,
        ),
        config=cfg,
    )
    assert res.series_excluded
    assert res.series_exclusion_reason == "caller_excluded"
    assert res.n_eval == 0
    assert math.isnan(res.mae)
    assert math.isnan(res.rmse)
    assert math.isnan(res.wape)
    assert math.isnan(res.mase)

    # NaN in history_y also must not raise when include=False
    res_nan_hist = evaluate_series(
        SeriesEvalInput(
            series_id=("Category_010", "Whse_S"),
            y_true=np.array([10.0]),
            y_pred=np.array([10.0]),
            history_y=np.array([float("nan"), 1.0]),
            include=False,
            exclusion_tag="retired_d013",
        ),
        config=cfg,
    )
    assert res_nan_hist.series_excluded
    assert res_nan_hist.series_exclusion_reason == "retired_d013"
    assert res_nan_hist.n_eval == 0


def test_evaluate_series_config_passthrough() -> None:
    cfg = EvaluationConfig(min_history_days=4, mase_seasonal_period=2, mase_warmup_days=6)
    # Last 6 = [10, 12, 10, 14, 10, 12] -> lag-2 diffs: |10-10|,|14-12|,|10-10|,|12-14| = 0,2,0,2
    # scale = 4 / 4 = 1.0; MAE = 2.0 -> MASE = 2.0
    res = evaluate_series(
        SeriesEvalInput(
            series_id="S_cfg",
            history_y=np.array([1000.0, 0.0, 10.0, 12.0, 10.0, 14.0, 10.0, 12.0]),
            y_true=np.array([10.0, 10.0]),
            y_pred=np.array([12.0, 12.0]),
        ),
        config=cfg,
    )
    assert res.mase_scale == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    assert res.mae == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert res.mase == pytest.approx(2.0, rel=1e-12, abs=1e-12)


def test_evaluate_series_invalid_mase_scale_raises() -> None:
    cfg = EvaluationConfig(min_history_days=4, mase_seasonal_period=2, mase_warmup_days=4)
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_neg_scale",
                y_true=np.array([10.0, 10.0]),
                y_pred=np.array([12.0, 12.0]),
                mase_scale=-1.0,
                history_length=8,
            ),
            config=cfg,
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_nan_scale",
                y_true=np.array([10.0, 10.0]),
                y_pred=np.array([12.0, 12.0]),
                mase_scale=float("nan"),
                history_length=8,
            ),
            config=cfg,
        )


def test_evaluate_series_short_nan_history_raises() -> None:
    cfg = EvaluationConfig(min_history_days=8, mase_seasonal_period=5, mase_warmup_days=8)
    with pytest.raises(ValueError, match="finite"):
        evaluate_series(
            SeriesEvalInput(
                series_id="S_short_nan_hist",
                y_true=np.array([10.0, 10.0]),
                y_pred=np.array([12.0, 12.0]),
                history_y=np.array([1.0, float("nan"), 3.0]),
            ),
            config=cfg,
        )
