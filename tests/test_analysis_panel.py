"""Tests for error matrix construction, seed averaging, and SeriesInfo (D-026 items 2, 4)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from driftcl.analysis.bootstrap import macro_metric_point
from driftcl.analysis.panel import (
    SeriesInfo,
    SeriesKey,
    assert_same_valid_pattern,
    average_abs_errors,
    build_abs_error_matrix,
    build_series_info,
    tier_mask,
)
from driftcl.evaluation.metrics import SeriesMetrics


def test_build_abs_error_matrix_cell_placement_and_nans() -> None:
    ticks = [10, 20, 30]
    series_ids: list[SeriesKey] = [("Cat_A", "Whse_1"), ("Cat_B", "Whse_2")]

    df = pd.DataFrame(
        [
            # tick 10: series 0 scored, series 1 unscored
            {
                "tick": 10,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 100.0,
                "y_pred": 90.0,
                "scored": True,
            },
            {
                "tick": 10,
                "category": "Cat_B",
                "warehouse": "Whse_2",
                "y_true": 50.0,
                "y_pred": float("nan"),
                "scored": False,
            },
            # tick 20: series 0 missing entirely, series 1 scored
            {
                "tick": 20,
                "category": "Cat_B",
                "warehouse": "Whse_2",
                "y_true": 60.0,
                "y_pred": 65.0,
                "scored": True,
            },
            # tick 30: both scored
            {
                "tick": 30,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 110.0,
                "y_pred": 100.0,
                "scored": True,
            },
            {
                "tick": 30,
                "category": "Cat_B",
                "warehouse": "Whse_2",
                "y_true": 70.0,
                "y_pred": 70.0,
                "scored": True,
            },
        ]
    )

    mat = build_abs_error_matrix(df, ticks, series_ids)
    assert mat.shape == (3, 2)
    # tick 10: series 0 |100 - 90| = 10, series 1 unscored -> NaN
    assert mat[0, 0] == 10.0
    assert math.isnan(mat[0, 1])
    # tick 20: series 0 missing -> NaN, series 1 |60 - 65| = 5
    assert math.isnan(mat[1, 0])
    assert mat[1, 1] == 5.0
    # tick 30: series 0 |110 - 100| = 10, series 1 |70 - 70| = 0
    assert mat[2, 0] == 10.0
    assert mat[2, 1] == 0.0


def test_build_abs_error_matrix_validation_errors() -> None:
    ticks = [10, 20]
    series_ids: list[SeriesKey] = [("Cat_A", "Whse_1")]

    # Missing column
    bad_df = pd.DataFrame([{"tick": 10, "category": "Cat_A", "warehouse": "Whse_1"}])
    with pytest.raises(ValueError, match="missing required columns"):
        build_abs_error_matrix(bad_df, ticks, series_ids)

    # Duplicate row
    dup_df = pd.DataFrame(
        [
            {
                "tick": 10,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 1.0,
                "y_pred": 1.0,
                "scored": True,
            },
            {
                "tick": 10,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 2.0,
                "y_pred": 2.0,
                "scored": True,
            },
        ]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        build_abs_error_matrix(dup_df, ticks, series_ids)

    # Unknown tick
    unk_tick_df = pd.DataFrame(
        [
            {
                "tick": 999,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 1.0,
                "y_pred": 1.0,
                "scored": True,
            }
        ]
    )
    with pytest.raises(ValueError, match="Tick 999 not in given ticks index"):
        build_abs_error_matrix(unk_tick_df, ticks, series_ids)

    # Unknown series
    unk_series_df = pd.DataFrame(
        [
            {
                "tick": 10,
                "category": "Cat_Unknown",
                "warehouse": "Whse_1",
                "y_true": 1.0,
                "y_pred": 1.0,
                "scored": True,
            }
        ]
    )
    with pytest.raises(ValueError, match="not in given series_ids index"):
        build_abs_error_matrix(unk_series_df, ticks, series_ids)

    # Scored row with non-finite y_pred
    inf_pred_df = pd.DataFrame(
        [
            {
                "tick": 10,
                "category": "Cat_A",
                "warehouse": "Whse_1",
                "y_true": 1.0,
                "y_pred": float("inf"),
                "scored": True,
            }
        ]
    )
    with pytest.raises(ValueError, match="non-finite y_pred"):
        build_abs_error_matrix(inf_pred_df, ticks, series_ids)


def test_average_abs_errors_pattern_and_shape_validation() -> None:
    # Empty list raises
    with pytest.raises(ValueError, match="empty"):
        average_abs_errors([])

    m1 = np.array([[1.0, np.nan], [3.0, 4.0]])
    m2 = np.array([[2.0, np.nan], [5.0, 6.0]])
    avg = average_abs_errors([m1, m2])
    np.testing.assert_allclose(avg, np.array([[1.5, np.nan], [4.0, 5.0]]))

    # Differing shapes raise
    m_diff_shape = np.array([[1.0, np.nan]])
    with pytest.raises(ValueError, match="shape"):
        average_abs_errors([m1, m_diff_shape])

    # Differing NaN pattern raises
    m_diff_nan = np.array([[1.0, 2.0], [3.0, np.nan]])
    with pytest.raises(ValueError, match="differing NaN pattern"):
        average_abs_errors([m1, m_diff_nan])


def test_assert_same_valid_pattern() -> None:
    # Empty mapping raises
    with pytest.raises(ValueError, match="must not be empty"):
        assert_same_valid_pattern({})

    # Equal patterns pass
    m1 = np.array([[1.0, np.nan], [3.0, 4.0]])
    m2 = np.array([[10.0, np.nan], [30.0, 40.0]])
    assert_same_valid_pattern({"model_a": m1, "model_b": m2})

    # Differing shapes raise naming key
    m_diff_shape = np.array([[1.0, np.nan]])
    with pytest.raises(ValueError) as exc_shape:
        assert_same_valid_pattern({"model_a": m1, "model_b": m_diff_shape})
    assert "model_b" in str(exc_shape.value)
    assert "model_a" in str(exc_shape.value)

    # Differing NaN pattern raises naming key
    m_diff_nan = np.array([[1.0, 2.0], [3.0, np.nan]])
    with pytest.raises(ValueError) as exc_nan:
        assert_same_valid_pattern({"model_a": m1, "model_b": m_diff_nan})
    assert "model_b" in str(exc_nan.value)
    assert "differing NaN pattern" in str(exc_nan.value)


def test_seed_average_identity_with_nans_and_scales() -> None:
    rng = np.random.default_rng(20261128)
    T = 20
    S = 6
    n_seeds = 5

    # Fixed NaN pattern: series 1 has NaNs in ticks 0..4, series 4 has NaNs in 10..15
    nan_mask = np.zeros((T, S), dtype=bool)
    nan_mask[0:5, 1] = True
    nan_mask[10:16, 4] = True

    matrices: list[np.ndarray] = []
    for _ in range(n_seeds):
        mat = rng.uniform(5.0, 50.0, size=(T, S))
        mat[nan_mask] = np.nan
        matrices.append(mat)

    avg_mat = average_abs_errors(matrices)

    include = np.array([True, True, False, True, True, True], dtype=np.bool_)
    scale = np.array([1.5, 2.0, 1.0, 0.8, 3.5, 2.2], dtype=np.float64)

    # 1. Scale = None (macro-MAE)
    per_seed_mae = [macro_metric_point(m, include, scale=None) for m in matrices]
    avg_point_mae = macro_metric_point(avg_mat, include, scale=None)
    assert abs(avg_point_mae - float(np.mean(per_seed_mae))) < 1e-12

    # 2. Scale given (macro-MASE)
    per_seed_mase = [macro_metric_point(m, include, scale=scale) for m in matrices]
    avg_point_mase = macro_metric_point(avg_mat, include, scale=scale)
    assert abs(avg_point_mase - float(np.mean(per_seed_mase))) < 1e-12


def test_build_series_info_inclusion_volume_and_errors() -> None:
    sids: list[SeriesKey] = [
        ("Cat_1", "Whse_A"),
        ("Cat_2", "Whse_B"),
        ("Cat_3", "Whse_C"),
        ("Cat_4", "Whse_D"),
    ]
    tiers = {
        ("Cat_1", "Whse_A"): "core",
        ("Cat_2", "Whse_B"): "extended",
        ("Cat_3", "Whse_C"): "sparse",
        ("Cat_4", "Whse_D"): "core",
    }
    # Cat_1: history [1.0, 2.0, 9.0] -> mean = 4.0, median = 2.0 (asserts volume uses mean)
    history = {
        ("Cat_1", "Whse_A"): np.array([1.0, 2.0, 9.0]),
        ("Cat_2", "Whse_B"): np.array([]),  # empty -> NaN volume
        ("Cat_3", "Whse_C"): np.array([5.0, 5.0]),  # mean = 5.0
        ("Cat_4", "Whse_D"): np.array([10.0]),  # mean = 10.0
    }

    metrics = [
        SeriesMetrics(
            series_id=("Cat_1", "Whse_A"),
            tier="core",
            n_eval=10,
            history_length=3,
            mae=1.0,
            rmse=1.0,
            wape=0.1,
            mase=0.5,
            mase_scale=2.0,
            abs_error_sum=10.0,
            sq_error_sum=10.0,
            abs_actual_sum=100.0,
            series_excluded=False,
            series_exclusion_reason=None,
            wape_excluded=False,
            wape_exclusion_reason=None,
            mase_excluded=False,
            mase_exclusion_reason=None,
        ),
        # Cat_2: mase_excluded = True (zero scale)
        SeriesMetrics(
            series_id=("Cat_2", "Whse_B"),
            tier="extended",
            n_eval=10,
            history_length=0,
            mae=2.0,
            rmse=2.0,
            wape=0.2,
            mase=float("nan"),
            mase_scale=float("nan"),
            abs_error_sum=20.0,
            sq_error_sum=20.0,
            abs_actual_sum=100.0,
            series_excluded=False,
            series_exclusion_reason=None,
            wape_excluded=False,
            wape_exclusion_reason=None,
            mase_excluded=True,
            mase_exclusion_reason="zero_scale",
        ),
        # Cat_3: series_excluded = True and mase_excluded = False -> mase_included must be False
        SeriesMetrics(
            series_id=("Cat_3", "Whse_C"),
            tier="sparse",
            n_eval=0,
            history_length=2,
            mae=float("nan"),
            rmse=float("nan"),
            wape=float("nan"),
            mase=float("nan"),
            mase_scale=1.0,
            abs_error_sum=0.0,
            sq_error_sum=0.0,
            abs_actual_sum=0.0,
            series_excluded=True,
            series_exclusion_reason="late",
            wape_excluded=True,
            wape_exclusion_reason="late",
            mase_excluded=False,  # mase_excluded is False, but series_excluded is True
            mase_exclusion_reason=None,
        ),
        # Cat_4: mase_scale is inf -> becomes NaN in info.scale
        SeriesMetrics(
            series_id=("Cat_4", "Whse_D"),
            tier="core",
            n_eval=10,
            history_length=1,
            mae=1.5,
            rmse=1.5,
            wape=0.15,
            mase=float("nan"),
            mase_scale=float("inf"),
            abs_error_sum=15.0,
            sq_error_sum=15.0,
            abs_actual_sum=100.0,
            series_excluded=False,
            series_exclusion_reason=None,
            wape_excluded=False,
            wape_exclusion_reason=None,
            mase_excluded=True,
            mase_exclusion_reason="inf_scale",
        ),
    ]

    info = build_series_info(metrics, sids, tiers, history)
    assert info.series_ids == tuple(sids)
    assert info.tiers == ("core", "extended", "sparse", "core")

    # Inclusion
    np.testing.assert_array_equal(info.mae_included, [True, True, False, True])
    # Cat_3 has series_excluded=True and mase_excluded=False -> mase_included is False
    np.testing.assert_array_equal(info.mase_included, [True, False, False, False])

    # Volume: Cat_1 has mean 4.0 != median 2.0
    assert info.volume[0] == 4.0
    assert float(np.median(history[("Cat_1", "Whse_A")])) == 2.0
    assert math.isnan(info.volume[1])
    assert info.volume[2] == 5.0
    assert info.volume[3] == 10.0

    # Scale: Cat_4 inf becomes NaN
    assert info.scale[0] == 2.0
    assert math.isnan(info.scale[1])
    assert info.scale[2] == 1.0
    assert math.isnan(info.scale[3])

    # Missing series in mapping raises
    with pytest.raises(ValueError, match="missing from per_series"):
        build_series_info(metrics[:2], sids, tiers, history)

    with pytest.raises(ValueError, match="missing from tiers"):
        bad_tiers = dict(tiers)
        del bad_tiers[("Cat_1", "Whse_A")]
        build_series_info(metrics, sids, bad_tiers, history)

    with pytest.raises(ValueError, match="missing from history_by_series"):
        bad_hist = dict(history)
        del bad_hist[("Cat_1", "Whse_A")]
        build_series_info(metrics, sids, tiers, bad_hist)


def test_build_series_info_volume_uses_mean_not_median() -> None:
    """Verify build_series_info calculates volume as mean, not median, and NaN for empty."""
    sids: list[SeriesKey] = [("Cat_Skewed", "Whse_1"), ("Cat_Empty", "Whse_2")]
    tiers = {("Cat_Skewed", "Whse_1"): "core", ("Cat_Empty", "Whse_2"): "core"}
    # Skewed history [1, 1, 1, 1, 21]: mean is 5.0, median is 1.0
    history = {
        ("Cat_Skewed", "Whse_1"): np.array([1.0, 1.0, 1.0, 1.0, 21.0]),
        ("Cat_Empty", "Whse_2"): np.array([]),
    }
    metrics = [
        SeriesMetrics(
            series_id=("Cat_Skewed", "Whse_1"),
            tier="core",
            n_eval=10,
            history_length=5,
            mae=1.0,
            rmse=1.0,
            wape=0.1,
            mase=1.0,
            mase_scale=1.0,
            abs_error_sum=10.0,
            sq_error_sum=10.0,
            abs_actual_sum=50.0,
            series_excluded=False,
            series_exclusion_reason=None,
            wape_excluded=False,
            wape_exclusion_reason=None,
            mase_excluded=False,
            mase_exclusion_reason=None,
        ),
        SeriesMetrics(
            series_id=("Cat_Empty", "Whse_2"),
            tier="core",
            n_eval=10,
            history_length=0,
            mae=1.0,
            rmse=1.0,
            wape=0.1,
            mase=1.0,
            mase_scale=1.0,
            abs_error_sum=10.0,
            sq_error_sum=10.0,
            abs_actual_sum=50.0,
            series_excluded=False,
            series_exclusion_reason=None,
            wape_excluded=False,
            wape_exclusion_reason=None,
            mase_excluded=False,
            mase_exclusion_reason=None,
        ),
    ]
    info = build_series_info(metrics, sids, tiers, history)
    assert info.volume[0] == 5.0
    assert float(np.median(history[("Cat_Skewed", "Whse_1")])) == 1.0
    assert math.isnan(info.volume[1])


def test_tier_mask() -> None:
    sids: list[SeriesKey] = [("C1", "W1"), ("C2", "W2"), ("C3", "W3")]
    info = SeriesInfo(
        series_ids=tuple(sids),
        tiers=("core", "extended", "core"),
        scale=np.array([1.0, 1.0, 1.0]),
        mae_included=np.array([True, True, True]),
        mase_included=np.array([True, True, True]),
        volume=np.array([10.0, 10.0, 10.0]),
    )
    np.testing.assert_array_equal(tier_mask(info, "all"), [True, True, True])
    np.testing.assert_array_equal(tier_mask(info, "core"), [True, False, True])
    np.testing.assert_array_equal(tier_mask(info, "extended"), [False, True, False])
    np.testing.assert_array_equal(tier_mask(info, "sparse"), [False, False, False])
