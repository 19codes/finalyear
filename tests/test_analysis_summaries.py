"""Tests for summary statistics, distribution quantiles, and calendar breakdown.

Covers pre-registered analysis protocol D-026 items 6, 7.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from driftcl.analysis.summaries import (
    quantile_summary,
    top_k_share,
    win_counts,
    yearly_macro_mase,
)


def test_quantile_summary_known_values_and_filters() -> None:
    # 0 to 100 with step 1: min=0, p10=10, p25=25, p50=50, p75=75, p90=90, max=100
    vals = np.linspace(0.0, 100.0, 101)
    # Add some NaNs and infs to ensure they are filtered out
    vals_with_nans = np.concatenate([vals, [np.nan, float("inf"), float("-inf")]])

    q = quantile_summary(vals_with_nans)
    assert q["min"] == 0.0
    assert q["p10"] == 10.0
    assert q["p25"] == 25.0
    assert q["p50"] == 50.0
    assert q["p75"] == 75.0
    assert q["p90"] == 90.0
    assert q["max"] == 100.0

    # Specific small non-grid array: [1, 2, 4, 8, 16] with expected p10=1.4 and p90=12.8
    small_vals = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    q_small = quantile_summary(small_vals)
    assert abs(q_small["p10"] - 1.4) < 1e-12
    assert abs(q_small["p90"] - 12.8) < 1e-12

    # All non-finite raises ValueError
    with pytest.raises(ValueError, match="no finite entries"):
        quantile_summary(np.array([np.nan, float("inf")]))


def test_top_k_share_known_values_and_errors() -> None:
    # values: [10, 20, 30, 40] -> sum = 100.
    # top 2 = 40 + 30 = 70 -> share = 0.70
    vals = np.array([10.0, 20.0, 30.0, 40.0, np.nan])
    share_2 = top_k_share(vals, k=2)
    assert abs(share_2 - 0.70) < 1e-12

    # k >= len -> share is 1.0
    assert abs(top_k_share(vals, k=10) - 1.0) < 1e-12

    # k < 1 raises
    with pytest.raises(ValueError, match="k must be >= 1"):
        top_k_share(vals, k=0)

    # sum == 0 raises
    with pytest.raises(ValueError, match="Sum of finite values is 0"):
        top_k_share(np.array([0.0, 0.0, 0.0]), k=2)

    # all-NaN raises
    with pytest.raises(ValueError, match="no finite entries"):
        top_k_share(np.array([np.nan, np.nan]), k=1)


def test_win_counts_strict_with_ties_and_exclusions() -> None:
    # 5 series:
    # 0: a=10, b=20 -> a_lower
    # 1: a=30, b=15 -> b_lower
    # 2: a=25, b=25 -> tie
    # 3: a=5,  b=10, but excluded -> ignored
    # 4: a=NaN, b=10 -> ignored
    mae_a = np.array([10.0, 30.0, 25.0, 5.0, np.nan])
    mae_b = np.array([20.0, 15.0, 25.0, 10.0, 10.0])
    include = np.array([True, True, True, False, True], dtype=np.bool_)

    a_lower, b_lower, ties = win_counts(mae_a, mae_b, include)
    assert a_lower == 1
    assert b_lower == 1
    assert ties == 1


def test_yearly_macro_mase_crafted_case_with_absent_series() -> None:
    # 4 ticks:
    # tick 0: 2013, tick 1: 2013
    # tick 2: 2014, tick 3: 2014
    tick_years = np.array([2013, 2013, 2014, 2014], dtype=np.int32)

    # 3 series:
    # Series 0: valid in both 2013 and 2014. scale = 2.0.
    #   2013 errors: [2.0, 4.0] -> MAE = 3.0 -> MASE = 1.5
    #   2014 errors: [6.0, 8.0] -> MAE = 7.0 -> MASE = 3.5
    # Series 1: absent (all NaN) in 2013! valid in 2014. scale = 4.0.
    #   2013 errors: [NaN, NaN] -> absent!
    #   2014 errors: [4.0, 4.0] -> MAE = 4.0 -> MASE = 1.0
    # Series 2: excluded!
    abs_err = np.array(
        [
            [2.0, np.nan, 10.0],
            [4.0, np.nan, 10.0],
            [6.0, 4.0, 10.0],
            [8.0, 4.0, 10.0],
        ],
        dtype=np.float64,
    )
    scale = np.array([2.0, 4.0, 1.0], dtype=np.float64)
    include = np.array([True, True, False], dtype=np.bool_)

    years = [2013, 2014, 2015]
    res = yearly_macro_mase(abs_err, tick_years, include, scale, years)

    # 2013: only Series 0 used -> macro_mase = 1.5, n_used = 1
    mase_2013, n_2013 = res[2013]
    assert abs(mase_2013 - 1.5) < 1e-12
    assert n_2013 == 1

    # 2014: Series 0 (3.5) and Series 1 (1.0) used -> mean = 2.25, n_used = 2
    mase_2014, n_2014 = res[2014]
    assert abs(mase_2014 - 2.25) < 1e-12
    assert n_2014 == 2

    # 2015: no ticks in 2015 -> NaN, 0
    mase_2015, n_2015 = res[2015]
    assert math.isnan(mase_2015)
    assert n_2015 == 0


def test_yearly_macro_mase_invalid_scale_handling_no_warnings() -> None:
    # 4 series:
    # series 0: scale 2.0 (valid) -> errors [2, 4] -> MAE = 3.0 -> MASE = 1.5
    # series 1: scale 0.0 -> skipped
    # series 2: scale -1.0 -> skipped
    # series 3: scale NaN -> skipped
    tick_years = np.array([2013, 2013, 2014, 2014], dtype=np.int32)
    abs_err = np.array(
        [
            [2.0, 1.0, 1.0, 1.0],
            [4.0, 1.0, 1.0, 1.0],
            [6.0, 1.0, 1.0, 1.0],
            [8.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    include = np.array([True, True, True, True], dtype=np.bool_)
    scale = np.array([2.0, 0.0, -1.0, np.nan], dtype=np.float64)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        res = yearly_macro_mase(abs_err, tick_years, include, scale, [2013, 2014])

        assert len(recorded_warnings) == 0
        # 2013: only series 0 -> MAE 3.0 / 2.0 = 1.5
        assert abs(res[2013][0] - 1.5) < 1e-12
        assert res[2013][1] == 1
        # 2014: only series 0 -> MAE 7.0 / 2.0 = 3.5
        assert abs(res[2014][0] - 3.5) < 1e-12
        assert res[2014][1] == 1
