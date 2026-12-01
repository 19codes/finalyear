"""Tests for moving-block bootstrap, paired differences, and rank statistics.

Covers pre-registered analysis protocol D-026 items 5, 7, 8.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from driftcl.analysis.bootstrap import (
    log_mae_ratio,
    lower_volume_point,
    lower_volume_samples,
    macro_metric_point,
    macro_metric_samples,
    make_block_weights,
    paired_difference,
    paired_macro_samples,
    percentile_interval,
    spearman_rho,
    spearman_rows,
    weighted_series_mae,
)


def _slow_reference_weights(
    n_ticks: int,
    block_length: int,
    n_resamples: int,
    seed: int,
) -> np.ndarray:
    """Independent un-vectorised reference generator for block weights."""
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n_ticks / block_length)
    starts = rng.integers(0, n_ticks - block_length + 1, size=(n_resamples, n_blocks))

    weights = np.zeros((n_resamples, n_ticks), dtype=np.int32)
    for b in range(n_resamples):
        seq: list[int] = []
        for blk in range(n_blocks):
            s = int(starts[b, blk])
            seq.extend(range(s, s + block_length))
        truncated = seq[:n_ticks]
        for t in range(n_ticks):
            weights[b, t] = truncated.count(t)
    return weights


def test_make_block_weights_properties_and_determinism() -> None:
    n_ticks = 25
    block_length = 6
    n_resamples = 50
    seed = 42

    # Deterministic with equal seed
    w1 = make_block_weights(n_ticks, block_length, n_resamples, rng=np.random.default_rng(seed))
    w2 = make_block_weights(n_ticks, block_length, n_resamples, rng=np.random.default_rng(seed))
    np.testing.assert_array_equal(w1, w2)

    # Differs for different seed
    w3 = make_block_weights(n_ticks, block_length, n_resamples, rng=np.random.default_rng(999))
    assert not np.array_equal(w1, w3)

    # Shape and row sums
    assert w1.shape == (n_resamples, n_ticks)
    assert np.all(np.sum(w1, axis=1) == n_ticks)

    # Matches independent slow reference
    ref_w = _slow_reference_weights(n_ticks, block_length, n_resamples, seed)
    np.testing.assert_array_equal(w1, ref_w)


def test_make_block_weights_truncation_and_identity() -> None:
    # Truncation case: n_ticks = 10, block_length = 4 -> n_blocks = 3, 12 ticks truncated to 10
    w_trunc = make_block_weights(10, 4, 20, rng=np.random.default_rng(123))
    assert w_trunc.shape == (20, 10)
    assert np.all(np.sum(w_trunc, axis=1) == 10)
    ref_trunc = _slow_reference_weights(10, 4, 20, 123)
    np.testing.assert_array_equal(w_trunc, ref_trunc)

    # Identity case: block_length == n_ticks -> single block starting at 0, all weights 1
    w_all_ones = make_block_weights(15, 15, 10, rng=np.random.default_rng(456))
    assert w_all_ones.shape == (10, 15)
    np.testing.assert_array_equal(w_all_ones, np.ones((10, 15), dtype=np.int32))


def test_make_block_weights_invalid_args() -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="block_length must be >= 1"):
        make_block_weights(10, 0, 5, rng)
    with pytest.raises(ValueError, match="cannot exceed n_ticks"):
        make_block_weights(10, 11, 5, rng)
    with pytest.raises(ValueError, match="n_resamples must be >= 1"):
        make_block_weights(10, 2, 0, rng)
    with pytest.raises(ValueError, match="n_ticks must be >= 1"):
        make_block_weights(0, 0, 5, rng)


def test_weighted_series_mae_matches_brute_force_with_nans() -> None:
    T, S, B = 12, 4, 8
    rng = np.random.default_rng(789)
    abs_err = rng.uniform(1.0, 10.0, size=(T, S))
    # Inject NaNs: series 0 has NaN at tick 0..2, series 2 has all NaNs
    abs_err[0:3, 0] = np.nan
    abs_err[:, 2] = np.nan

    weights = rng.integers(0, 4, size=(B, T), dtype=np.int32)
    # Ensure one series in resample 0 has 0 total weight on valid ticks
    # series 3 has only tick 0 valid, weights[0, 0] = 0
    abs_err[1:, 3] = np.nan
    weights[0, 0] = 0

    res = weighted_series_mae(abs_err, weights)
    assert res.shape == (B, S)

    # Brute-force loop
    for b in range(B):
        for s in range(S):
            col = abs_err[:, s]
            w = weights[b, :]
            valid = ~np.isnan(col)
            valid_w = w[valid]
            valid_e = col[valid]
            w_sum = np.sum(valid_w)
            if w_sum == 0:
                assert math.isnan(res[b, s])
            else:
                expected = float(np.sum(valid_w * valid_e) / w_sum)
                assert abs(res[b, s] - expected) < 1e-12


def test_pairing_differences_and_identities() -> None:
    B, S = 20, 5
    rng = np.random.default_rng(101)
    samples_b = rng.uniform(10.0, 20.0, size=(B, S))
    c = 3.5
    samples_a = samples_b + c

    # Paired diff: A - B equals c everywhere
    diff = paired_difference(samples_a, samples_b)
    np.testing.assert_allclose(diff, c)

    # Identical: A - A equals 0 everywhere
    diff_zero = paired_difference(samples_a, samples_a)
    np.testing.assert_allclose(diff_zero, 0.0)

    # Shape mismatch raises
    with pytest.raises(ValueError, match="Shape mismatch"):
        paired_difference(samples_a, samples_b[:10, :])


def test_macro_metric_samples_drops_zero_weight_and_excluded() -> None:
    # 2 resamples, 4 series
    # series 0: normal
    # series 1: zero weight in resample 0 (NaN)
    # series 2: excluded
    # series 3: normal
    series_mae = np.array(
        [
            [10.0, np.nan, 30.0, 20.0],
            [12.0, 14.0, 40.0, 16.0],
        ]
    )
    include = np.array([True, True, False, True], dtype=np.bool_)
    scale = np.array([1.0, 2.0, 1.0, 4.0], dtype=np.float64)

    # Without scale:
    # Row 0: included are 0, 1, 3. 1 is NaN, so mean of [10.0, 20.0] = 15.0
    # Row 1: included are 0, 1, 3. All finite, mean of [12.0, 14.0, 16.0] = 14.0
    s_mae = macro_metric_samples(series_mae, include, scale=None)
    np.testing.assert_allclose(s_mae, [15.0, 14.0])

    # With scale:
    # scaled = [[10/1, NaN, 30/1, 20/4], [12/1, 14/2, 40/1, 16/4]]
    #        = [[10.0, NaN, 30.0, 5.0],  [12.0, 7.0, 40.0, 4.0]]
    # Row 0: included are 0, 3 (1 is NaN) -> mean of [10.0, 5.0] = 7.5
    # Row 1: included are 0, 1, 3 -> mean of [12.0, 7.0, 4.0] = 23 / 3 = 7.666666666666667
    s_mase = macro_metric_samples(series_mae, include, scale=scale)
    np.testing.assert_allclose(s_mase, [7.5, 23.0 / 3.0])

    # Row with NO finite included series raises ValueError
    all_nan_row = np.array([[np.nan, np.nan, 10.0, np.nan]])
    with pytest.raises(ValueError, match="no finite included series"):
        macro_metric_samples(all_nan_row, include, scale=None)


def test_macro_metric_point_with_unit_weights_equals_series_mean() -> None:
    abs_err = np.array(
        [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
        ]
    )  # MAE per series: [2.0, 3.0, 4.0]
    include = np.array([True, True, True], dtype=np.bool_)
    scale = np.array([2.0, 1.0, 4.0], dtype=np.float64)

    # MAE point: mean of [2.0, 3.0, 4.0] = 3.0
    pt_mae = macro_metric_point(abs_err, include, scale=None)
    assert abs(pt_mae - 3.0) < 1e-12

    # MASE point: [2.0/2.0, 3.0/1.0, 4.0/4.0] = [1.0, 3.0, 1.0] -> mean = 5.0 / 3.0
    pt_mase = macro_metric_point(abs_err, include, scale=scale)
    assert abs(pt_mase - 5.0 / 3.0) < 1e-12


def test_macro_metric_invalid_scale_handling_no_warnings() -> None:
    # 4 series:
    # series 0: valid scale = 1.5, errors [2, 4] -> MAE = 3.0 -> MASE = 2.0
    # series 1: scale = 0.0 -> skipped
    # series 2: scale = NaN -> skipped
    # series 3: scale = inf -> skipped
    abs_err = np.array(
        [
            [2.0, 4.0, 6.0, 8.0],
            [4.0, 8.0, 12.0, 16.0],
        ]
    )
    include = np.array([True, True, True, True], dtype=np.bool_)
    scale = np.array([1.5, 0.0, np.nan, float("inf")], dtype=np.float64)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")

        # 1. macro_metric_point
        pt = macro_metric_point(abs_err, include, scale=scale)
        assert abs(pt - 2.0) < 1e-12

        # 2. macro_metric_samples
        weights = np.ones((3, 2), dtype=np.int32)
        series_mae = weighted_series_mae(abs_err, weights)
        samples = macro_metric_samples(series_mae, include, scale=scale)
        np.testing.assert_allclose(samples, [2.0, 2.0, 2.0])

        assert len(recorded_warnings) == 0


def test_percentile_interval_matches_numpy_and_rejects_invalid() -> None:
    samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    lo, hi = percentile_interval(samples, lower=10.0, upper=90.0)
    assert lo == float(np.percentile(samples, 10.0, method="linear"))
    assert hi == float(np.percentile(samples, 90.0, method="linear"))

    # Non-grid [1, 2, 4, 8] with lower=10, upper=90 gives 1.3 and 6.8
    non_grid = np.array([1.0, 2.0, 4.0, 8.0])
    ng_lo, ng_hi = percentile_interval(non_grid, lower=10.0, upper=90.0)
    assert abs(ng_lo - 1.3) < 1e-12
    assert abs(ng_hi - 6.8) < 1e-12

    with pytest.raises(ValueError, match="empty"):
        percentile_interval(np.array([]))

    with pytest.raises(ValueError, match="non-finite"):
        percentile_interval(np.array([1.0, np.nan, 3.0]))

    with pytest.raises(ValueError, match="Invalid percentile bounds"):
        percentile_interval(samples, lower=95.0, upper=5.0)


def test_spearman_rho_cases() -> None:
    # 1. Perfect +1
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y = np.array([1.0, 5.0, 9.0, 10.0, 100.0])
    assert abs(spearman_rho(x, y) - 1.0) < 1e-12

    # 2. Perfect -1
    y_rev = np.array([100.0, 50.0, 20.0, 5.0, -1.0])
    assert abs(spearman_rho(x, y_rev) - (-1.0)) < 1e-12

    # 3. Hand-computed tie case from prompt:
    # x=[1,2,2,3], y=[1,3,2,4] -> 0.9486832980505138
    x_tie = np.array([1.0, 2.0, 2.0, 3.0])
    y_tie = np.array([1.0, 3.0, 2.0, 4.0])
    expected_rho = 0.9486832980505138
    assert abs(spearman_rho(x_tie, y_tie) - expected_rho) < 1e-14

    # 4. Fewer than 3 pairs -> NaN
    assert math.isnan(spearman_rho(np.array([1.0, 2.0]), np.array([1.0, 2.0])))

    # 5. Constant rank vector -> NaN (both constant y and constant x)
    assert math.isnan(spearman_rho(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0])))
    assert math.isnan(spearman_rho(np.array([5.0, 5.0, 5.0]), np.array([1.0, 2.0, 3.0])))

    # 6. NaN pairs ignored
    x_nan = np.array([1.0, 2.0, np.nan, 2.0, 3.0])
    y_nan = np.array([1.0, 3.0, 99.0, 2.0, 4.0])
    assert abs(spearman_rho(x_nan, y_nan) - expected_rho) < 1e-14


def test_log_mae_ratio_and_spearman_rows() -> None:
    # b == 0, b < 0, b NaN, a inf each give NaN
    a = np.array([10.0, 10.0, 10.0, float("inf"), 20.0])
    b = np.array([0.0, -1.0, np.nan, 5.0, 10.0])
    r = log_mae_ratio(a, b)
    assert math.isnan(r[0])  # b == 0
    assert math.isnan(r[1])  # b < 0
    assert math.isnan(r[2])  # b NaN
    assert math.isnan(r[3])  # a inf
    assert abs(r[4] - math.log(2.0)) < 1e-12

    x = np.array([1.0, 2.0, 3.0, 4.0])
    mat = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],  # rho = +1
            [4.0, 3.0, 2.0, 1.0],  # rho = -1
        ]
    )
    s_rows = spearman_rows(x, mat)
    np.testing.assert_allclose(s_rows, [1.0, -1.0])


def test_lower_volume_point_synthetic_panel() -> None:
    # 6 series to test exclusions and drops:
    # Series 0: include=False -> ignored (not candidate, not dropped)
    # Series 1: volume=nan -> ignored (not candidate, not dropped)
    # Series 2: b MAE == 0 -> candidate, but invalid ratio -> dropped
    # Series 3: all-NaN column -> candidate, but invalid ratio -> dropped
    # Series 4: normal
    # Series 5: normal
    T, S = 4, 6
    err_a = np.ones((T, S))
    err_b = np.ones((T, S))
    err_b[:, 2] = 0.0  # Series 2: b MAE == 0 -> dropped
    err_a[:, 3] = np.nan  # Series 3: all NaN -> dropped
    err_b[:, 3] = np.nan
    volume = np.array([10.0, np.nan, 30.0, 40.0, 50.0, 60.0])
    include = np.array([False, True, True, True, True, True])

    rho_drop, n_used_drop, n_drop = lower_volume_point(err_a, err_b, volume, include)
    assert math.isnan(rho_drop)  # n_used = 2 < 3 -> NaN rho
    assert n_used_drop == 2
    assert n_drop == 2

    # Hand-computed 5-series case:
    # 5 series: volumes 100, 200, 300, 400, 500
    # MAE_a: [1, 2, 3, 4, 5]
    # MAE_b: [5, 4, 3, 2, 1]
    # Ratio a/b: [0.2, 0.5, 1.0, 2.0, 5.0] strictly increasing -> rho == 1.0
    T5 = 3
    err_a5 = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), (T5, 1))
    err_b5 = np.tile(np.array([5.0, 4.0, 3.0, 2.0, 1.0]), (T5, 1))
    volume5 = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    include5 = np.ones(5, dtype=np.bool_)

    rho5, n_used5, n_drop5 = lower_volume_point(err_a5, err_b5, volume5, include5)
    assert abs(rho5 - 1.0) < 1e-12
    assert n_used5 == 5
    assert n_drop5 == 0


def test_paired_macro_samples() -> None:
    T, S = 6, 3
    rng = np.random.default_rng(20261129)
    err_a = rng.uniform(2.0, 8.0, size=(T, S))
    err_b = rng.uniform(1.0, 5.0, size=(T, S))

    # Series 0 has NaNs in ticks 0..2
    err_a[0:3, 0] = np.nan
    err_b[0:3, 0] = np.nan

    weights = np.ones((2, T), dtype=np.int32)
    # Resample 1 zeroes out ticks 3..5 so Series 0 has 0 weight on valid ticks
    weights[1, 3:6] = 0

    include = np.array([True, True, True], dtype=np.bool_)
    scale = np.array([2.0, 1.0, 4.0], dtype=np.float64)

    # 1. Point and samples computation with zero-weight series dropped in resample 1
    pt, samp = paired_macro_samples(err_a, err_b, weights, include, scale=scale)
    assert math.isfinite(pt)
    assert samp.shape == (2,)
    assert math.isfinite(samp[0])
    assert math.isfinite(samp[1])

    # 2. Identity A - A = 0
    pt_zero, samp_zero = paired_macro_samples(err_a, err_a, weights, include, scale=scale)
    assert pt_zero == 0.0
    np.testing.assert_allclose(samp_zero, 0.0)

    # 3. Unit weights: samples[0] == point
    unit_w = np.ones((1, T), dtype=np.int32)
    pt_u, samp_u = paired_macro_samples(err_a, err_b, unit_w, include, scale=scale)
    assert abs(pt_u - samp_u[0]) < 1e-12

    # 4. Shape mismatch raises
    with pytest.raises(ValueError, match="Shape mismatch"):
        paired_macro_samples(err_a, err_b[:4, :], weights, include)

    # 5. NaN pattern mismatch raises
    err_diff_nan = err_b.copy()
    err_diff_nan[0, 0] = 5.0  # Was NaN
    with pytest.raises(ValueError, match="NaN patterns.*differ"):
        paired_macro_samples(err_a, err_diff_nan, weights, include)


def test_lower_volume_samples() -> None:
    T, S = 6, 4
    rng = np.random.default_rng(20261130)
    err_a = rng.uniform(2.0, 8.0, size=(T, S))
    err_b = rng.uniform(1.0, 5.0, size=(T, S))

    # Series 0 valid only at ticks 0..2
    err_a[3:, 0] = np.nan
    err_b[3:, 0] = np.nan

    volume = np.array([10.0, 20.0, 30.0, 40.0])
    include = np.array([True, True, True, True])

    weights = np.ones((2, T), dtype=np.int32)
    # Resample 1 zeroes out ticks 0..2 -> Series 0 dropped -> remaining valid = 3
    weights[1, 0:3] = 0

    samp = lower_volume_samples(err_a, err_b, volume, include, weights)
    assert samp.shape == (2,)
    assert math.isfinite(samp[0])
    assert math.isfinite(samp[1])

    # Unit weights equals lower_volume_point
    unit_w = np.ones((1, T), dtype=np.int32)
    pt_rho, _, _ = lower_volume_point(err_a, err_b, volume, include)
    unit_samp = lower_volume_samples(err_a, err_b, volume, include, unit_w)
    assert abs(unit_samp[0] - pt_rho) < 1e-12

    # Zeroing out enough series so valid pairs < 3 gives NaN
    weights_drop_many = np.ones((1, T), dtype=np.int32)
    # Series 1 also valid only at 0..2
    err_a[3:, 1] = np.nan
    err_b[3:, 1] = np.nan
    weights_drop_many[0, 0:3] = 0  # Series 0 and 1 dropped -> only 2 series left < 3
    samp_nan = lower_volume_samples(err_a, err_b, volume, include, weights_drop_many)
    assert math.isnan(samp_nan[0])


def test_lower_volume_point_include_handling() -> None:
    """Verify lower_volume_point filters include=False without counting them as dropped."""
    # 5 series:
    # Series 0..3: included, strictly increasing ratios vs volume
    # volumes: [10, 20, 30, 40]
    # MAE_a: [1, 2, 3, 4]
    # MAE_b: [4, 3, 2, 1]
    # ratios: [0.25, 0.6667, 1.5, 4.0] -> strictly increasing with volume -> rho == 1.0
    # Series 4: include=False, volume=50. If included, MAE_a=1.0, MAE_b=100.0 (ratio 0.01)
    # which would change rho from 1.0 to 0.0.
    T = 2
    volume = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    include = np.array([True, True, True, True, False])

    err_a = np.tile([1.0, 2.0, 3.0, 4.0, 1.0], (T, 1))
    err_b = np.tile([4.0, 3.0, 2.0, 1.0, 100.0], (T, 1))

    rho, n_used, n_dropped = lower_volume_point(err_a, err_b, volume, include)
    assert n_used == 4
    assert n_dropped == 0
    assert abs(rho - 1.0) < 1e-12

    # If series 4 was included, rho would change:
    rho_all, n_used_all, _ = lower_volume_point(err_a, err_b, volume, np.ones(5, dtype=bool))
    assert n_used_all == 5
    assert abs(rho_all - 0.0) < 1e-12

    # Assert that n_dropped does NOT count include=False series even if their MAE is 0 or NaN
    err_b_zero = err_b.copy()
    err_b_zero[:, 4] = 0.0  # Excluded series has 0 MAE (invalid ratio if it were evaluated)
    rho_z, n_used_z, n_dropped_z = lower_volume_point(err_a, err_b_zero, volume, include)
    assert n_used_z == 4
    assert n_dropped_z == 0
    assert abs(rho_z - 1.0) < 1e-12


def test_lower_volume_samples_candidate_selection() -> None:
    """Verify candidate filtering (include and finite volume) in lower_volume_samples."""
    T, B = 4, 2
    volume = np.array([10.0, 20.0, 30.0, 40.0, 50.0, np.nan])
    include = np.array([True, True, True, True, False, True])

    # Series 0..3:
    # v = [10, 20, 30, 40]
    # ratio = [0.25, 0.6667, 1.5, 4.0] -> strictly increasing with volume -> rho == 1.0
    # Series 4 (include=False):
    # v = 50, ratio = 0.01 -> if wrongly included, rho becomes 0.0 != 1.0
    # Series 5 (NaN volume):
    # if treated as candidate with finite volume (e.g. 60.0), ratio = 0.5 -> rho becomes 0.4 != 1.0
    err_a = np.tile([1.0, 2.0, 3.0, 4.0, 1.0, 1.0], (T, 1))
    err_b = np.tile([4.0, 3.0, 2.0, 1.0, 100.0, 2.0], (T, 1))
    weights = np.ones((B, T), dtype=np.int32)

    samp = lower_volume_samples(err_a, err_b, volume, include, weights)
    assert samp.shape == (B,)
    assert abs(samp[0] - 1.0) < 1e-12
    assert abs(samp[1] - 1.0) < 1e-12

    # Verify that if series 4 were included, rho would be 0.0 != 1.0
    v_s4 = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    inc_s4 = np.array([True, True, True, True, True])
    samp_s4 = lower_volume_samples(err_a[:, :5], err_b[:, :5], v_s4, inc_s4, weights)
    assert abs(samp_s4[0] - 0.0) < 1e-12
    assert abs(samp_s4[1] - 0.0) < 1e-12

    # Verify that if series 5 were treated as a candidate with volume 60.0, rho would be 0.4 != 1.0
    v_s5 = np.array([10.0, 20.0, 30.0, 40.0, 60.0])
    inc_s5 = np.array([True, True, True, True, True])
    err_a_s5 = err_a[:, [0, 1, 2, 3, 5]]
    err_b_s5 = err_b[:, [0, 1, 2, 3, 5]]
    samp_s5 = lower_volume_samples(err_a_s5, err_b_s5, v_s5, inc_s5, weights)
    assert abs(samp_s5[0] - 0.4) < 1e-12
    assert abs(samp_s5[1] - 0.4) < 1e-12


def test_lower_volume_samples_row_alignment() -> None:
    """Verify each resample row in weights aligns correctly with lower_volume_point."""
    volume = np.array([10.0, 20.0, 30.0, 40.0])
    include = np.array([True, True, True, True])

    # Three ticks with distinct, hand-computable Spearman rho values:
    # Tick 0: ratios [0.25, 0.667, 1.5, 4.0] -> ranks [1, 2, 3, 4] -> rho = +1.0
    # Tick 1: ratios [4.0, 1.5, 0.667, 0.25] -> ranks [4, 3, 2, 1] -> rho = -1.0
    # Tick 2: ratios [2.0, 4.0, 1.0, 3.0]    -> ranks [2, 4, 1, 3] -> rho = 0.0
    err_a = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
            [2.0, 4.0, 1.0, 3.0],
        ]
    )
    err_b = np.array(
        [
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )

    # Three resamples isolating each individual tick:
    weights = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.int32,
    )

    samp = lower_volume_samples(err_a, err_b, volume, include, weights)
    assert samp.shape == (3,)

    # Expected values for each row:
    assert abs(samp[0] - 1.0) < 1e-12
    assert abs(samp[1] - (-1.0)) < 1e-12
    assert abs(samp[2] - 0.0) < 1e-12

    # Assert samp[b] equals lower_volume_point computed on matrix restricted to kept ticks:
    pt0, _, _ = lower_volume_point(err_a[0:1, :], err_b[0:1, :], volume, include)
    pt1, _, _ = lower_volume_point(err_a[1:2, :], err_b[1:2, :], volume, include)
    pt2, _, _ = lower_volume_point(err_a[2:3, :], err_b[2:3, :], volume, include)

    assert abs(samp[0] - pt0) < 1e-12
    assert abs(samp[1] - pt1) < 1e-12
    assert abs(samp[2] - pt2) < 1e-12
