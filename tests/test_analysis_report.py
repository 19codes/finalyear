"""Tests for pure analysis calculations, rule labels, oracle verification, and rendering."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from driftcl.analysis.gate import GateError, TierSummary
from driftcl.analysis.panel import SeriesInfo, SeriesKey, tier_mask
from driftcl.analysis.report import (
    BLOCK_LENGTHS,
    DEFAULT_EXPECTED_RUNS,
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    EXPECTED_META_SHA256,
    EXPECTED_SERIES_SHA256,
    FORMAL_PAIRS,
    FORMAL_TIERS,
    PRIMARY_BLOCK_LENGTH,
    ForecastAnalysisResult,
    GateCheckRow,
    LowerVolumeRow,
    PairedBootstrapRow,
    ProvenanceMetadata,
    RunRecord,
    SeedIdentityRow,
    analyze_and_render,
    classify_distinguishability,
    classify_interpretation,
    classify_interval_sign,
    classify_lower_volume_verdict,
    compute_analysis_results,
    evaluate_seed_average_identity,
    make_block_weights,
    render_forecast_analysis_markdown,
)
from driftcl.config import EvaluationConfig


def _make_oracle_panel(
    seed: int = 7,
) -> tuple[
    dict[str, np.ndarray],
    SeriesInfo,
    np.ndarray,
    ProvenanceMetadata,
]:
    """Build the independent-oracle benchmark problem (T=60, S=9)."""
    rng = np.random.default_rng(seed)
    T = 60
    S = 9
    sids: tuple[SeriesKey, ...] = (
        ("Cat_1", "Whse_A"),
        ("Cat_2", "Whse_A"),
        ("Cat_3", "Whse_A"),
        ("Cat_4", "Whse_B"),
        ("Cat_5", "Whse_B"),
        ("Cat_6", "Whse_B"),
        ("Cat_7", "Whse_C"),
        ("Cat_8", "Whse_C"),
        ("Cat_9", "Whse_C"),
    )
    tiers = (
        "core",
        "core",
        "core",
        "extended",
        "extended",
        "extended",
        "sparse",
        "sparse",
        "sparse",
    )
    scale = np.array([1.0, 2.0, 0.5, 1.5, np.nan, 3.0, 1.0, 0.0, 2.5], dtype=np.float64)
    mae_included = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=np.bool_)
    mase_included = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.bool_)
    volume = rng.uniform(1.0, 50.0, size=S)

    info = SeriesInfo(
        series_ids=sids,
        tiers=tiers,
        scale=scale,
        mae_included=mae_included,
        mase_included=mase_included,
        volume=volume,
    )

    base = rng.uniform(0.5, 4.0, size=(T, S))
    base[50:, 0] = np.nan
    base[::3, 6] = np.nan

    abs_err_by_model = {
        "static": base * 1.0,
        "full-retrain": base * rng.uniform(0.9, 1.0, size=(T, S)),
        "naive-retrain": base * rng.uniform(0.9, 1.05, size=(T, S)),
        "lightgbm": base * rng.uniform(0.85, 1.1, size=(T, S)),
    }
    tick_years = np.repeat(np.array([2013, 2014, 2015, 2016], dtype=np.int32), T // 4)

    eval_cfg = EvaluationConfig(
        eval_start_tick=20,
        min_history_days=10,
        mase_seasonal_period=2,
        mase_warmup_days=10,
    )
    prov = ProvenanceMetadata(
        command_line="oracle-test",
        git_sha="deadbeef",
        git_clean=True,
        data_series_sha256="A" * 64,
        data_meta_sha256="B" * 64,
        eval_config=eval_cfg,
        n_resamples=300,
        seed=11,
        block_lengths=BLOCK_LENGTHS,
        python_version="3.11.0",
        numpy_version="1.26.0",
        pandas_version="2.2.0",
        runs=(),
    )
    return abs_err_by_model, info, tick_years, prov


def _brute_ci(
    L: int,
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    info: SeriesInfo,
    tier: str,
    metric: str,
    n_resamples: int,
    seed: int,
) -> tuple[float, tuple[float, float]]:
    """Independent brute-force oracle for paired macro differences and intervals."""
    T, S = mat_a.shape
    w = make_block_weights(T, L, n_resamples, np.random.default_rng(seed))
    t_mask = np.array([t == tier for t in info.tiers], dtype=np.bool_)
    if metric == "mase":
        inc = info.mase_included & t_mask & np.isfinite(info.scale) & (info.scale > 0.0)
    else:
        inc = info.mae_included & t_mask

    # Brute-force point difference
    pts_a: list[float] = []
    pts_b: list[float] = []
    for s in range(S):
        if not inc[s]:
            continue
        valid_a = ~np.isnan(mat_a[:, s])
        valid_b = ~np.isnan(mat_b[:, s])
        if np.any(valid_a):
            val_a = float(np.mean(mat_a[valid_a, s]))
            pts_a.append(val_a / float(info.scale[s]) if metric == "mase" else val_a)
        if np.any(valid_b):
            val_b = float(np.mean(mat_b[valid_b, s]))
            pts_b.append(val_b / float(info.scale[s]) if metric == "mase" else val_b)
    point_diff = float(np.mean(pts_a) - np.mean(pts_b))

    # Brute-force resample loop
    diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        vals_a: list[float] = []
        vals_b: list[float] = []
        for s in range(S):
            if not inc[s]:
                continue
            valid = ~np.isnan(mat_a[:, s])
            ww = w[b][valid].astype(np.float64)
            w_sum = float(np.sum(ww))
            if w_sum == 0.0:
                continue
            mae_a = float(np.sum(mat_a[valid, s] * ww) / w_sum)
            mae_b = float(np.sum(mat_b[valid, s] * ww) / w_sum)
            if metric == "mase":
                sc = float(info.scale[s])
                vals_a.append(mae_a / sc)
                vals_b.append(mae_b / sc)
            else:
                vals_a.append(mae_a)
                vals_b.append(mae_b)
        diffs[b] = float(np.mean(vals_a) - np.mean(vals_b))

    lo, hi = np.percentile(diffs, [2.5, 97.5], method="linear")
    return point_diff, (float(lo), float(hi))


def _brute_spearman_pandas(x: Sequence[float], y: Sequence[float]) -> float:
    """Independent Spearman using pandas average ranks and Pearson correlation."""
    rx = pd.Series(x, dtype=float).rank(method="average").to_numpy()
    ry = pd.Series(y, dtype=float).rank(method="average").to_numpy()
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    denom = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(dx * dy) / denom)


def test_oracle_bootstrap_intervals_and_points() -> None:
    """Test B1: all 36 bootstrap rows x 3 block lengths match brute-force oracle to 1e-9."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    res = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        lower_volume_primary=("lightgbm", "full-retrain"),
        lower_volume_secondary=(("lightgbm", "naive-retrain"), ("lightgbm", "static")),
    )

    assert len(res.bootstrap_rows) == 36  # 2 metrics x 3 tiers x 6 pairs
    for row in res.bootstrap_rows:
        m_key = "mase" if row.metric == "macro_mase" else "mae"
        for lbl in BLOCK_LENGTHS:
            exp_pt, exp_ci = _brute_ci(
                lbl,
                abs_err[row.model_a],
                abs_err[row.model_b],
                info,
                row.tier,
                m_key,
                prov.n_resamples,
                prov.seed,
            )
            assert abs(row.point_diff - exp_pt) < 1e-9
            assert abs(row.ci_by_l[lbl][0] - exp_ci[0]) < 1e-9
            assert abs(row.ci_by_l[lbl][1] - exp_ci[1]) < 1e-9


def test_oracle_interpretation_rows() -> None:
    """Test B2: interpretation rows match brute-force L=20 sign classes and rule."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    res = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
    )

    assert len(res.interpretation_rows) == 18  # 3 tiers x 6 pairs
    for ir in res.interpretation_rows:
        _, mae_ci_20 = _brute_ci(
            20,
            abs_err[ir.model_a],
            abs_err[ir.model_b],
            info,
            ir.tier,
            "mae",
            prov.n_resamples,
            prov.seed,
        )
        _, mase_ci_20 = _brute_ci(
            20,
            abs_err[ir.model_a],
            abs_err[ir.model_b],
            info,
            ir.tier,
            "mase",
            prov.n_resamples,
            prov.seed,
        )
        exp_mae_cls = classify_interval_sign(mae_ci_20)
        exp_mase_cls = classify_interval_sign(mase_ci_20)
        exp_lbl = "interpretable" if exp_mae_cls == exp_mase_cls else "metric-dependent"
        assert ir.mae_class == exp_mae_cls
        assert ir.mase_class == exp_mase_cls
        assert ir.label == exp_lbl

    # Additional targeted check: metric-dependent L=20 (MAE negative, MASE positive)
    # and L=5 differs from L=20 so passing L=5 fails.
    T = 60
    sids: tuple[SeriesKey, ...] = (("C1", "W1"), ("C2", "W2"), ("C3", "W3"))
    info_m = SeriesInfo(
        series_ids=sids,
        tiers=("core", "core", "core"),
        scale=np.array([1.0, 100.0, 100.0]),
        mae_included=np.array([True, True, True]),
        mase_included=np.array([True, True, True]),
        volume=np.array([10.0, 20.0, 30.0]),
    )
    # Series 0 (small scale=1.0): A has slightly larger error -> positive MASE diff
    # Series 1 & 2 (large scale=100.0): A has much smaller error -> negative MAE diff
    err_a = np.tile([3.0, 1.0, 1.0], (T, 1))
    err_b = np.tile([1.0, 10.0, 10.0], (T, 1))
    # Vary ticks in block length 5 vs 20
    err_a[:5, :] = 10.0
    err_b[:5, :] = 1.0

    prov_m = ProvenanceMetadata(
        command_line="test",
        git_sha="abc",
        git_clean=True,
        data_series_sha256="A" * 64,
        data_meta_sha256="B" * 64,
        eval_config=prov.eval_config,
        n_resamples=50,
        seed=11,
        block_lengths=BLOCK_LENGTHS,
        python_version="3.11",
        numpy_version="1.26",
        pandas_version="2.2",
        runs=(),
    )
    res_m = compute_analysis_results(
        {"lightgbm": err_a, "full-retrain": err_b},
        info_m,
        tick_years,
        prov_m,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(("lightgbm", "full-retrain"),),
        lower_volume_primary=None,
        lower_volume_secondary=(),
    )
    ir_core = [r for r in res_m.interpretation_rows if r.tier == "core"][0]
    _, ci_mae_20 = _brute_ci(20, err_a, err_b, info_m, "core", "mae", 50, 11)
    _, ci_mase_20 = _brute_ci(20, err_a, err_b, info_m, "core", "mase", 50, 11)
    assert ci_mae_20[1] < 0.0
    assert ci_mase_20[0] > 0.0
    assert ir_core.mae_class == "negative"
    assert ir_core.mase_class == "positive"
    assert ir_core.label == "metric-dependent"


def test_oracle_lower_volume_and_nan_resamples() -> None:
    """Test B3: lower-volume oracle with zero-MAE drop, swap direction, and NaN resamples."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    # Inject a monotonically volume-dependent error ratio + zero-MAE drop on series 3:
    # Candidate series (mae_included & finite volume) are indices 0..7 (8 is excluded).
    # Set series 3 to 0.0 error in lightgbm so it is counted in n_dropped = 1!
    T = 60
    for s_idx in range(8):
        abs_err["full-retrain"][:, s_idx] = 10.0
        # Increasing ratio with volume for lightgbm:
        abs_err["lightgbm"][:, s_idx] = 1.0 + 0.1 * float(info.volume[s_idx])
    abs_err["lightgbm"][:, 3] = 0.0  # dropped due to 0 MAE
    # Preserve original NaN pattern from _make_oracle_panel:
    abs_err["lightgbm"][50:, 0] = np.nan
    abs_err["lightgbm"][::3, 6] = np.nan
    abs_err["full-retrain"][50:, 0] = np.nan
    abs_err["full-retrain"][::3, 6] = np.nan

    res = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        lower_volume_primary=("lightgbm", "full-retrain"),
        lower_volume_secondary=(("lightgbm", "naive-retrain"), ("lightgbm", "static")),
    )

    lv_map = {(r.model_a, r.model_b): r for r in res.lower_volume_rows}
    assert len(lv_map) == 3

    for pa, pb in [
        ("lightgbm", "full-retrain"),
        ("lightgbm", "naive-retrain"),
        ("lightgbm", "static"),
    ]:
        row = lv_map[(pa, pb)]
        # Brute-force point rho
        v_used: list[float] = []
        r_used: list[float] = []
        n_dropped = 0
        for s in range(len(info.series_ids)):
            if not info.mae_included[s] or not math.isfinite(info.volume[s]):
                continue
            va = abs_err[pa][~np.isnan(abs_err[pa][:, s]), s]
            vb = abs_err[pb][~np.isnan(abs_err[pb][:, s]), s]
            if va.size == 0 or vb.size == 0:
                n_dropped += 1
                continue
            ma, mb = float(np.mean(va)), float(np.mean(vb))
            if ma <= 0.0 or mb <= 0.0:
                n_dropped += 1
                continue
            v_used.append(float(info.volume[s]))
            r_used.append(math.log(ma / mb))
        exp_rho = _brute_spearman_pandas(v_used, r_used)
        assert row.n_used == len(v_used)
        assert row.n_dropped == n_dropped
        assert abs(row.rho_point - exp_rho) < 1e-12

        # Brute-force resample intervals
        for lbl in BLOCK_LENGTHS:
            w = make_block_weights(T, lbl, prov.n_resamples, np.random.default_rng(prov.seed))
            rhos = np.full(prov.n_resamples, np.nan, dtype=np.float64)
            for b in range(prov.n_resamples):
                bv: list[float] = []
                br: list[float] = []
                for s in range(len(info.series_ids)):
                    if not info.mae_included[s] or not math.isfinite(info.volume[s]):
                        continue
                    valid = ~np.isnan(abs_err[pa][:, s])
                    ww = w[b][valid].astype(np.float64)
                    ws = float(np.sum(ww))
                    if ws == 0.0:
                        continue
                    ma = float(np.sum(abs_err[pa][valid, s] * ww) / ws)
                    mb = float(np.sum(abs_err[pb][valid, s] * ww) / ws)
                    if ma <= 0.0 or mb <= 0.0:
                        continue
                    bv.append(float(info.volume[s]))
                    br.append(math.log(ma / mb))
                if len(bv) >= 3:
                    rhos[b] = _brute_spearman_pandas(bv, br)
            fin = rhos[np.isfinite(rhos)]
            exp_nan = int(rhos.size - fin.size)
            exp_lo, exp_hi = np.percentile(fin, [2.5, 97.5], method="linear")
            assert row.n_nan_by_l[lbl] == exp_nan
            assert abs(row.ci_by_l[lbl][0] - float(exp_lo)) < 1e-12
            assert abs(row.ci_by_l[lbl][1] - float(exp_hi)) < 1e-12

    # Check primary direction: swapping A and B reverses sign of rho_point
    prim = lv_map[("lightgbm", "full-retrain")]
    assert prim.n_dropped == 1
    assert prim.n_used == 7
    assert prim.rho_point > 0.99
    res_swap = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(),
        lower_volume_primary=("full-retrain", "lightgbm"),
        lower_volume_secondary=(),
    )
    assert res_swap.lower_volume_rows[0].rho_point < -0.99

    # Case 2: 3 candidate series where some resamples have < 3 valid pairs -> n_nan > 0
    T_nan = 80
    sids_3: tuple[SeriesKey, ...] = (("C1", "W1"), ("C2", "W2"), ("C3", "W3"))
    info_3 = SeriesInfo(
        series_ids=sids_3,
        tiers=("core", "core", "core"),
        scale=np.array([1.0, 1.0, 1.0]),
        mae_included=np.array([True, True, True]),
        mase_included=np.array([True, True, True]),
        volume=np.array([10.0, 20.0, 30.0]),
    )
    # Series 0 valid only in ticks 0..1 so all L in (20, 5, 60) drop it in some resamples
    err_3a = np.tile([1.0, 2.0, 3.0], (T_nan, 1))
    err_3b = np.tile([3.0, 2.0, 1.0], (T_nan, 1))
    err_3a[2:, 0] = np.nan
    err_3b[2:, 0] = np.nan
    tick_years_nan = np.full(T_nan, 2013, dtype=np.int32)

    res_nan = compute_analysis_results(
        {"lightgbm": err_3a, "full-retrain": err_3b},
        info_3,
        tick_years_nan,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(),
        lower_volume_primary=("lightgbm", "full-retrain"),
        lower_volume_secondary=(),
    )
    lv_nan = res_nan.lower_volume_rows[0]
    for lbl in BLOCK_LENGTHS:
        w = make_block_weights(T_nan, lbl, prov.n_resamples, np.random.default_rng(prov.seed))
        # Series 0 valid ticks 0..1 -> row has NaN iff sum(w[b, 0:2]) == 0
        exp_nan_cnt = int(np.sum(np.sum(w[:, :2], axis=1) == 0))
        assert exp_nan_cnt > 0
        assert lv_nan.n_nan_by_l[lbl] == exp_nan_cnt


def test_oracle_median_log_ratio_per_tier() -> None:
    """Test B4: median r_s uses median (not mean) and respects tier masks."""
    T = 60
    # 4 core series (even number so median != mean), 2 extended, 2 sparse
    sids: tuple[SeriesKey, ...] = (
        ("C1", "W1"),
        ("C2", "W1"),
        ("C3", "W1"),
        ("C4", "W1"),
        ("E1", "W2"),
        ("E2", "W2"),
        ("Sp1", "W3"),
        ("Sp2", "W3"),
    )
    info = SeriesInfo(
        series_ids=sids,
        tiers=("core", "core", "core", "core", "extended", "extended", "sparse", "sparse"),
        scale=np.ones(8, dtype=np.float64),
        mae_included=np.ones(8, dtype=np.bool_),
        mase_included=np.ones(8, dtype=np.bool_),
        volume=np.full(8, 10.0),
    )
    # Core ratios A/B: [1, 1, 2, 100] -> log ratios [0, 0, log(2), log(100)]
    # median = (0 + log(2)) / 2 != mean
    err_a = np.tile([1.0, 1.0, 2.0, 100.0, 5.0, 5.0, 0.1, 0.1], (T, 1))
    err_b = np.tile([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0], (T, 1))
    tick_years = np.full(T, 2013, dtype=np.int32)
    prov = ProvenanceMetadata(
        command_line="test",
        git_sha="abc",
        git_clean=True,
        data_series_sha256="A" * 64,
        data_meta_sha256="B" * 64,
        eval_config=EvaluationConfig(
            eval_start_tick=15, min_history_days=10, mase_seasonal_period=2
        ),
        n_resamples=20,
        seed=11,
        block_lengths=BLOCK_LENGTHS,
        python_version="3.11",
        numpy_version="1.26",
        pandas_version="2.2",
        runs=(),
    )

    res = compute_analysis_results(
        {"lightgbm": err_a, "full-retrain": err_b},
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(),
        lower_volume_primary=("lightgbm", "full-retrain"),
        lower_volume_secondary=(),
    )
    med_by_tier = {r.tier: r for r in res.median_log_ratio_rows}
    expected_core_med = math.log(2.0) / 2.0
    expected_core_mean = (math.log(2.0) + math.log(100.0)) / 4.0
    assert med_by_tier["core"].n_valid == 4
    assert abs(med_by_tier["core"].median_r_s - expected_core_med) < 1e-12
    assert abs(med_by_tier["core"].median_r_s - expected_core_mean) > 0.5
    assert abs(med_by_tier["extended"].median_r_s - math.log(5.0)) < 1e-12
    assert abs(med_by_tier["sparse"].median_r_s - math.log(0.01)) < 1e-12


def test_oracle_win_counts() -> None:
    """Test B5: win_counts exact with ties, swap reverses counts, excluded ignored."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    # Craft explicit errors across 9 series:
    # Core (0, 1, 2):
    #   s0: lgbm 2.0 < full 4.0 -> A lower
    #   s1: lgbm 3.0 == full 3.0 -> tie
    #   s2: lgbm 5.0 > full 1.0 -> B lower
    # Sparse (6, 7, 8):
    #   s6: lgbm 1.0 < full 2.0 -> A lower
    #   s7: lgbm 1.0 < full 2.0 -> A lower
    #   s8: mae_included=False (lgbm 1.0, full 10.0) -> MUST NOT COUNT!
    for idx, (va, vb) in enumerate(
        [
            (2.0, 4.0),
            (3.0, 3.0),
            (5.0, 1.0),
            (1.0, 5.0),
            (2.0, 4.0),
            (2.0, 4.0),
            (1.0, 2.0),
            (1.0, 2.0),
            (1.0, 10.0),
        ]
    ):
        abs_err["lightgbm"][:, idx] = va
        abs_err["full-retrain"][:, idx] = vb
    # Preserve NaN pattern
    for m in abs_err.values():
        m[50:, 0] = np.nan
        m[::3, 6] = np.nan

    res_ab = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(("lightgbm", "full-retrain"),),
        lower_volume_primary=None,
        lower_volume_secondary=(),
    )
    wc_ab = {r.tier: r for r in res_ab.win_count_rows}
    assert (wc_ab["core"].a_lower, wc_ab["core"].b_lower, wc_ab["core"].ties) == (1, 1, 1)
    assert (wc_ab["extended"].a_lower, wc_ab["extended"].b_lower, wc_ab["extended"].ties) == (
        3,
        0,
        0,
    )
    # Sparse series 8 is mae_included=False -> only s6 and s7 count!
    assert (wc_ab["sparse"].a_lower, wc_ab["sparse"].b_lower, wc_ab["sparse"].ties) == (2, 0, 0)

    # Swap A and B -> a_lower and b_lower swap
    res_ba = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(("full-retrain", "lightgbm"),),
        lower_volume_primary=None,
        lower_volume_secondary=(),
    )
    wc_ba = {r.tier: r for r in res_ba.win_count_rows}
    assert (wc_ba["extended"].a_lower, wc_ba["extended"].b_lower, wc_ba["extended"].ties) == (
        0,
        3,
        0,
    )
    assert (wc_ba["sparse"].a_lower, wc_ba["sparse"].b_lower, wc_ba["sparse"].ties) == (0, 2, 0)


def test_oracle_mase_scale_check() -> None:
    """Test B6: scale quantiles, scale/volume quantiles, top3_share (k=3 != k=2), median_mase."""
    T = 60
    # 11 series: 5 core (all MASE-valid), 3 extended (one NaN scale), 3 sparse (one 0.0 scale)
    sids: tuple[SeriesKey, ...] = tuple((f"Cat_{i}", f"Whse_{i % 3}") for i in range(11))
    tiers = (
        "core",
        "core",
        "core",
        "core",
        "core",
        "extended",
        "extended",
        "extended",
        "sparse",
        "sparse",
        "sparse",
    )
    scale = np.array([1.0, 2.0, 4.0, 5.0, 10.0, 1.5, np.nan, 3.0, 1.0, 0.0, 2.5], dtype=np.float64)
    mae_inc = np.ones(11, dtype=np.bool_)
    mase_inc = np.array(
        [True, True, True, True, True, True, False, True, True, True, True], dtype=np.bool_
    )
    # Volume distinct from scale so scale/volume != volume/scale
    volume = np.array([10.0, 20.0, 50.0, 25.0, 5.0, 12.0, 8.0, 30.0, 15.0, 4.0, 25.0])
    info = SeriesInfo(
        series_ids=sids,
        tiers=tiers,
        scale=scale,
        mae_included=mae_inc,
        mase_included=mase_inc,
        volume=volume,
    )

    # Core per-series MAEs chosen so MAE/scale = [1.0, 2.0, 4.0, 8.0, 16.0]
    # Note: top2 = (16+8)/31 = 24/31, top3 = (16+8+4)/31 = 28/31, top4 = 30/31 -> all distinct!
    # Also unscaled core MAEs = [1.0, 4.0, 16.0, 40.0, 160.0] -> median MAE=16.0 != median MASE=4.0!
    core_maes = np.array([1.0, 4.0, 16.0, 40.0, 160.0])
    other_maes = np.array([2.0, 3.0, 6.0, 3.0, 5.0, 7.5])
    err_static = np.tile(np.concatenate([core_maes, other_maes]), (T, 1))
    err_lgbm = err_static * 0.5
    tick_years = np.full(T, 2013, dtype=np.int32)
    prov = ProvenanceMetadata(
        command_line="test",
        git_sha="abc",
        git_clean=True,
        data_series_sha256="A" * 64,
        data_meta_sha256="B" * 64,
        eval_config=EvaluationConfig(
            eval_start_tick=15, min_history_days=10, mase_seasonal_period=2
        ),
        n_resamples=20,
        seed=11,
        block_lengths=BLOCK_LENGTHS,
        python_version="3.11",
        numpy_version="1.26",
        pandas_version="2.2",
        runs=(),
    )

    res = compute_analysis_results(
        {"static": err_static, "lightgbm": err_lgbm},
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
        pairs=(("lightgbm", "static"),),
        lower_volume_primary=None,
        lower_volume_secondary=(),
    )

    sd_map = {(r.tier, r.stat_name): r for r in res.scale_dist_rows}
    ms_map = {(r.tier, r.model): r for r in res.model_scale_rows}

    pct_keys = ("min", "p10", "p25", "p50", "p75", "p90", "max")
    pct_grid = [0, 10, 25, 50, 75, 90, 100]

    for t in FORMAL_TIERS:
        t_mask = tier_mask(info, t)
        valid_inc = info.mase_included & t_mask & np.isfinite(info.scale) & (info.scale > 0.0)
        sc_vals = info.scale[valid_inc]
        sv_vals = sc_vals / info.volume[valid_inc]

        assert sd_map[(t, "scale")].n_included == int(np.sum(valid_inc))
        exp_sc_q = np.percentile(sc_vals, pct_grid, method="linear")
        for k, ev in zip(pct_keys, exp_sc_q, strict=True):
            assert abs(sd_map[(t, "scale")].quantiles[k] - float(ev)) < 1e-12

        assert sd_map[(t, "scale_over_volume")].n_included == int(np.sum(valid_inc))
        exp_sv_q = np.percentile(sv_vals, pct_grid, method="linear")
        for k, ev in zip(pct_keys, exp_sv_q, strict=True):
            assert abs(sd_map[(t, "scale_over_volume")].quantiles[k] - float(ev)) < 1e-12

    # Check top3_share and median_mase on core (5 valid series)
    expected_top3 = (16.0 + 8.0 + 4.0) / 31.0
    assert ms_map[("core", "static")].n_included == 5
    assert abs(ms_map[("core", "static")].top3_share - expected_top3) < 1e-12
    assert abs(ms_map[("core", "static")].median_mase - 4.0) < 1e-12
    assert abs(ms_map[("core", "lightgbm")].median_mase - 2.0) < 1e-12
    # Sparse has 2 valid MASE series (index 8 and 10; index 9 has scale=0.0 excluded)
    assert sd_map[("sparse", "scale")].n_included == 2
    assert ms_map[("sparse", "static")].n_included == 2


def test_oracle_over_time() -> None:
    """Test B7: over-time macro-MASE, diff_to_static, absent series count, and tier isolation."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    # Make series 0 (core) completely NaN in 2016 (ticks 45..59) so 2016 core count drops 3 -> 2
    for m in abs_err.values():
        m[45:, 0] = np.nan

    res = compute_analysis_results(
        abs_err,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
    )

    ot_map = {(r.tier, r.year, r.model): r for r in res.over_time_rows}
    for tier in FORMAL_TIERS:
        t_mask = tier_mask(info, tier)
        inc = info.mase_included & t_mask & np.isfinite(info.scale) & (info.scale > 0.0)
        for yr in (2013, 2014, 2015, 2016):
            yr_mask = tick_years == yr
            # Static brute force
            static_mases: list[float] = []
            for s in range(len(info.series_ids)):
                if not inc[s]:
                    continue
                col = abs_err["static"][yr_mask, s]
                fin = col[~np.isnan(col)]
                if fin.size > 0:
                    static_mases.append(float(np.mean(fin)) / float(info.scale[s]))
            exp_static = float(np.mean(static_mases))

            row_static = ot_map[(tier, yr, "static")]
            assert row_static.n_included == len(static_mases)
            assert abs(row_static.macro_mase - exp_static) < 1e-12
            assert row_static.diff_to_static == 0.0

            # Other models
            for model in ("full-retrain", "naive-retrain", "lightgbm"):
                m_vals: list[float] = []
                for s in range(len(info.series_ids)):
                    if not inc[s]:
                        continue
                    col = abs_err[model][yr_mask, s]
                    fin = col[~np.isnan(col)]
                    if fin.size > 0:
                        m_vals.append(float(np.mean(fin)) / float(info.scale[s]))
                exp_m = float(np.mean(m_vals))
                row_m = ot_map[(tier, yr, model)]
                assert row_m.n_included == len(m_vals)
                assert abs(row_m.macro_mase - exp_m) < 1e-12
                assert abs(row_m.diff_to_static - (exp_m - exp_static)) < 1e-12

    assert ot_map[("core", 2015, "static")].n_included == 3
    assert ot_map[("core", 2016, "static")].n_included == 2

    # Tier isolation: change extended errors ONLY in lightgbm, verify core rows are unchanged
    abs_err_mod = {k: v.copy() for k, v in abs_err.items()}
    abs_err_mod["lightgbm"][:, 3] += 100.0
    res_mod = compute_analysis_results(
        abs_err_mod,
        info,
        tick_years,
        prov,
        gate_rows=[],
        seed_identity_rows=[],
    )
    ot_mod = {(r.tier, r.year, r.model): r for r in res_mod.over_time_rows}
    for yr in (2013, 2014, 2015, 2016):
        assert (
            ot_mod[("core", yr, "lightgbm")].macro_mase
            == ot_map[("core", yr, "lightgbm")].macro_mase
        )
        assert (
            ot_mod[("extended", yr, "lightgbm")].macro_mase
            != ot_map[("extended", yr, "lightgbm")].macro_mase
        )


def test_seed_average_identity_include_set_and_tolerance() -> None:
    """Test B8 & S: separate mae_included vs mase_included, rtol 1e-9 boundary, missing tier."""
    sids: tuple[SeriesKey, ...] = (("C1", "W1"), ("C2", "W2"), ("C3", "W3"))
    # Series 0: mae_included=True, mase_included=False (short history -> scale NaN)
    # Series 1: mae_included=True, mase_included=True (scale=2.0)
    # Series 2: mae_included=False, mase_included=True (extreme error so using it breaks MAE)
    info = SeriesInfo(
        series_ids=sids,
        tiers=("core", "core", "core"),
        scale=np.array([np.nan, 2.0, 4.0]),
        mae_included=np.array([True, True, False]),
        mase_included=np.array([False, True, True]),
        volume=np.array([10.0, 20.0, 30.0]),
    )
    # Errors: [1.0, 4.0, 100.0]
    # macro_mae over mae_included (0, 1) = (1.0 + 4.0) / 2 = 2.5
    # macro_mase over mase_included (1, 2) = (4.0/2.0 + 100.0/4.0) / 2 = (2.0 + 25.0) / 2 = 13.5
    avg_err = np.tile([1.0, 4.0, 100.0], (4, 1))

    ts_exact = TierSummary(
        macro_mae=2.5, macro_mase=13.5, n_valid_mae=2, n_valid_mase=2, series_count=3
    )
    ts_within_rtol = TierSummary(
        macro_mae=2.5 * (1.0 + 5e-10),
        macro_mase=13.5 * (1.0 - 5e-10),
        n_valid_mae=2,
        n_valid_mase=2,
        series_count=3,
    )
    ts_outside_rtol = TierSummary(
        macro_mae=2.5 * (1.0 + 1e-6),
        macro_mase=13.5 * (1.0 + 1e-6),
        n_valid_mae=2,
        n_valid_mase=2,
        series_count=3,
    )

    runs_pass = {
        "static": [
            RunRecord("static", 42, "r1", {"core": ts_within_rtol, "all": ts_within_rtol}, {}),
            RunRecord("static", 43, "r2", {"core": ts_within_rtol, "all": ts_within_rtol}, {}),
        ]
    }
    rows_pass = evaluate_seed_average_identity(
        {"static": avg_err}, runs_pass, info, tiers=("core", "all"), rtol=1e-9
    )
    assert all(r.passed for r in rows_pass)
    core_mae = [r for r in rows_pass if r.tier == "core" and r.metric == "macro_mae"][0]
    core_mase = [r for r in rows_pass if r.tier == "core" and r.metric == "macro_mase"][0]
    assert abs(core_mae.recomputed - 2.5) < 1e-12
    assert abs(core_mase.recomputed - 13.5) < 1e-12

    runs_fail = {
        "static": [
            RunRecord("static", 42, "r1", {"core": ts_outside_rtol, "all": ts_exact}, {}),
            RunRecord("static", 43, "r2", {"core": ts_outside_rtol, "all": ts_exact}, {}),
        ]
    }
    rows_fail = evaluate_seed_average_identity(
        {"static": avg_err}, runs_fail, info, tiers=("core", "all"), rtol=1e-9
    )
    assert not [r for r in rows_fail if r.tier == "core" and r.metric == "macro_mae"][0].passed
    assert not [r for r in rows_fail if r.tier == "core" and r.metric == "macro_mase"][0].passed

    # Part C Source Fix S: missing tier in logged_summaries raises GateError naming run, model, tier
    runs_missing_tier = {
        "static": [
            RunRecord("static", 42, "run_abc_123", {"core": ts_exact}, {}),
            RunRecord("static", 43, "run_def_456", {"core": ts_exact, "sparse": ts_exact}, {}),
        ]
    }
    with pytest.raises(GateError) as exc_info:
        evaluate_seed_average_identity(
            {"static": avg_err}, runs_missing_tier, info, tiers=("core", "sparse"), rtol=1e-9
        )
    msg = str(exc_info.value)
    assert "run_abc_123" in msg
    assert "static" in msg
    assert "sparse" in msg


def test_classify_interval_boundaries() -> None:
    """Test B9: exact boundary values 0.0 and +-1e-12 in all three rule classifiers."""
    assert classify_interval_sign((0.0, 1.0)) == "includes_zero"
    assert classify_interval_sign((-1.0, 0.0)) == "includes_zero"
    assert classify_interval_sign((1e-12, 1.0)) == "positive"
    assert classify_interval_sign((-1.0, -1e-12)) == "negative"

    # Distinguishable boundaries
    assert (
        classify_distinguishability({20: (0.0, 1.0), 5: (0.1, 1.0), 60: (0.1, 1.0)})
        == "not distinguishable"
    )
    assert (
        classify_distinguishability({20: (-1.0, 0.0), 5: (-1.0, -0.1), 60: (-1.0, -0.1)})
        == "not distinguishable"
    )
    assert (
        classify_distinguishability({20: (1e-12, 1.0), 5: (1e-12, 1.0), 60: (1e-12, 1.0)})
        == "distinguishable"
    )
    assert (
        classify_distinguishability({20: (-1.0, -1e-12), 5: (-1.0, -1e-12), 60: (-1.0, -1e-12)})
        == "distinguishable"
    )

    # Lower-volume boundaries
    assert (
        classify_lower_volume_verdict({20: (0.0, 1.0), 5: (0.1, 1.0), 60: (0.1, 1.0)})
        == "not established"
    )
    assert (
        classify_lower_volume_verdict({20: (-1.0, 0.0), 5: (-1.0, -0.1), 60: (-1.0, -0.1)})
        == "not established"
    )
    assert (
        classify_lower_volume_verdict({20: (1e-12, 1.0), 5: (1e-12, 1.0), 60: (1e-12, 1.0)})
        == "supported"
    )
    assert (
        classify_lower_volume_verdict({20: (-1.0, -1e-12), 5: (-1.0, -1e-12), 60: (-1.0, -1e-12)})
        == "contradicted"
    )


def test_render_columns_run_ids_and_nan_order() -> None:
    """Test B10: exact L=20/5/60 column alignment, NaN count order, and full Run IDs table."""
    eval_cfg = EvaluationConfig(eval_start_tick=20, min_history_days=10, mase_seasonal_period=2)
    dummy_ts = TierSummary(1.0, 1.0, 3, 3, 3)
    runs = (
        RunRecord("persistence", 42, "rid_pers_01", {"core": dummy_ts}, {"core": dummy_ts}),
        RunRecord("static", 42, "rid_stat_42", {"core": dummy_ts}, {"core": dummy_ts}),
        RunRecord("static", 43, "rid_stat_43", {"core": dummy_ts}, {"core": dummy_ts}),
        RunRecord("lightgbm", 42, "rid_lgbm_42", {"core": dummy_ts}, {"core": dummy_ts}),
    )
    prov = ProvenanceMetadata(
        command_line="test-cmd",
        git_sha="deadbeef",
        git_clean=True,
        data_series_sha256="A" * 64,
        data_meta_sha256="B" * 64,
        eval_config=eval_cfg,
        n_resamples=10000,
        seed=20261128,
        block_lengths=(20, 5, 60),
        python_version="3.11.0",
        numpy_version="1.26.0",
        pandas_version="2.2.0",
        runs=runs,
    )
    res = ForecastAnalysisResult(
        provenance=prov,
        is_non_default=False,
        gate_rows=(
            GateCheckRow("persistence", 42, "rid_pers_01", "core", True, 1.0, 1.0, 1.0, 1.0, 3, 3),
        ),
        seed_identity_rows=(SeedIdentityRow("static", "core", "macro_mae", 1.0, 1.0, 0.0, True),),
        headline_rows=(),
        bootstrap_rows=(
            PairedBootstrapRow(
                metric="macro_mase",
                tier="core",
                model_a="lightgbm",
                model_b="static",
                point_diff=1.5,
                ci_by_l={20: (1.1111, 2.2222), 5: (3.3333, 4.4444), 60: (5.5555, 6.6666)},
                label="distinguishable",
            ),
        ),
        interpretation_rows=(),
        over_time_rows=(),
        scale_dist_rows=(),
        model_scale_rows=(),
        win_count_rows=(),
        lower_volume_rows=(
            LowerVolumeRow(
                role="primary",
                model_a="lightgbm",
                model_b="full-retrain",
                rho_point=0.321,
                n_used=10,
                n_dropped=1,
                ci_by_l={20: (0.111, 0.222), 5: (0.333, 0.444), 60: (0.555, 0.666)},
                n_nan_by_l={20: 11, 5: 22, 60: 33},
                verdict="supported",
            ),
        ),
        median_log_ratio_rows=(),
    )

    md = render_forecast_analysis_markdown(res)
    # Check Section 4 column order: L=20 | L=5 | L=60
    assert (
        "| lightgbm vs static | 1.5000 | [1.1111, 2.2222] | [3.3333, 4.4444] | "
        "[5.5555, 6.6666] | distinguishable |"
    ) in md
    # Check Section 8 column order: L=20 | L=5 | L=60 | 20/5/60
    assert (
        "| primary | lightgbm vs full-retrain | 0.321 | 10 | 1 | "
        "[0.111, 0.222] | [0.333, 0.444] | [0.555, 0.666] | 11/22/33 | supported |"
    ) in md
    # Check every run id is in Run IDs table
    for r in runs:
        assert f"| {r.model} | {r.seed} | `{r.run_id}` |" in md


def test_non_default_exploratory_header_flag() -> None:
    """Test B11: non-default n_resamples or non-default seed shows NON-DEFAULT, EXPLORATORY."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    small_err = {"static": abs_err["static"], "lightgbm": abs_err["lightgbm"]}

    def _run_header(b_val: int, s_val: int) -> tuple[bool, str]:
        p = ProvenanceMetadata(
            command_line=prov.command_line,
            git_sha=prov.git_sha,
            git_clean=prov.git_clean,
            data_series_sha256=prov.data_series_sha256,
            data_meta_sha256=prov.data_meta_sha256,
            eval_config=prov.eval_config,
            n_resamples=b_val,
            seed=s_val,
            block_lengths=BLOCK_LENGTHS,
            python_version=prov.python_version,
            numpy_version=prov.numpy_version,
            pandas_version=prov.pandas_version,
            runs=(),
        )
        res, md = analyze_and_render(
            small_err,
            info,
            tick_years,
            p,
            gate_rows=[],
            seed_identity_rows=[],
            pairs=(("lightgbm", "static"),),
            lower_volume_primary=None,
            lower_volume_secondary=(),
        )
        return res.is_non_default, md

    # 1. Both default -> NO flag
    nd_def, md_def = _run_header(DEFAULT_N_RESAMPLES, DEFAULT_SEED)
    assert nd_def is False
    assert "NON-DEFAULT, EXPLORATORY" not in md_def

    # 2. Non-default n_resamples, default seed -> flag shown
    nd_b, md_b = _run_header(100, DEFAULT_SEED)
    assert nd_b is True
    assert "NON-DEFAULT, EXPLORATORY" in md_b

    # 3. Default n_resamples, non-default seed -> flag shown
    nd_s, md_s = _run_header(DEFAULT_N_RESAMPLES, 999)
    assert nd_s is True
    assert "NON-DEFAULT, EXPLORATORY" in md_s


def test_pair_order_invariance() -> None:
    """Test B12: cached-sample wiring keeps per-pair values identical when pair order flips."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    pairs_fwd = list(FORMAL_PAIRS)
    pairs_rev = list(reversed(FORMAL_PAIRS))

    res_fwd = compute_analysis_results(
        abs_err, info, tick_years, prov, gate_rows=[], seed_identity_rows=[], pairs=pairs_fwd
    )
    res_rev = compute_analysis_results(
        abs_err, info, tick_years, prov, gate_rows=[], seed_identity_rows=[], pairs=pairs_rev
    )

    # Row order matches requested pair order
    fwd_order = [
        (r.model_a, r.model_b)
        for r in res_fwd.bootstrap_rows
        if r.metric == "macro_mase" and r.tier == "core"
    ]
    rev_order = [
        (r.model_a, r.model_b)
        for r in res_rev.bootstrap_rows
        if r.metric == "macro_mase" and r.tier == "core"
    ]
    assert fwd_order == pairs_fwd
    assert rev_order == pairs_rev

    # Values identical per (metric, tier, pair)
    map_fwd = {(r.metric, r.tier, r.model_a, r.model_b): r for r in res_fwd.bootstrap_rows}
    map_rev = {(r.metric, r.tier, r.model_a, r.model_b): r for r in res_rev.bootstrap_rows}
    for k, rf in map_fwd.items():
        rr = map_rev[k]
        assert rf.point_diff == rr.point_diff
        assert rf.ci_by_l == rr.ci_by_l
        assert rf.label == rr.label


def test_report_determinism_and_existing_rule_tests() -> None:
    """Test (a), (c), (d), (e), (i): byte determinism, rule functions, and D-027 constants."""
    abs_err, info, tick_years, prov = _make_oracle_panel(seed=7)
    _, md1 = analyze_and_render(
        abs_err, info, tick_years, prov, gate_rows=[], seed_identity_rows=[]
    )
    _, md2 = analyze_and_render(
        abs_err, info, tick_years, prov, gate_rows=[], seed_identity_rows=[]
    )
    assert md1 == md2
    assert md1.encode("utf-8") == md2.encode("utf-8")

    # Classify distinguishability sign-flip vs 2-of-3
    assert (
        classify_distinguishability({20: (0.1, 0.5), 5: (0.2, 0.6), 60: (-0.4, -0.1)})
        == "not distinguishable (sign flips across L)"
    )
    assert (
        classify_distinguishability({20: (0.1, 0.5), 5: (0.2, 0.6), 60: (-0.05, 0.4)})
        == "not distinguishable"
    )

    # All 9 interpretation rule combinations
    ci_map = {"positive": (0.1, 0.5), "negative": (-0.5, -0.1), "includes_zero": (-0.1, 0.2)}
    for k1, v1 in ci_map.items():
        for k2, v2 in ci_map.items():
            c1, c2, lbl = classify_interpretation(v1, v2)
            assert (c1, c2) == (k1, k2)
            assert lbl == ("interpretable" if k1 == k2 else "metric-dependent")

    # D-027 constants pinned
    single_models = [k for k, v in DEFAULT_EXPECTED_RUNS.items() if v is None]
    multi_models = {k: v for k, v in DEFAULT_EXPECTED_RUNS.items() if v is not None}
    assert single_models == ["persistence", "seasonal-naive"]
    assert list(multi_models.keys()) == ["static", "full-retrain", "naive-retrain", "lightgbm"]
    for seeds in multi_models.values():
        assert seeds == (42, 43, 44, 45, 46)
    assert sum(1 if v is None else len(v) for v in DEFAULT_EXPECTED_RUNS.values()) == 22
    assert DEFAULT_SEED == 20261128
    assert DEFAULT_N_RESAMPLES == 10000
    assert BLOCK_LENGTHS == (20, 5, 60)
    assert PRIMARY_BLOCK_LENGTH == 20
    assert (
        EXPECTED_SERIES_SHA256 == "91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB"
    )
    assert (
        EXPECTED_META_SHA256 == "FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1"
    )
