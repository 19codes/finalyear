"""Tests for gating, logger equivalence, and end-to-end protocol identity (D-026 items 1, 3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from driftcl.analysis.bootstrap import macro_metric_point
from driftcl.analysis.gate import (
    GateError,
    TierSummary,
    compare_to_logged,
    load_stream_context,
    logged_tier_summary,
    score_forecasts_like_logger,
)
from driftcl.analysis.panel import (
    SeriesKey,
    build_abs_error_matrix,
    build_series_info,
    tier_mask,
)
from driftcl.baselines import PersistenceForecaster
from driftcl.config import DataConfig, EvaluationConfig
from driftcl.evaluation.harness import evaluate_forecaster
from driftcl.evaluation.metrics import compute_mase_scale
from driftcl.evaluation.mlflow_logger import format_forecasts_df_for_parquet
from driftcl.simulator import StreamSimulator


def test_compare_to_logged_tolerances_and_failures() -> None:
    # 1. Base matching case
    recomputed = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
        ),
        "all": TierSummary(
            macro_mae=float("nan"),
            macro_mase=float("nan"),
            n_valid_mae=90,
            n_valid_mase=80,
            series_count=100,
        ),
    }
    # Within 1e-9 relative passes
    logged_pass = {
        "core": TierSummary(
            macro_mae=1.0 + 5e-10,
            macro_mase=0.8 - 3e-10,
            n_valid_mae=40,
            n_valid_mase=38,
            series_count=50,
        ),
        "all": TierSummary(
            macro_mae=float("nan"),
            macro_mase=float("nan"),
            n_valid_mae=90,
            n_valid_mase=80,
            series_count=100,
        ),
    }
    compare_to_logged(recomputed, logged_pass, rtol=1e-9)

    # 2. Exceeding tolerance (1e-6 relative difference) fails on macro_mae
    logged_fail_float = {
        "core": TierSummary(
            macro_mae=1.0 + 1e-6, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
        ),
        "all": TierSummary(
            macro_mae=float("nan"),
            macro_mase=float("nan"),
            n_valid_mae=90,
            n_valid_mase=80,
            series_count=100,
        ),
    }
    with pytest.raises(GateError, match="macro_mae relative mismatch"):
        compare_to_logged(recomputed, logged_fail_float, rtol=1e-9)

    # 3. Count mismatch fails (n_valid_mae)
    logged_fail_count = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=39, n_valid_mase=38, series_count=50
        ),  # 39 != 40
        "all": TierSummary(
            macro_mae=float("nan"),
            macro_mase=float("nan"),
            n_valid_mae=90,
            n_valid_mase=80,
            series_count=100,
        ),
    }
    with pytest.raises(GateError, match="n_valid_mae mismatch"):
        compare_to_logged(recomputed, logged_fail_count, rtol=1e-9)

    # 4. Count that is None on either side is skipped without error
    recomputed_none_counts = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=None, n_valid_mase=None, series_count=None
        ),
    }
    logged_with_counts = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
        ),
    }
    compare_to_logged(recomputed_none_counts, logged_with_counts, rtol=1e-9)
    compare_to_logged(logged_with_counts, recomputed_none_counts, rtol=1e-9)


def test_compare_to_logged_mase_tolerance() -> None:
    """Verify strict relative tolerance on macro_mase in compare_to_logged (Item 3)."""
    recomputed = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
        )
    }
    # Case where macro_mase differs by relative 1e-6 (macro_mae identical) -> raises GateError
    logged_fail = {
        "core": TierSummary(
            macro_mae=1.0,
            macro_mase=0.8 * (1.0 + 1e-6),
            n_valid_mae=40,
            n_valid_mase=38,
            series_count=50,
        )
    }
    with pytest.raises(GateError, match=r"\[core\] macro_mase relative mismatch"):
        compare_to_logged(recomputed, logged_fail, rtol=1e-9)

    # Relative 5e-10 difference passes
    logged_pass = {
        "core": TierSummary(
            macro_mae=1.0,
            macro_mase=0.8 * (1.0 + 5e-10),
            n_valid_mae=40,
            n_valid_mase=38,
            series_count=50,
        )
    }
    compare_to_logged(recomputed, logged_pass, rtol=1e-9)


def test_compare_to_logged_series_count_mismatch() -> None:
    """Verify GateError when only series_count differs (41 vs 40) (Item 4)."""
    recomputed = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=41
        )
    }
    logged = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=40
        )
    }
    with pytest.raises(GateError, match="series_count mismatch"):
        compare_to_logged(recomputed, logged)


def test_compare_to_logged_n_valid_mase_mismatch() -> None:
    """Verify GateError when only n_valid_mase differs (Item 5)."""
    recomputed = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
        )
    }
    logged = {
        "core": TierSummary(
            macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=37, series_count=50
        )
    }
    with pytest.raises(GateError, match="n_valid_mase mismatch"):
        compare_to_logged(recomputed, logged)


def test_compare_to_logged_macro_mase_nan_versus_finite() -> None:
    """Verify GateError when macro_mase is NaN in one and finite in the other (Item 6)."""
    base_finite = TierSummary(
        macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
    )
    base_nan = TierSummary(
        macro_mae=1.0, macro_mase=float("nan"), n_valid_mae=40, n_valid_mase=38, series_count=50
    )

    # Recomputed NaN, logged finite
    with pytest.raises(GateError, match=r"\[core\] macro_mase mismatch"):
        compare_to_logged({"core": base_nan}, {"core": base_finite})

    # Recomputed finite, logged NaN
    with pytest.raises(GateError, match=r"\[core\] macro_mase mismatch"):
        compare_to_logged({"core": base_finite}, {"core": base_nan})


def test_compare_to_logged_tier_missing_from_logged_and_recomputed() -> None:
    """Verify GateError when a tier is missing on either side (Item 7)."""
    summary = TierSummary(
        macro_mae=1.0, macro_mase=0.8, n_valid_mae=40, n_valid_mase=38, series_count=50
    )

    # Recomputed has a tier that logged lacks
    recomp_extra = {"core": summary, "extended": summary}
    logged_base = {"core": summary}
    with pytest.raises(GateError, match="missing from logged summaries"):
        compare_to_logged(recomp_extra, logged_base)

    # Logged has a tier that recomputed lacks
    with pytest.raises(GateError, match="missing from recomputed summaries"):
        compare_to_logged(logged_base, recomp_extra)


def test_logged_tier_summary_extraction() -> None:
    mlflow_metrics = {
        "unmasked_core_macro_mae": 0.9469,
        "unmasked_core_macro_mase": 0.9169,
        "unmasked_core_series_count": 41.0,
        "unmasked_core_n_valid_mae": 40.0,
        "unmasked_core_n_valid_mase": 38.0,
        "unmasked_all_macro_mae": 1.25,
        "unmasked_all_macro_mase": 1.15,
        "unmasked_all_series_count": 94.0,
        # Incomplete tier (missing macro_mase) should be skipped
        "unmasked_sparse_macro_mae": 2.50,
        "unmasked_sparse_series_count": 10.0,
    }
    summaries = logged_tier_summary(mlflow_metrics)
    assert "core" in summaries
    assert "all" in summaries
    assert "sparse" not in summaries
    assert summaries["core"].macro_mae == 0.9469
    assert summaries["core"].macro_mase == 0.9169
    assert summaries["core"].series_count == 41
    assert summaries["core"].n_valid_mae == 40
    assert summaries["core"].n_valid_mase == 38
    assert summaries["all"].n_valid_mae is None
    assert summaries["all"].n_valid_mase is None


def _build_synthetic_dataset(
    tmp_path: Path,
) -> tuple[Path, DataConfig, EvaluationConfig, dict[str, Any]]:
    """Build synthetic dataset with 6 series according to protocol specifications."""
    num_days = 20
    eval_start_tick = 12
    min_history_days = 10
    b_days = pd.date_range("2012-01-02", periods=num_days, freq="B")

    data_cfg = DataConfig(
        window_start=cast(pd.Timestamp, b_days[0]).strftime("%Y-%m-%d"),
        window_end=cast(pd.Timestamp, b_days[-1]).strftime("%Y-%m-%d"),
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=eval_start_tick,
        min_history_days=min_history_days,
        mase_warmup_days=min_history_days,
        mase_seasonal_period=2,
    )

    # 1. Normal core series: ticks 0..19 (tick 11: 46, tick 12: 20)
    # 2. Normal extended series: ticks 0..19 (tick 11: 18, tick 12: 42)
    # 3. Late-starting extended series: ticks 14..19 (first seen at tick 14 > 12)
    # 4. Short-history sparse series: ticks 7..19 (pre-eval ticks 7..11; tick 11: 19, tick 12: 36)
    # 5. Constant-history core series: ticks 0..19 (ticks 0..11 all 50; tick 12: 42)
    # 6. Last-tick sparse series: tick 19 only (first seen at tick 19, n_eval == 0)
    c_norm = [17, 34, 11, 48, 22, 53, 19, 41, 28, 59, 14, 46, 20, 52, 18, 37, 29, 58, 23, 44]
    e_norm = [23, 47, 16, 54, 29, 38, 12, 51, 33, 21, 49, 18, 42, 27, 56, 15, 39, 24, 50, 31]
    e_late = [31, 19, 44, 26, 53, 37]
    s_short = [15, 43, 28, 52, 19, 36, 48, 22, 57, 34, 17, 45, 29]
    c_const = [50] * 12 + [42, 50, 38, 50, 46, 50, 40, 50]
    s_last = [27]

    series_configs = [
        ("Cat_Core_Normal", "Whse_1", "core", 0, c_norm),
        ("Cat_Ext_Normal", "Whse_2", "extended", 0, e_norm),
        ("Cat_Ext_Late", "Whse_3", "extended", 14, e_late),
        ("Cat_Sparse_Short", "Whse_4", "sparse", 7, s_short),
        ("Cat_Core_Const", "Whse_5", "core", 0, c_const),
        ("Cat_Sparse_Last", "Whse_6", "sparse", 19, s_last),
    ]

    series_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    for cat, whse, tier_name, start_idx, demands in series_configs:
        meta_rows.append(
            {
                "category": cat,
                "warehouse": whse,
                "tier": tier_name,
                "first_date": b_days[start_idx].strftime("%Y-%m-%d"),
                "last_date": b_days[-1].strftime("%Y-%m-%d"),
            }
        )
        for offset, dem in enumerate(demands):
            t_idx = start_idx + offset
            series_rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[t_idx],
                    "demand": int(dem),
                    "demand_net": int(dem),
                }
            )

    series_df = pd.DataFrame(series_rows)
    meta_df = pd.DataFrame(meta_rows)

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    series_df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    extra_info = {
        "c_norm": c_norm,
        "e_norm": e_norm,
        "e_late": e_late,
        "s_short": s_short,
        "c_const": c_const,
        "s_last": s_last,
        "series_df": series_df,
        "meta_df": meta_df,
    }
    return proc_dir, data_cfg, eval_cfg, extra_info


def test_load_stream_context_synthetic(tmp_path: Path) -> None:
    """Verify load_stream_context reconstructs exact ticks, history lengths, and history values."""
    proc_dir, data_cfg, eval_cfg, extra_info = _build_synthetic_dataset(tmp_path)
    context = load_stream_context(proc_dir, eval_config=eval_cfg, data_config=data_cfg)

    # 1. Exact first_seen_tick for every series
    # late series: 14, short series: 7, last-tick series: 19, others: 0
    assert context.first_seen_tick[("Cat_Ext_Late", "Whse_3")] == 14
    assert context.first_seen_tick[("Cat_Sparse_Short", "Whse_4")] == 7
    assert context.first_seen_tick[("Cat_Sparse_Last", "Whse_6")] == 19
    assert context.first_seen_tick[("Cat_Core_Normal", "Whse_1")] == 0
    assert context.first_seen_tick[("Cat_Ext_Normal", "Whse_2")] == 0
    assert context.first_seen_tick[("Cat_Core_Const", "Whse_5")] == 0

    # 2. Exact history length per series
    # normal: 12, late: 0, short: 5, last-tick: 0, const: 12
    c_norm_hist = context.history_by_series[("Cat_Core_Normal", "Whse_1")]
    e_norm_hist = context.history_by_series[("Cat_Ext_Normal", "Whse_2")]
    c_const_hist = context.history_by_series[("Cat_Core_Const", "Whse_5")]
    e_late_hist = context.history_by_series[("Cat_Ext_Late", "Whse_3")]
    s_short_hist = context.history_by_series[("Cat_Sparse_Short", "Whse_4")]
    s_last_hist = context.history_by_series[("Cat_Sparse_Last", "Whse_6")]

    assert len(c_norm_hist) == 12
    assert len(e_norm_hist) == 12
    assert len(c_const_hist) == 12
    assert len(e_late_hist) == 0
    assert len(s_short_hist) == 5
    assert len(s_last_hist) == 0

    # 3. History values equal to the first eval_start_tick demands
    np.testing.assert_allclose(c_norm_hist, extra_info["c_norm"][:12])
    np.testing.assert_allclose(e_norm_hist, extra_info["e_norm"][:12])
    np.testing.assert_allclose(c_const_hist, extra_info["c_const"][:12])
    np.testing.assert_allclose(s_short_hist, extra_info["s_short"][:5])


def test_load_stream_context_history_cutoff_and_values(tmp_path: Path) -> None:
    """Verify strict tick < eval_start_tick cutoff and exact values (Item 8)."""
    proc_dir, data_cfg, eval_cfg, extra_info = _build_synthetic_dataset(tmp_path)
    context = load_stream_context(proc_dir, eval_config=eval_cfg, data_config=data_cfg)

    configs = [
        (("Cat_Core_Normal", "Whse_1"), 0, extra_info["c_norm"]),
        (("Cat_Ext_Normal", "Whse_2"), 0, extra_info["e_norm"]),
        (("Cat_Ext_Late", "Whse_3"), 14, extra_info["e_late"]),
        (("Cat_Sparse_Short", "Whse_4"), 7, extra_info["s_short"]),
        (("Cat_Core_Const", "Whse_5"), 0, extra_info["c_const"]),
        (("Cat_Sparse_Last", "Whse_6"), 19, extra_info["s_last"]),
    ]

    for sid, start_tick, demands in configs:
        hist = context.history_by_series[sid]
        first_seen = context.first_seen_tick[sid]
        assert first_seen == start_tick

        if start_tick < eval_cfg.eval_start_tick:
            # 1. len(history) == eval_start_tick - first_seen_tick
            assert len(hist) == eval_cfg.eval_start_tick - first_seen

            # 2. history[-1] equals the demand at tick eval_start_tick - 1
            tick_11_idx = (eval_cfg.eval_start_tick - 1) - start_tick
            expected_last_demand = demands[tick_11_idx]
            assert hist[-1] == expected_last_demand

            # 3. the demand at tick eval_start_tick does NOT appear as the last
            #    element of any history
            tick_12_idx = eval_cfg.eval_start_tick - start_tick
            eval_start_demand = demands[tick_12_idx]
            assert hist[-1] != eval_start_demand
        else:
            # Series starting at or after eval_start_tick must have 0 history
            assert len(hist) == 0


def test_score_forecasts_like_logger_path_and_str(tmp_path: Path) -> None:
    """Verify score_forecasts_like_logger accepts Path and str, matching DataFrame (Item 9)."""
    proc_dir, data_cfg, eval_cfg, extra_info = _build_synthetic_dataset(tmp_path)
    sim = StreamSimulator(
        series_df=extra_info["series_df"],
        series_meta_df=extra_info["meta_df"],
        data_config=data_cfg,
    )
    forecaster = PersistenceForecaster()
    official_report = evaluate_forecaster(
        sim,
        forecaster,
        series_meta_df=extra_info["meta_df"],
        eval_config=eval_cfg,
    )

    parquet_df = format_forecasts_df_for_parquet(official_report.forecast_result.forecasts)
    parquet_path = tmp_path / "forecasts.parquet"
    parquet_df.to_parquet(parquet_path, index=False)

    roundtripped_df = pd.read_parquet(parquet_path)
    context = load_stream_context(proc_dir, eval_config=eval_cfg, data_config=data_cfg)

    # 1. Score via DataFrame
    res_df = score_forecasts_like_logger(roundtripped_df, context, eval_cfg)
    # 2. Score via pathlib.Path
    res_path = score_forecasts_like_logger(parquet_path, context, eval_cfg)
    # 3. Score via str path
    res_str = score_forecasts_like_logger(str(parquet_path), context, eval_cfg)

    for t in ("core", "extended", "sparse", "all"):
        df_sum = res_df[t]
        path_sum = res_path[t]
        str_sum = res_str[t]

        # Check Path matches DataFrame
        if math.isnan(df_sum.macro_mae):
            assert math.isnan(path_sum.macro_mae)
            assert math.isnan(str_sum.macro_mae)
        else:
            assert math.isclose(path_sum.macro_mae, df_sum.macro_mae, rel_tol=1e-12)
            assert math.isclose(str_sum.macro_mae, df_sum.macro_mae, rel_tol=1e-12)

        if math.isnan(df_sum.macro_mase):
            assert math.isnan(path_sum.macro_mase)
            assert math.isnan(str_sum.macro_mase)
        else:
            assert math.isclose(path_sum.macro_mase, df_sum.macro_mase, rel_tol=1e-12)
            assert math.isclose(str_sum.macro_mase, df_sum.macro_mase, rel_tol=1e-12)

        assert path_sum.n_valid_mae == df_sum.n_valid_mae
        assert path_sum.n_valid_mase == df_sum.n_valid_mase
        assert path_sum.series_count == df_sum.series_count

        assert str_sum.n_valid_mae == df_sum.n_valid_mae
        assert str_sum.n_valid_mase == df_sum.n_valid_mase
        assert str_sum.series_count == df_sum.series_count


def test_end_to_end_equivalence_protocol(tmp_path: Path) -> None:
    """Rigorous verification that score_forecasts_like_logger and panel match official scoring."""
    proc_dir, data_cfg, eval_cfg, extra_info = _build_synthetic_dataset(tmp_path)
    series_df = extra_info["series_df"]
    meta_df = extra_info["meta_df"]

    # Verify B1 scale sensitivity for every MASE-valid series
    for hist_demands in (extra_info["c_norm"][:12], extra_info["e_norm"][:12]):
        scale_base = compute_mase_scale(
            hist_demands,
            seasonal_period=eval_cfg.mase_seasonal_period,
            warmup_days=eval_cfg.mase_warmup_days,
        )
        scale_plus_one = compute_mase_scale(
            hist_demands + [30],
            seasonal_period=eval_cfg.mase_seasonal_period,
            warmup_days=eval_cfg.mase_warmup_days,
        )
        assert not math.isclose(scale_base, scale_plus_one, rel_tol=1e-6)

    # Run official forecaster evaluation
    sim = StreamSimulator(series_df=series_df, series_meta_df=meta_df, data_config=data_cfg)
    forecaster = PersistenceForecaster()
    official_report = evaluate_forecaster(
        sim,
        forecaster,
        series_meta_df=meta_df,
        eval_config=eval_cfg,
    )

    # Format to parquet layout and write to tmp_path
    parquet_df = format_forecasts_df_for_parquet(official_report.forecast_result.forecasts)
    parquet_path = tmp_path / "forecasts.parquet"
    parquet_df.to_parquet(parquet_path, index=False)

    # Read back table
    roundtripped_df = pd.read_parquet(parquet_path)

    # Load context from processed dir
    context = load_stream_context(proc_dir, eval_config=eval_cfg, data_config=data_cfg)

    # Assert (a): score_forecasts_like_logger equals official report's unmasked metrics
    recomputed_summaries = score_forecasts_like_logger(roundtripped_df, context, eval_cfg)

    tiers_to_check = ("core", "extended", "sparse", "all")
    for t in tiers_to_check:
        off_rep = official_report.by_tier[t].unmasked_metrics
        recomp = recomputed_summaries[t]

        if math.isnan(off_rep.macro_mae):
            assert math.isnan(recomp.macro_mae)
        else:
            assert math.isclose(recomp.macro_mae, off_rep.macro_mae, rel_tol=1e-12)

        if math.isnan(off_rep.macro_mase):
            assert math.isnan(recomp.macro_mase)
        else:
            assert math.isclose(recomp.macro_mase, off_rep.macro_mase, rel_tol=1e-12)

        assert recomp.n_valid_mae == off_rep.n_series_valid_mae
        assert recomp.n_valid_mase == off_rep.n_series_valid_mase
        assert recomp.series_count == off_rep.n_series_in_cohort

    # Assert (b): build_abs_error_matrix + build_series_info + macro_metric_point reproduce same
    ticks = sorted(roundtripped_df["tick"].unique())
    series_ids: list[SeriesKey] = sorted(context.tiers.keys())
    abs_matrix = build_abs_error_matrix(roundtripped_df, ticks, series_ids)

    all_per_series = official_report.by_tier["all"].unmasked_metrics.per_series
    s_info = build_series_info(all_per_series, series_ids, context.tiers, context.history_by_series)

    # Assert B2: Sixth series (last tick, n_eval == 0) is excluded from mae_included
    # and mase_included
    last_idx = series_ids.index(("Cat_Sparse_Last", "Whse_6"))
    assert not s_info.mae_included[last_idx]
    assert not s_info.mase_included[last_idx]

    # Assert B3: For each tier, sum of mae_included and mase_included matches official counts
    for t in tiers_to_check:
        t_mask = tier_mask(s_info, t)
        mae_inc = s_info.mae_included & t_mask
        mase_inc = s_info.mase_included & t_mask
        off_rep = official_report.by_tier[t].unmasked_metrics

        assert int(np.sum(mae_inc)) == off_rep.n_series_valid_mae
        assert int(np.sum(mase_inc)) == off_rep.n_series_valid_mase

        panel_macro_mae = macro_metric_point(abs_matrix, mae_inc, scale=None)
        panel_macro_mase = macro_metric_point(abs_matrix, mase_inc, scale=s_info.scale)

        if math.isnan(off_rep.macro_mae):
            assert math.isnan(panel_macro_mae)
        else:
            assert math.isclose(panel_macro_mae, off_rep.macro_mae, rel_tol=1e-12)

        if math.isnan(off_rep.macro_mase):
            assert math.isnan(panel_macro_mase)
        else:
            assert math.isclose(panel_macro_mase, off_rep.macro_mase, rel_tol=1e-12)
