"""Tests for the logical-time evaluation harness and reference forecasters."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from driftcl.baselines import PersistenceForecaster, SeasonalNaiveForecaster
from driftcl.config import DataConfig, EvaluationConfig, load_config
from driftcl.evaluation import (
    Forecaster,
    SeriesEvalInput,
    SeriesKey,
    build_series_eval_inputs,
    evaluate_forecaster,
    run_stream_evaluation,
    score_forecast_result,
)
from driftcl.simulator import StreamSimulator, TickEvent
from tests.helpers import assert_truncation_invariance


def _bday(b_days: pd.DatetimeIndex, idx: int) -> pd.Timestamp:
    """Return a strictly typed business-day timestamp from a DatetimeIndex."""
    return cast(pd.Timestamp, b_days[idx])


def _series_rows(forecasts: pd.DataFrame, sid: SeriesKey) -> pd.DataFrame:
    """Filter forecast rows for a single series sorted by tick."""
    sub = cast(pd.DataFrame, forecasts[forecasts["series"] == sid])
    return sub.sort_values(by="tick", kind="stable")


def _assert_eval_inputs_equal(
    left: tuple[SeriesEvalInput, ...] | list[SeriesEvalInput],
    right: tuple[SeriesEvalInput, ...] | list[SeriesEvalInput],
) -> None:
    """Assert exact equality of SeriesEvalInput sequences including NumPy array fields."""
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert a.series_id == b.series_id
        assert a.mase_scale == b.mase_scale
        assert a.history_length == b.history_length
        assert a.include == b.include
        assert a.exclusion_tag == b.exclusion_tag
        assert a.tier == b.tier
        assert np.array_equal(
            np.asarray(a.y_true, dtype=np.float64),
            np.asarray(b.y_true, dtype=np.float64),
            equal_nan=True,
        )
        assert np.array_equal(
            np.asarray(a.y_pred, dtype=np.float64),
            np.asarray(b.y_pred, dtype=np.float64),
            equal_nan=True,
        )
        assert np.array_equal(
            np.asarray([] if a.history_y is None else a.history_y, dtype=np.float64),
            np.asarray([] if b.history_y is None else b.history_y, dtype=np.float64),
            equal_nan=True,
        )
        assert np.array_equal(
            np.asarray([] if a.eval_mask is None else a.eval_mask, dtype=bool),
            np.asarray([] if b.eval_mask is None else b.eval_mask, dtype=bool),
        )


def _build_series_df(
    series_values: dict[tuple[str, str], list[tuple[int, int]]],
    start_date: str = "2012-01-02",
    num_days: int = 10,
) -> tuple[pd.DataFrame, DataConfig, pd.DatetimeIndex]:
    """Build a contiguous synthetic series DataFrame from {sid: [(tick, demand), ...]}."""
    b_days = pd.date_range(start_date, periods=num_days, freq="B")
    data_cfg = DataConfig(
        window_start=_bday(b_days, 0).strftime("%Y-%m-%d"),
        window_end=_bday(b_days, -1).strftime("%Y-%m-%d"),
    )
    rows: list[dict[str, Any]] = []
    for (cat, whse), tick_demands in series_values.items():
        for tick_idx, dem in tick_demands:
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": _bday(b_days, tick_idx),
                    "demand": int(dem),
                    "demand_net": int(dem),
                }
            )
    return pd.DataFrame(rows), data_cfg, b_days


# 1. Protocol spy: strict alternation update(t), predict(t+1), and no future events seen
def test_protocol_spy_order_and_no_future_leakage() -> None:
    class _SpyForecaster:
        def __init__(self) -> None:
            self.call_log: list[tuple[Any, ...]] = []
            self.seen_ticks: list[int] = []
            self.seen_dates: list[pd.Timestamp] = []
            self.seen_series: set[SeriesKey] = set()

        def update(self, event: TickEvent) -> None:
            self.seen_ticks.append(event.tick)
            self.seen_dates.append(event.date)
            for rec in event.records:
                self.seen_series.add((rec.category, rec.warehouse))
            self.call_log.append(("update", event.tick, event.date))

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            snapshot_ticks = tuple(self.seen_ticks)
            # Only events <= t were ingested; next_date must equal date_t + 1 business day
            expected_next = cast(pd.Timestamp, self.seen_dates[-1] + pd.offsets.BDay(1))
            assert next_date == expected_next
            assert all(d < next_date for d in self.seen_dates)
            self.call_log.append(("predict", next_date, snapshot_ticks))
            # Prediction value encodes the latest tick already ingested (t)
            return {sid: float(snapshot_ticks[-1]) for sid in self.seen_series}

    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + t) for t in range(5)],
            ("Cat_B", "W1"): [(t, 20 + t) for t in range(2, 5)],
        },
        num_days=5,
    )
    spy = _SpyForecaster()
    assert isinstance(spy, Forecaster)

    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    res = run_stream_evaluation(StreamSimulator(df, data_config=data_cfg), spy, eval_cfg)

    expected_log = [
        ("update", 0, _bday(b_days, 0)),
        ("update", 1, _bday(b_days, 1)),
        ("predict", _bday(b_days, 2), (0, 1)),
        ("update", 2, _bday(b_days, 2)),
        ("predict", _bday(b_days, 3), (0, 1, 2)),
        ("update", 3, _bday(b_days, 3)),
        ("predict", _bday(b_days, 4), (0, 1, 2, 3)),
        ("update", 4, _bday(b_days, 4)),
        ("predict", cast(pd.Timestamp, _bday(b_days, 4) + pd.offsets.BDay(1)), (0, 1, 2, 3, 4)),
    ]
    assert spy.call_log == expected_log

    # Check scored rows: tick t was scored with forecast issued when only ticks 0..t-1 were seen
    cat_a = _series_rows(res.forecasts, ("Cat_A", "W1"))
    assert list(cat_a["tick"]) == [2, 3, 4]
    assert list(cat_a["y_pred"]) == [1.0, 2.0, 3.0]
    assert list(cat_a["scored"]) == [True, True, True]

    cat_b = _series_rows(res.forecasts, ("Cat_B", "W1"))
    assert list(cat_b["tick"]) == [2, 3, 4]
    assert math.isnan(float(cast(pd.Series, cat_b["y_pred"]).iloc[0]))
    assert list(cast(pd.Series, cat_b["y_pred"]).iloc[1:]) == [2.0, 3.0]
    assert list(cat_b["scored"]) == [False, True, True]


# 2. Leakage: harness-level truncation invariance using shared helper (issued y_pred only)
def test_harness_truncation_invariance() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_01", "Whse_A"): [(t, 10 + 3 * t) for t in range(10)],
            ("Cat_02", "Whse_B"): [(t, 50 - 2 * t) for t in range(10)],
        },
        num_days=10,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    tick_dates = [_bday(b_days, i) for i in range(len(b_days))]

    for forecaster_cls in (PersistenceForecaster, lambda: SeasonalNaiveForecaster(5)):

        def runner(sub_df: pd.DataFrame, cls: Any = forecaster_cls) -> Any:
            sim = StreamSimulator(sub_df, data_config=data_cfg)
            return run_stream_evaluation(sim, cls(), eval_cfg)

        assert_truncation_invariance(
            runner,
            df,
            cut_ticks=[3, 6, 8],
            tick_dates=tick_dates,
            prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
        )


def test_harness_leaky_forecasters_fail_truncation_invariance() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_01", "Whse_A"): [(t, 10 + 3 * t) for t in range(10)],
            ("Cat_02", "Whse_B"): [(t, 50 - 2 * t) for t in range(10)],
        },
        num_days=10,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    tick_dates = [_bday(b_days, i) for i in range(len(b_days))]

    # Leaky forecaster 1: computes global mean across the entire DataFrame
    class _GlobalMeanLeakyForecaster:
        def __init__(self, full_df: pd.DataFrame) -> None:
            self._mean = float(cast(Any, full_df["demand"].mean()))
            self._seen: set[SeriesKey] = set()

        def update(self, event: TickEvent) -> None:
            for r in event.records:
                self._seen.add((r.category, r.warehouse))

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            return {sid: self._mean for sid in self._seen}

    with pytest.raises(AssertionError, match="diverged"):
        assert_truncation_invariance(
            lambda sub_df: run_stream_evaluation(
                StreamSimulator(sub_df, data_config=data_cfg),
                _GlobalMeanLeakyForecaster(sub_df),
                eval_cfg,
            ),
            df,
            cut_ticks=[3, 6, 8],
            tick_dates=tick_dates,
            prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
        )

    # Leaky forecaster 2: holds the DataFrame and peeks at real next-day demand for next_date
    class _NextDayPeekingLeakyForecaster:
        def __init__(self, full_df: pd.DataFrame) -> None:
            self._lookup: dict[tuple[str, str, pd.Timestamp], float] = {
                (str(cat), str(whse), cast(pd.Timestamp, pd.Timestamp(dt))): float(dem)
                for cat, whse, dt, dem in zip(
                    full_df["category"],
                    full_df["warehouse"],
                    full_df["date"],
                    full_df["demand"],
                    strict=True,
                )
            }
            self._seen: set[tuple[str, str]] = set()

        def update(self, event: TickEvent) -> None:
            for r in event.records:
                self._seen.add((r.category, r.warehouse))

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            return {sid: self._lookup.get((sid[0], sid[1], next_date), -1.0) for sid in self._seen}

    with pytest.raises(AssertionError, match="diverged"):
        assert_truncation_invariance(
            lambda sub_df: run_stream_evaluation(
                StreamSimulator(sub_df, data_config=data_cfg),
                _NextDayPeekingLeakyForecaster(sub_df),
                eval_cfg,
            ),
            df,
            cut_ticks=[3, 6, 8],
            tick_dates=tick_dates,
            prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
        )


# 3. Tiny stream: persistence & seasonal-naive hand-computed forecasts, errors, and cohort metrics
def test_tiny_stream_persistence_and_seasonal_naive_hand_computed() -> None:
    # Series A (t=0..9): hist=[10,20,10,30,10,15], eval=[20,10,30,20]; lag-5 scale = |15-10| = 5.0
    # Series B (t=0..9): hist=[4,6,8,4,6,8], eval=[6,8,0,0] (zero tail); lag-5 scale = |8-4| = 4.0
    # Series C (t=7..9): 1st tick t=7 unscored, eval=[7,11]; hist_len=0 < 6 (excluded WAPE/MASE)
    a_vals = [10, 20, 10, 30, 10, 15, 20, 10, 30, 20]
    b_vals = [4, 6, 8, 4, 6, 8, 6, 8, 0, 0]
    c_vals = [(7, 5), (8, 7), (9, 11)]

    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_A", "W1"): list(enumerate(a_vals)),
            ("Cat_B", "W1"): list(enumerate(b_vals)),
            ("Cat_C", "W1"): c_vals,
        },
        num_days=10,
    )
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 9),
            },
            {
                "category": "Cat_B",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 7),
            },
            {
                "category": "Cat_C",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 9),
            },
        ]
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
        d013_trailing_zero_days=30,
    )

    # --- Persistence ---
    rep_pers = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        series_meta_df=meta_df,
        eval_config=eval_cfg,
        model_name="persistence",
    )
    f_pers = rep_pers.forecast_result.forecasts
    assert rep_pers.forecast_result.first_seen_tick == {
        ("Cat_A", "W1"): 0,
        ("Cat_B", "W1"): 0,
        ("Cat_C", "W1"): 7,
    }
    assert list(_series_rows(f_pers, ("Cat_A", "W1"))["y_pred"]) == [15.0, 20.0, 10.0, 30.0]
    assert list(_series_rows(f_pers, ("Cat_B", "W1"))["y_pred"]) == [8.0, 6.0, 8.0, 0.0]
    c_pers = _series_rows(f_pers, ("Cat_C", "W1"))
    assert math.isnan(float(cast(pd.Series, c_pers["y_pred"]).iloc[0]))
    assert list(c_pers["scored"]) == [False, True, True]
    assert list(cast(pd.Series, c_pers["y_pred"]).iloc[1:]) == [5.0, 7.0]

    # Hand-computed Persistence per-series:
    # A: err=[5,10,20,10], sum=45, sq=625, act=80 -> MAE=11.25, RMSE=12.5, WAPE=45/80, MASE=2.25
    # B: err=[2,2,8,0], sum=12, sq=72, act=14 -> MAE=3.0, RMSE=sqrt(18), WAPE=12/14, MASE=0.75
    # C: err=[2,4], sum=6, sq=20, act=18, n_eval=2 -> MAE=3.0, RMSE=sqrt(10), WAPE/MASE=NaN
    cm_pers = rep_pers.by_tier["core"].unmasked_metrics
    per_s_pers = {s.series_id: s for s in cm_pers.per_series}
    assert per_s_pers[("Cat_A", "W1")].mae == pytest.approx(11.25)
    assert per_s_pers[("Cat_A", "W1")].rmse == pytest.approx(12.5)
    assert per_s_pers[("Cat_A", "W1")].wape == pytest.approx(45.0 / 80.0)
    assert per_s_pers[("Cat_A", "W1")].mase == pytest.approx(2.25)
    assert per_s_pers[("Cat_B", "W1")].mae == pytest.approx(3.0)
    assert per_s_pers[("Cat_B", "W1")].rmse == pytest.approx(math.sqrt(18.0))
    assert per_s_pers[("Cat_B", "W1")].wape == pytest.approx(12.0 / 14.0)
    assert per_s_pers[("Cat_B", "W1")].mase == pytest.approx(0.75)
    assert per_s_pers[("Cat_C", "W1")].n_eval == 2
    assert per_s_pers[("Cat_C", "W1")].history_length == 0
    assert per_s_pers[("Cat_C", "W1")].mae == pytest.approx(3.0)
    assert per_s_pers[("Cat_C", "W1")].rmse == pytest.approx(math.sqrt(10.0))
    assert per_s_pers[("Cat_C", "W1")].wape_excluded
    assert per_s_pers[("Cat_C", "W1")].mase_exclusion_reason == "insufficient_history"

    # Cohort Persistence:
    assert cm_pers.n_series_valid_mae == 3
    assert cm_pers.n_wape_excluded == 1
    assert cm_pers.n_mase_excluded == 1
    assert cm_pers.macro_mae == pytest.approx((11.25 + 3.0 + 3.0) / 3.0)
    assert cm_pers.pooled_mae == pytest.approx((45.0 + 12.0 + 6.0) / 10.0)
    assert cm_pers.macro_rmse == pytest.approx((12.5 + math.sqrt(18.0) + math.sqrt(10.0)) / 3.0)
    assert cm_pers.pooled_rmse == pytest.approx(math.sqrt(717.0 / 10.0))
    assert cm_pers.pooled_wape == pytest.approx((45.0 + 12.0) / (80.0 + 14.0))
    assert cm_pers.macro_wape == pytest.approx((45.0 / 80.0 + 12.0 / 14.0) / 2.0)
    assert cm_pers.macro_mase == pytest.approx((2.25 + 0.75) / 2.0)
    assert cm_pers.macro_mase_median == pytest.approx(1.5)

    # --- Seasonal-Naive (lag 5, cold-start fallback to last value) ---
    rep_sn = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        SeasonalNaiveForecaster(seasonal_period=eval_cfg.mase_seasonal_period),
        series_meta_df=meta_df,
        eval_config=eval_cfg,
        model_name="seasonal-naive",
    )
    f_sn = rep_sn.forecast_result.forecasts
    # A preds: [20, 10, 30, 10] -> err=[0,0,0,10], MAE=2.5, RMSE=5.0, WAPE=10/80, MASE=0.5
    # B preds: [6, 8, 4, 6] -> err=[0,0,4,6], MAE=2.5, RMSE=sqrt(13), WAPE=10/14, MASE=0.625
    # C preds: cold-start (<5 obs) fallback -> [5.0, 7.0], MAE=3.0, RMSE=sqrt(10)
    assert list(_series_rows(f_sn, ("Cat_A", "W1"))["y_pred"]) == [20.0, 10.0, 30.0, 10.0]
    assert list(_series_rows(f_sn, ("Cat_B", "W1"))["y_pred"]) == [6.0, 8.0, 4.0, 6.0]
    c_sn = _series_rows(f_sn, ("Cat_C", "W1"))
    assert list(cast(pd.Series, c_sn["y_pred"]).iloc[1:]) == [5.0, 7.0]

    cm_sn = rep_sn.by_tier["core"].unmasked_metrics
    assert cm_sn.macro_mae == pytest.approx((2.5 + 2.5 + 3.0) / 3.0)
    assert cm_sn.pooled_mae == pytest.approx((10.0 + 10.0 + 6.0) / 10.0)
    assert cm_sn.macro_rmse == pytest.approx((5.0 + math.sqrt(13.0) + math.sqrt(10.0)) / 3.0)
    assert cm_sn.pooled_rmse == pytest.approx(math.sqrt((100.0 + 52.0 + 20.0) / 10.0))
    assert cm_sn.pooled_wape == pytest.approx(20.0 / 94.0)
    assert cm_sn.macro_wape == pytest.approx((10.0 / 80.0 + 10.0 / 14.0) / 2.0)
    assert cm_sn.macro_mase == pytest.approx((0.5 + 0.625) / 2.0)
    assert cm_sn.macro_mase_median == pytest.approx(0.5625)


# 4. D-013 mask: strict >, <= last_date kept, boundary == threshold NOT masked, forecasts identical
def test_d013_mask_side_by_side_and_forecast_invariance() -> None:
    # Structural check: Stage 1 run_stream_evaluation accepts neither series_meta_df nor mask flag
    stage1_params = inspect.signature(run_stream_evaluation).parameters
    assert "series_meta_df" not in stage1_params
    assert "apply_d013_mask" not in stage1_params

    # S1 (core): steady active through t=9 (0 trailing zeros)
    # S2 (sparse): stops at t=6 -> trailing_zero_days = 3 > 2 (masked on t=7,8,9; t=6 kept)
    # S3 (extended): stops at t=7 -> trailing_zero_days = 2 == 2 (MUST NOT be masked, strict >)
    s1 = [10, 12, 10, 12, 10, 12, 10, 12, 10, 14]
    s2 = [8, 10, 8, 10, 8, 10, 10, 0, 0, 0]
    s3 = [6, 8, 6, 8, 6, 8, 6, 8, 0, 0]

    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_Active", "Whse_A"): list(enumerate(s1)),
            ("Cat_Stopped", "Whse_S"): list(enumerate(s2)),
            ("Cat_AtBoundary", "Whse_A"): list(enumerate(s3)),
        },
        num_days=10,
    )
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_Active",
                "warehouse": "Whse_A",
                "tier": "core",
                "last_date": _bday(b_days, 9),
            },
            {
                "category": "Cat_Stopped",
                "warehouse": "Whse_S",
                "tier": "sparse",
                "last_date": _bday(b_days, 6),
            },
            {
                "category": "Cat_AtBoundary",
                "warehouse": "Whse_A",
                "tier": "extended",
                "last_date": _bday(b_days, 7),
            },
        ]
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
        d013_trailing_zero_days=2,
    )

    stage1_only = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        eval_cfg,
        model_name="persistence",
    )
    report = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        series_meta_df=meta_df,
        eval_config=eval_cfg,
        model_name="persistence",
    )

    # Forecasts are byte-identical with and without series_meta_df / D-013 mask
    assert report.forecast_result.canonical_hash == stage1_only.canonical_hash
    assert report.forecast_result.forecasts.equals(stage1_only.forecasts)

    # Default build_series_eval_inputs must be unmasked (D-012)
    default_inputs, default_masked_info = build_series_eval_inputs(
        report.forecast_result, meta_df, eval_cfg
    )
    assert default_masked_info == []
    _assert_eval_inputs_equal(default_inputs, report.by_tier["all"].unmasked_inputs)

    # Only S2 is masked (strict > 2; S3 with trailing_zero_days == 2 is NOT masked)
    assert len(report.masked_series) == 1
    masked_s2 = report.masked_series[0]
    assert masked_s2.series_id == ("Cat_Stopped", "Whse_S")
    assert masked_s2.tier == "sparse"
    assert masked_s2.trailing_zero_days == 3
    assert masked_s2.masked_eval_ticks == 3
    assert masked_s2.fully_excluded is False

    # Hand-computed Unmasked vs Masked across "all":
    # S1: n=4, abs_err=10, actual=46, MAE=2.5, MASE=1.25
    # S2 unmasked: n=4, preds=[10,10,0,0], abs_err=10, actual=10, MAE=2.5, MASE=1.25
    # S2 masked (t=6 kept, t=7,8,9 masked): n=1, pred=10, abs_err=0, actual=10, MAE=0.0, MASE=0.0
    # S3 (both): n=4, preds=[8,6,8,0], abs_err=12, actual=14, MAE=3.0, MASE=1.5
    unmasked_all = report.by_tier["all"].unmasked_metrics
    masked_all = report.by_tier["all"].masked_metrics
    assert unmasked_all.macro_mae == pytest.approx((2.5 + 2.5 + 3.0) / 3.0)
    assert unmasked_all.pooled_mae == pytest.approx(32.0 / 12.0)
    assert unmasked_all.pooled_wape == pytest.approx(32.0 / 70.0)
    assert unmasked_all.macro_mase == pytest.approx((1.25 + 1.25 + 1.5) / 3.0)

    assert masked_all.macro_mae == pytest.approx((2.5 + 0.0 + 3.0) / 3.0)
    assert masked_all.pooled_mae == pytest.approx(22.0 / 9.0)
    assert masked_all.pooled_wape == pytest.approx(22.0 / 70.0)
    assert masked_all.macro_mase == pytest.approx((1.25 + 0.0 + 1.5) / 3.0)

    # S2's t=6 (date == last_date) was scored, not excluded
    s2_masked_metrics = {s.series_id: s for s in masked_all.per_series}[("Cat_Stopped", "Whse_S")]
    assert s2_masked_metrics.n_eval == 1
    assert not s2_masked_metrics.series_excluded

    # Sub-case: series stopping BEFORE eval_start_tick -> fully_excluded=True, include=False
    df_pre, data_cfg_pre, b_days_pre = _build_series_df(
        {
            ("Cat_Active", "Whse_A"): list(enumerate(s1)),
            ("Cat_PreStop", "Whse_S"): list(enumerate([2, 4, 2, 4, 2, 0, 0, 0, 0, 0])),
        },
        num_days=10,
    )
    meta_pre = pd.DataFrame(
        [
            {
                "category": "Cat_Active",
                "warehouse": "Whse_A",
                "tier": "core",
                "last_date": _bday(b_days_pre, 9),
            },
            {
                "category": "Cat_PreStop",
                "warehouse": "Whse_S",
                "tier": "sparse",
                "last_date": _bday(b_days_pre, 4),
            },
        ]
    )
    rep_pre = evaluate_forecaster(
        StreamSimulator(df_pre, data_config=data_cfg_pre),
        PersistenceForecaster(),
        series_meta_df=meta_pre,
        eval_config=eval_cfg,
    )
    assert len(rep_pre.masked_series) == 1
    assert rep_pre.masked_series[0].fully_excluded is True
    assert rep_pre.masked_series[0].masked_eval_ticks == 4
    pre_masked_s = {s.series_id: s for s in rep_pre.by_tier["sparse"].masked_metrics.per_series}[
        ("Cat_PreStop", "Whse_S")
    ]
    assert pre_masked_s.series_excluded is True
    assert pre_masked_s.series_exclusion_reason == "retired_d013"
    assert pre_masked_s.n_eval == 0


# 5. Determinism: two independent runs produce an identical canonical hash
def test_harness_determinism_identical_hash() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + (t % 3)) for t in range(10)],
            ("Cat_B", "W1"): [(t, 20 + t) for t in range(10)],
        },
        num_days=10,
    )
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 9),
            },
            {
                "category": "Cat_B",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 9),
            },
        ]
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
    )

    for mk in (PersistenceForecaster, lambda: SeasonalNaiveForecaster(5)):
        r1 = evaluate_forecaster(StreamSimulator(df, data_config=data_cfg), mk(), meta_df, eval_cfg)
        r2 = evaluate_forecaster(StreamSimulator(df, data_config=data_cfg), mk(), meta_df, eval_cfg)
        assert r1.forecast_result.canonical_hash == r2.forecast_result.canonical_hash
        assert r1.forecast_result.forecasts.equals(r2.forecast_result.forecasts)
        assert r1.by_tier["core"].unmasked_metrics == r2.by_tier["core"].unmasked_metrics


# 6. Forecaster validation errors & tier/primary_tier guards
def test_forecaster_validation_errors_and_tier_guards() -> None:
    df, data_cfg, b_days = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(4)]},
        num_days=4,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=1,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    class _ConstantValueForecaster:
        def __init__(self, value: Any) -> None:
            self._val = value
            self._seen: set[SeriesKey] = set()

        def update(self, event: TickEvent) -> None:
            for r in event.records:
                self._seen.add((r.category, r.warehouse))

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            return {sid: self._val for sid in self._seen}

    for bad_val in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="finite|bool"):
            run_stream_evaluation(
                StreamSimulator(df, data_config=data_cfg),
                _ConstantValueForecaster(bad_val),
                eval_cfg,
            )

    class _MissingSeriesForecaster:
        def update(self, event: TickEvent) -> None:
            pass

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            return {}

    with pytest.raises(ValueError, match="missing"):
        run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            _MissingSeriesForecaster(),
            eval_cfg,
        )

    class _ExtraSeriesForecaster:
        def __init__(self) -> None:
            self._seen: set[SeriesKey] = set()

        def update(self, event: TickEvent) -> None:
            for r in event.records:
                self._seen.add((r.category, r.warehouse))

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            out = {sid: 1.0 for sid in self._seen}
            out[("Phantom", "W9")] = 1.0
            return out

    with pytest.raises(ValueError, match="extra|unexpected"):
        run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            _ExtraSeriesForecaster(),
            eval_cfg,
        )

    # Primary tier missing -> ValueError; present-only tiers + "all" evaluated cleanly
    res = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        eval_cfg,
    )
    sparse_only_meta = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "tier": "sparse",
                "last_date": _bday(b_days, -1),
            },
            # Absent tier in meta must NOT cause evaluate_cohort(tiers={"core"}) to fail
            {
                "category": "Cat_Absent",
                "warehouse": "W2",
                "tier": "core",
                "last_date": _bday(b_days, -1),
            },
        ]
    )
    with pytest.raises(ValueError, match="primary_tier"):
        score_forecast_result(res, sparse_only_meta, eval_cfg, primary_tier="core")

    sparse_report = score_forecast_result(res, sparse_only_meta, eval_cfg, primary_tier="sparse")
    assert set(sparse_report.by_tier.keys()) == {"sparse", "all"}
    assert sparse_report.meta_series_not_streamed == (("Cat_Absent", "W2"),)
    assert score_forecast_result(res, None, eval_cfg).meta_series_not_streamed == ()


# 7. Edge cases: eval_start_tick = 0 & trailing post-stream forecast excluded from table/hash
def test_eval_start_tick_zero_first_tick_unscored() -> None:
    # A: ticks 0..3 = [10, 12, 16, 20]; B: ticks 2..3 = [5, 8]
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(0, 10), (1, 12), (2, 16), (3, 20)],
            ("Cat_B", "W1"): [(2, 5), (3, 8)],
        },
        num_days=4,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=0,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
    )
    rep = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        eval_config=eval_cfg,
    )
    f_df = rep.forecast_result.forecasts
    tick0 = cast(pd.DataFrame, f_df[f_df["tick"] == 0])
    assert list(tick0["scored"]) == [False]
    assert math.isnan(float(cast(pd.Series, tick0["y_pred"]).iloc[0]))
    assert rep.forecast_result.history_by_series[("Cat_A", "W1")].size == 0
    assert rep.forecast_result.history_by_series[("Cat_B", "W1")].size == 0

    # A scored on t=1,2,3: preds=[10,12,16], actuals=[12,16,20], err=[2,4,4] -> MAE=10/3
    # B scored on t=3: pred=5, actual=8 -> MAE=3.0
    cm = rep.by_tier["all"].unmasked_metrics
    per_s = {s.series_id: s for s in cm.per_series}
    assert per_s[("Cat_A", "W1")].n_eval == 3
    assert per_s[("Cat_A", "W1")].mae == pytest.approx(10.0 / 3.0)
    assert per_s[("Cat_A", "W1")].mase_exclusion_reason == "insufficient_history"
    assert per_s[("Cat_B", "W1")].n_eval == 1
    assert per_s[("Cat_B", "W1")].mae == pytest.approx(3.0)
    assert cm.n_wape_excluded == 2
    assert cm.n_mase_excluded == 2


def test_trailing_post_stream_forecast_validated_but_excluded_from_table_and_hash() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(5)]},
        num_days=5,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    base_res = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        eval_cfg,
    )

    class _TrailingOverrideForecaster(PersistenceForecaster):
        def __init__(self, override_val: float) -> None:
            super().__init__()
            self._override_val = override_val
            self._last_tick = -1

        def update(self, event: TickEvent) -> None:
            super().update(event)
            self._last_tick = event.tick

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            pred = dict(super().predict(next_date))
            if self._last_tick == 4:
                return {sid: self._override_val for sid in pred}
            return pred

    override_res = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        _TrailingOverrideForecaster(override_val=999999.0),
        eval_cfg,
    )
    # Forecasts table and hash exclude the post-stream trailing forecast (target tick 5)
    assert int(cast(Any, override_res.forecasts["tick"].max())) == 4
    assert override_res.forecasts.equals(base_res.forecasts)
    assert override_res.canonical_hash == base_res.canonical_hash
    # Issued forecasts DO capture the forecast issued at tick 4 (for cut tick 4 invariance)
    assert override_res.issued_bytes_up_to(4) != base_res.issued_bytes_up_to(4)
    assert override_res.issued_bytes_up_to(3) == base_res.issued_bytes_up_to(3)

    # Trailing post-stream forecast is still validated (NaN on final tick raises ValueError)
    with pytest.raises(ValueError, match="finite"):
        run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            _TrailingOverrideForecaster(override_val=float("nan")),
            eval_cfg,
        )


def test_hash_sensitivity() -> None:
    a_vals = [10, 20, 10, 30, 10, 15, 20, 10, 30, 20]
    b_vals = [4, 6, 8, 4, 6, 8, 6, 8, 0, 0]
    c_vals = [(7, 5), (8, 7), (9, 11)]
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): list(enumerate(a_vals)),
            ("Cat_B", "W1"): list(enumerate(b_vals)),
            ("Cat_C", "W1"): c_vals,
        },
        num_days=10,
    )
    tiny_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=6,
    )
    res_pers = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        tiny_cfg,
    )
    res_sn = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        SeasonalNaiveForecaster(seasonal_period=tiny_cfg.mase_seasonal_period),
        tiny_cfg,
    )
    # (a) Different models on the same stream give different hashes
    assert res_pers.canonical_hash != res_sn.canonical_hash

    # (c) Golden SHA-256 literal for persistence on test 3 tiny stream
    # regression pin of current behaviour, not a result
    assert (
        res_pers.canonical_hash
        == "3f914e94f65ce5fed9bb7de40b6f1ac21b1963dc62b1d6cb21c371a0c844859a"
    )

    # (b) Perturbing ONE scored forecast value (forecast issued at tick 2 for target tick 3)
    df_small, data_small, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(5)]},
        num_days=5,
    )
    small_cfg = EvaluationConfig(
        eval_start_tick=1,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    base = run_stream_evaluation(
        StreamSimulator(df_small, data_config=data_small),
        PersistenceForecaster(),
        small_cfg,
    )

    class _SingleTargetBumpForecaster(PersistenceForecaster):
        def __init__(self) -> None:
            super().__init__()
            self._last_tick = -1

        def update(self, event: TickEvent) -> None:
            super().update(event)
            self._last_tick = event.tick

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            out = dict(super().predict(next_date))
            if self._last_tick == 2:
                return {sid: val + 1.0 for sid, val in out.items()}
            return out

    bumped = run_stream_evaluation(
        StreamSimulator(df_small, data_config=data_small),
        _SingleTargetBumpForecaster(),
        small_cfg,
    )
    assert bumped.canonical_hash != base.canonical_hash


def test_snapshot_protects_against_live_mutating_dict() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(6)],
            ("Cat_B", "W1"): [(t, 30 - t) for t in range(6)],
        },
        num_days=6,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    class _CopyForecaster(PersistenceForecaster):
        pass

    class _MutatingLiveDictForecaster:
        def __init__(self) -> None:
            self._live: dict[SeriesKey, float] = {}

        def update(self, event: TickEvent) -> None:
            # Mutates the same dict instance returned by the prior predict() call
            for sid in list(self._live.keys()):
                self._live[sid] = -999.0
            for rec in event.records:
                self._live[(rec.category, rec.warehouse)] = float(rec.demand)

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            _ = next_date
            return self._live

    res_copy = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        _CopyForecaster(),
        eval_cfg,
    )
    res_live = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        _MutatingLiveDictForecaster(),
        eval_cfg,
    )
    assert res_live.forecasts.equals(res_copy.forecasts)
    assert res_live.issued_bytes_up_to(5) == res_copy.issued_bytes_up_to(5)
    assert res_live.canonical_hash == res_copy.canonical_hash


def test_d013_mask_with_unscored_first_appearance() -> None:
    # S_late: first appears at t=5 (>= eval_start_tick=4), last_date=b_days[6] (> first_tick=5)
    #   eval ticks t=5..9 -> base_mask=[False, True, True, True, True]
    #   active_window (<= b_days[6])=[True, True, False, False, False]; eval_mask[0] stays False
    # S_zero: first appears at t=4 with all-zero demand, last_date=b_days[0] (< first_tick=4)
    #   eval ticks t=4..9 -> base_mask=[False, True, True, True, True, True]
    #   masked_eval_ticks MUST count only the 5 scored rows (NOT unscored row at t=4)
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_Late", "Whse_S"): [(5, 10), (6, 20), (7, 0), (8, 0), (9, 0)],
            ("Cat_Zero", "Whse_S"): [(t, 0) for t in range(4, 10)],
        },
        num_days=10,
    )
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_Late",
                "warehouse": "Whse_S",
                "tier": "sparse",
                "last_date": _bday(b_days, 6),
            },
            {
                "category": "Cat_Zero",
                "warehouse": "Whse_S",
                "tier": "sparse",
                "last_date": _bday(b_days, 0),
            },
        ]
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=4,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
        d013_trailing_zero_days=2,
    )
    rep = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        series_meta_df=meta_df,
        eval_config=eval_cfg,
        primary_tier="sparse",
    )

    masked_by_id = {inp.series_id: inp for inp in rep.by_tier["sparse"].masked_inputs}
    assert list(cast(Any, masked_by_id[("Cat_Late", "Whse_S")].eval_mask)) == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert list(cast(Any, masked_by_id[("Cat_Zero", "Whse_S")].eval_mask)) == [
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert masked_by_id[("Cat_Zero", "Whse_S")].include is False

    info_by_id = {m.series_id: m for m in rep.masked_series}
    assert info_by_id[("Cat_Late", "Whse_S")].masked_eval_ticks == 3
    assert info_by_id[("Cat_Late", "Whse_S")].fully_excluded is False
    assert info_by_id[("Cat_Zero", "Whse_S")].masked_eval_ticks == 5
    assert info_by_id[("Cat_Zero", "Whse_S")].fully_excluded is True

    late_metrics = {m.series_id: m for m in rep.by_tier["sparse"].masked_metrics.per_series}[
        ("Cat_Late", "Whse_S")
    ]
    assert late_metrics.n_eval == 1
    assert late_metrics.mae == pytest.approx(10.0)


def test_harness_stream_and_mapping_guards() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(6)]},
        num_days=6,
    )
    base_events = list(StreamSimulator(df, data_config=data_cfg))
    eval_cfg = EvaluationConfig(
        eval_start_tick=2,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    # 4a. eval_start_tick > last stream tick
    too_late_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    with pytest.raises(ValueError, match="eval_start_tick"):
        run_stream_evaluation(base_events, PersistenceForecaster(), too_late_cfg)

    # 4b. stream missing tick eval_start_tick - 1 (tick 1)
    missing_warmup = [e for e in base_events if e.tick != eval_cfg.eval_start_tick - 1]
    with pytest.raises(ValueError, match="Missing pending forecast"):
        run_stream_evaluation(missing_warmup, PersistenceForecaster(), eval_cfg)

    # 4c. stream missing one tick AFTER eval_start_tick (tick 3)
    missing_eval_tick = [e for e in base_events if e.tick != eval_cfg.eval_start_tick + 1]
    with pytest.raises(ValueError, match="does not match"):
        run_stream_evaluation(missing_eval_tick, PersistenceForecaster(), eval_cfg)

    # 4d. duplicated or out-of-order tick
    duplicate_tick = [base_events[0], base_events[1], base_events[1]]
    with pytest.raises(ValueError, match="strictly increasing"):
        run_stream_evaluation(duplicate_tick, PersistenceForecaster(), eval_cfg)
    out_of_order = [base_events[1], base_events[0]]
    with pytest.raises(ValueError, match="strictly increasing"):
        run_stream_evaluation(out_of_order, PersistenceForecaster(), eval_cfg)

    # 4e. predict returns a list of (key, value) pairs instead of Mapping
    class _ListPairsForecaster:
        def __init__(self) -> None:
            self._seen: set[SeriesKey] = set()

        def update(self, event: TickEvent) -> None:
            for r in event.records:
                self._seen.add((r.category, r.warehouse))

        def predict(self, next_date: pd.Timestamp) -> Any:
            _ = next_date
            return [(sid, 1.0) for sid in sorted(self._seen)]

    with pytest.raises(ValueError, match="must return a Mapping"):
        run_stream_evaluation(base_events, _ListPairsForecaster(), eval_cfg)


def test_seasonal_naive_period_guard_and_default_primary_tier() -> None:
    with pytest.raises(ValueError, match="seasonal_period"):
        SeasonalNaiveForecaster(0)

    df, data_cfg, b_days = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(4)]},
        num_days=4,
    )
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "tier": "core",
                "last_date": _bday(b_days, 3),
            }
        ]
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=1,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    res = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        PersistenceForecaster(),
        eval_cfg,
    )
    assert score_forecast_result(res, meta_df, eval_cfg).primary_tier == "core"
    assert score_forecast_result(res, None, eval_cfg).primary_tier == "all"


# 8. Real Parquet integration test (structural invariants only, no accuracy assertions)
@pytest.mark.integration
def test_real_parquet_harness_integration() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    processed_dir = repo_root / "data" / "processed"
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"
    if not series_path.is_file() or not meta_path.is_file():
        pytest.skip("Processed series parquet tables not found")

    cfg = load_config(repo_root / "configs" / "project.yaml")
    series_table = pq.read_table(series_path)
    meta_table = pq.read_table(meta_path)
    meta_df = meta_table.to_pandas()

    axis_dates = pd.date_range(cfg.data.window_start, cfg.data.window_end, freq="B")
    assert len(axis_dates) == 1305
    eval_start_date = _bday(axis_dates, cfg.evaluation.eval_start_tick)

    # Independently derive eval row and scored forecast counts from series.parquet via pyarrow
    cats = series_table.column("category").to_pylist()
    whses = series_table.column("warehouse").to_pylist()
    dates = series_table.column("date").to_pylist()
    first_date_by_series: dict[tuple[str, str], pd.Timestamp] = {}
    expected_eval_rows = 0
    for c_val, w_val, d_val in zip(cats, whses, dates, strict=True):
        d_ts = cast(pd.Timestamp, pd.Timestamp(d_val))
        sid = (str(c_val), str(w_val))
        if sid not in first_date_by_series or d_ts < first_date_by_series[sid]:
            first_date_by_series[sid] = d_ts
        if d_ts >= eval_start_date:
            expected_eval_rows += 1
    expected_first_ticks_in_eval = sum(
        1 for first_d in first_date_by_series.values() if first_d >= eval_start_date
    )
    expected_scored_forecasts = expected_eval_rows - expected_first_ticks_in_eval

    # D-013: 6 Whse_S series with trailing zero days in 124..329 (>30 business days)
    expected_d013_count = 6
    expected_d013_min_trailing = 124
    expected_d013_max_trailing = 329
    masked_meta_sub = cast(
        pd.DataFrame,
        meta_df[meta_df["trailing_zero_days"] > cfg.evaluation.d013_trailing_zero_days],
    )
    expected_masked_from_meta = {
        (str(cat), str(whse)): int(tz)
        for cat, whse, tz in zip(
            masked_meta_sub["category"],
            masked_meta_sub["warehouse"],
            masked_meta_sub["trailing_zero_days"],
            strict=True,
        )
    }
    assert len(expected_masked_from_meta) == expected_d013_count

    for forecaster in (
        PersistenceForecaster(),
        SeasonalNaiveForecaster(seasonal_period=cfg.evaluation.mase_seasonal_period),
    ):
        sim = StreamSimulator.from_parquet(
            processed_dir, config=cfg.simulator, data_config=cfg.data
        )
        rep = evaluate_forecaster(
            sim,
            forecaster,
            series_meta_df=meta_df,
            eval_config=cfg.evaluation,
            model_name=forecaster.name,
        )

        assert rep.forecast_result.n_ticks == 1305
        assert len(rep.forecast_result.forecasts) == expected_eval_rows
        assert int(cast(Any, rep.forecast_result.forecasts["scored"].sum())) == (
            expected_scored_forecasts
        )
        assert rep.primary_tier == "core"
        assert rep.by_tier["core"].unmasked_metrics.n_series_in_cohort == 41
        assert rep.by_tier["extended"].unmasked_metrics.n_series_in_cohort == 22
        assert rep.by_tier["sparse"].unmasked_metrics.n_series_in_cohort == 31
        assert rep.by_tier["all"].unmasked_metrics.n_series_in_cohort == 94

        # Zero "insufficient_history" exclusions in core and extended under eval_start_tick = 261
        for tier_name in ("core", "extended"):
            tm = rep.by_tier[tier_name].unmasked_metrics
            assert tm.mase_exclusion_counts.get("insufficient_history", 0) == 0
            assert tm.wape_exclusion_counts.get("insufficient_history", 0) == 0

        # Core is unaffected by D-013 mask (all 6 retired series are sparse)
        assert rep.by_tier["core"].unmasked_metrics == rep.by_tier["core"].masked_metrics

        # Masked set matches D-013 (6 Whse_S series, trailing zeros 124..329) and series_meta
        assert len(rep.masked_series) == expected_d013_count
        assert all(m.series_id[1] == "Whse_S" for m in rep.masked_series)
        assert min(m.trailing_zero_days for m in rep.masked_series) == expected_d013_min_trailing
        assert max(m.trailing_zero_days for m in rep.masked_series) == expected_d013_max_trailing
        actual_masked = {m.series_id: m.trailing_zero_days for m in rep.masked_series}
        assert actual_masked == expected_masked_from_meta
        assert rep.meta_series_not_streamed == ()
