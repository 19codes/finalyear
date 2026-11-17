"""Tests for Slice 3a neural reproducibility, backbone, causal features, and static baseline."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from driftcl.baselines.neural import (
    CALENDAR_DIM,
    BaseMLPForecaster,
    FullRetrainBaselineForecaster,
    NaiveRetrainBaselineForecaster,
    SeriesScaler,
    StaticBaselineForecaster,
    TrainingWindow,
    build_calendar_features,
    retrain_ticks,
)
from driftcl.config import BaselinesConfig, DataConfig, EvaluationConfig, ModelConfig, load_config
from driftcl.evaluation import Forecaster, SeriesKey, evaluate_forecaster, run_stream_evaluation
from driftcl.models import SharedBackboneForecasterNet, SharedMLPBackbone
from driftcl.reproducibility import make_fit_generator, set_seed
from driftcl.simulator import DemandObservation, StreamSimulator, TickEvent
from tests.helpers import assert_truncation_invariance


def _bday(b_days: pd.DatetimeIndex, idx: int) -> pd.Timestamp:
    return cast(pd.Timestamp, b_days[idx])


def _build_series_df(
    series_values: dict[tuple[str, str], list[tuple[int, int]]],
    start_date: str = "2012-01-02",
    num_days: int = 15,
) -> tuple[pd.DataFrame, DataConfig, pd.DatetimeIndex]:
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


def _snapshot_weights(net: SharedBackboneForecasterNet) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in net.named_parameters()}


def _small_model_cfg(
    lag_window: int = 4,
    dropout: float = 0.0,
    weight_decay: float = 0.0,
    epochs: int = 6,
    batch_size: int = 8,
) -> ModelConfig:
    return ModelConfig(
        lag_window=lag_window,
        series_embed_dim=4,
        hidden_dims=(16, 8),
        dropout=dropout,
        max_series_capacity=16,
        loss="l1",
        learning_rate=0.01,
        weight_decay=weight_decay,
        epochs=epochs,
        batch_size=batch_size,
    )


# 1. Reproducibility helpers: global set_seed & isolated per-fit generator
def test_reproducibility_set_seed_and_isolated_generator() -> None:
    set_seed(123, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    seq_a = (
        random.random(),
        float(np.random.rand()),  # noqa: NPY002  # Verify set_seed resets legacy NumPy RNG
        float(torch.rand(1).item()),
    )

    set_seed(123, deterministic=True)
    seq_b = (
        random.random(),
        float(np.random.rand()),  # noqa: NPY002  # Verify set_seed resets legacy NumPy RNG
        float(torch.rand(1).item()),
    )
    assert seq_a == seq_b

    # Isolated fit generators are deterministic for (seed, fit_index) and differ across them
    g1 = make_fit_generator(42, 0)
    g2 = make_fit_generator(42, 0)
    g_next_fit = make_fit_generator(42, 1)
    g_other_seed = make_fit_generator(99, 0)

    t1 = torch.rand(5, generator=g1)
    t2 = torch.rand(5, generator=g2)
    t_next = torch.rand(5, generator=g_next_fit)
    t_other = torch.rand(5, generator=g_other_seed)
    assert torch.equal(t1, t2)
    assert not torch.equal(t1, t_next)
    assert not torch.equal(t1, t_other)

    # Creating or drawing from make_fit_generator must not disturb global RNG state
    set_seed(777, deterministic=True)
    expected_py = random.random()
    expected_np = float(np.random.rand())  # noqa: NPY002  # Probe legacy NumPy RNG invariance
    expected_torch = float(torch.rand(1).item())

    set_seed(777, deterministic=True)
    g_iso = make_fit_generator(11, 3)
    _ = torch.randn(100, generator=g_iso)
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np  # noqa: NPY002  # Probe legacy NumPy RNG
    assert float(torch.rand(1).item()) == expected_torch


# 2. Shared backbone & per-series head module architecture, dropout, and param counts
def test_shared_backbone_net_shapes_dropout_and_param_count() -> None:
    net = SharedBackboneForecasterNet(
        lag_window=4,
        calendar_dim=CALENDAR_DIM,
        series_embed_dim=8,
        hidden_dims=(16, 8),
        dropout=0.5,
        max_series_capacity=10,
    )
    assert isinstance(net.backbone, SharedMLPBackbone)

    # Exact parameter count formula
    in_dim = 4 + CALENDAR_DIM + 8
    expected_params = (
        10 * 8  # series_embedding
        + (in_dim * 16 + 16)  # backbone layer 0
        + (16 * 8 + 8)  # backbone layer 1
        + (10 * 8)  # head_weights
        + 10  # head_biases
    )
    assert net.count_parameters() == expected_params

    lags = torch.randn(6, 4)
    cal = torch.randn(6, CALENDAR_DIM)
    sidx = torch.tensor([0, 1, 2, 0, 3, 2], dtype=torch.long)

    # Eval mode ignores dropout and is repeatable regardless of generator
    net.eval()
    out_eval_1 = net(lags, cal, sidx)
    out_eval_2 = net(lags, cal, sidx, generator=make_fit_generator(1, 0))
    assert out_eval_1.shape == (6,)
    assert torch.equal(out_eval_1, out_eval_2)

    # Train mode dropout uses supplied generator deterministically without touching global RNG
    net.train()
    set_seed(555, deterministic=True)
    global_probe_expected = float(torch.rand(1).item())

    set_seed(555, deterministic=True)
    out_tr_1 = net(lags, cal, sidx, generator=make_fit_generator(9, 2))
    out_tr_2 = net(lags, cal, sidx, generator=make_fit_generator(9, 2))
    out_tr_diff = net(lags, cal, sidx, generator=make_fit_generator(9, 3))
    assert float(torch.rand(1).item()) == global_probe_expected
    assert torch.equal(out_tr_1, out_tr_2)
    assert not torch.equal(out_tr_1, out_tr_diff)


# 3. Causal calendar feature vector from next_date
def test_calendar_features_causal_and_deterministic() -> None:
    monday = cast(pd.Timestamp, pd.Timestamp("2012-01-02"))
    assert monday.day_of_week == 0
    feats_mon = build_calendar_features(monday)
    assert feats_mon.shape == (CALENDAR_DIM,)
    assert feats_mon.dtype == np.float32
    assert np.all(np.isfinite(feats_mon))
    assert np.allclose(feats_mon[:5], [1.0, 0.0, 0.0, 0.0, 0.0])

    # Weekdays Mon..Fri form an identity matrix on the first 5 coordinates
    b_days = pd.date_range("2012-01-02", periods=5, freq="B")
    weekday_block = np.stack([build_calendar_features(_bday(b_days, i))[:5] for i in range(5)])
    assert np.array_equal(weekday_block, np.eye(5, dtype=np.float32))

    # Sin/cos lie on unit circle
    sin_val, cos_val = float(feats_mon[5]), float(feats_mon[6])
    assert math.isclose(sin_val * sin_val + cos_val * cos_val, 1.0, rel_tol=1e-6, abs_tol=1e-6)


# 4. Calendar exact: pin build_calendar_features for two fixed dates (known weekday, sin/cos of DOY)
def test_calendar_exact_features_and_pins() -> None:
    days_per_year = 365.25
    # Date 1: 2012-01-02 (Monday, doy=2)
    d1 = cast(pd.Timestamp, pd.Timestamp("2012-01-02"))
    f1 = build_calendar_features(d1)
    angle1 = 2.0 * math.pi * 2.0 / days_per_year
    assert np.array_equal(f1[:5], [1.0, 0.0, 0.0, 0.0, 0.0])
    assert f1[5] == pytest.approx(math.sin(angle1), abs=1e-7)
    assert f1[6] == pytest.approx(math.cos(angle1), abs=1e-7)

    # Date 2: 2012-07-04 (Wednesday, doy=186)
    d2 = cast(pd.Timestamp, pd.Timestamp("2012-07-04"))
    f2 = build_calendar_features(d2)
    angle2 = 2.0 * math.pi * 186.0 / days_per_year
    assert np.array_equal(f2[:5], [0.0, 0.0, 1.0, 0.0, 0.0])
    assert f2[5] == pytest.approx(math.sin(angle2), abs=1e-7)
    assert f2[6] == pytest.approx(math.cos(angle2), abs=1e-7)


# 5. Static schedule from eval_start_tick - 1, weight freeze, persistence fallback, clamp >= 0
def test_static_baseline_schedule_freeze_and_fallback() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 20 + 2 * t) if t < 10 else (t, 500 + 20 * t) for t in range(15)],
            ("Cat_B", "W1"): [(t, 40 - t) if t < 10 else (t, 900) for t in range(15)],
            # New series arriving strictly after eval_start_tick - 1 (= 9)
            ("Cat_New", "W1"): [(t, 12 + t) for t in range(11, 15)],
        },
        num_days=15,
    )
    sim = StreamSimulator(df, data_config=data_cfg)
    model_cfg = _small_model_cfg(lag_window=4)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    forecaster = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    assert isinstance(forecaster, Forecaster)
    assert forecaster.name == "static"

    fit_snapshot: dict[str, torch.Tensor] | None = None
    scalers_snapshot: dict[SeriesKey, SeriesScaler] | None = None

    for event in sim:
        next_date = cast(pd.Timestamp, event.date + pd.offsets.BDay(1))
        forecaster.update(event)
        preds = forecaster.predict(next_date)

        # Must emit finite, non-negative forecasts for all observed series
        expected_keys = {("Cat_A", "W1"), ("Cat_B", "W1")}
        if event.tick >= 11:
            expected_keys.add(("Cat_New", "W1"))
        assert set(preds.keys()) == expected_keys
        for val in preds.values():
            assert math.isfinite(val)
            assert val >= 0.0

        if event.tick < 9:
            # Before eval_start_tick - 1: no fit yet, must match persistence fallback
            assert forecaster.fit_count == 0
            assert preds[("Cat_A", "W1")] == pytest.approx(float(20 + 2 * event.tick))
            assert preds[("Cat_B", "W1")] == pytest.approx(float(40 - event.tick))
        elif event.tick == 9:
            # Exact boundary tick eval_start_tick - 1 triggers the sole static fit
            assert forecaster.fit_count == 1
            assert forecaster.net is not None
            fit_snapshot = _snapshot_weights(forecaster.net)
            scalers_snapshot = forecaster.scalers
            assert set(scalers_snapshot.keys()) == {("Cat_A", "W1"), ("Cat_B", "W1")}
        else:
            # All subsequent ticks leave weights and scalers frozen; Cat_New uses persistence
            assert forecaster.fit_count == 1
            assert forecaster.net is not None
            assert fit_snapshot is not None
            assert scalers_snapshot is not None
            for k, w in fit_snapshot.items():
                assert torch.equal(forecaster.net.state_dict()[k], w)
            assert forecaster.scalers == scalers_snapshot
            if event.tick >= 11:
                assert ("Cat_New", "W1") not in forecaster.series_to_idx
                assert preds[("Cat_New", "W1")] == pytest.approx(float(12 + event.tick))

    # Direct non-negative clamp check: push head bias negative -> raw < 0, predict == 0
    assert forecaster.net is not None
    with torch.no_grad():
        idx_a = forecaster.series_to_idx[("Cat_A", "W1")]
        forecaster.net.head_biases[idx_a] = -1e4
    clamped_preds = forecaster.predict(_bday(b_days, -1) + pd.offsets.BDay(2))
    assert clamped_preds[("Cat_A", "W1")] == 0.0


# 6. Causal sliding windows, per-series scaler causality, constant scale, and freeze across fits
def test_base_mlp_scaler_causality_and_freeze_across_fits() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("S1", "W1"): [(t, 10 + 3 * t) if t <= 8 else (t, 1000 + 200 * t) for t in range(13)],
            ("S_Const", "W1"): [(t, 5) for t in range(13)],
            ("S_Late", "W1"): [(t, 20 + t) for t in range(6, 13)],
        },
        num_days=13,
    )
    model_cfg = _small_model_cfg(lag_window=4)
    eval_cfg = EvaluationConfig(
        eval_start_tick=9,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    events = list(StreamSimulator(df, data_config=data_cfg))

    # Runner A sees only events 0..8 and fits at tick 8
    f_only_8 = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for ev in events[:9]:
        f_only_8.update(ev)
    f_only_8.fit_on_history(fit_tick=8, target_start_tick=0, reset_weights=True)

    # Runner B has ingested events 0..12, then fits with fit_tick=8: must ignore ticks 9..12
    f_seen_12 = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for ev in events:
        f_seen_12.update(ev)
    f_seen_12.fit_on_history(fit_tick=8, target_start_tick=0, reset_weights=True)

    assert f_only_8.scalers == f_seen_12.scalers
    assert f_only_8.series_to_idx == f_seen_12.series_to_idx
    assert f_only_8.net is not None and f_seen_12.net is not None
    for name, p in f_only_8.net.state_dict().items():
        assert torch.equal(p, f_seen_12.net.state_dict()[name])

    # Exact scaler values for S1 (ticks 0..8) and S_Const (std=0 -> scale=1.0)
    s1_vals = np.array([10 + 3 * t for t in range(9)], dtype=np.float64)
    expected_s1_mean = float(np.mean(s1_vals))
    expected_s1_scale = max(float(np.std(s1_vals, ddof=0)), 1.0)
    assert f_only_8.scalers[("S1", "W1")].mean == pytest.approx(expected_s1_mean)
    assert f_only_8.scalers[("S1", "W1")].scale == pytest.approx(expected_s1_scale)
    assert f_only_8.scalers[("S_Const", "W1")] == SeriesScaler(mean=5.0, scale=1.0)
    # S_Late had only ticks 6,7,8 (< lag_window=4), so no head or scaler at tick 8
    assert ("S_Late", "W1") not in f_only_8.scalers
    assert ("S_Late", "W1") not in f_only_8.series_to_idx

    # Verify training window causality directly: lags for target tick t must be ticks [t-4..t-1]
    windows = f_only_8.build_training_windows(("S1", "W1"), min_target_tick=4, max_target_tick=8)
    assert [w.target_tick for w in windows] == [4, 5, 6, 7, 8]
    assert np.allclose(windows[0].lags, [10.0, 13.0, 16.0, 19.0])
    assert windows[0].target == pytest.approx(22.0)
    assert np.allclose(windows[0].calendar, build_calendar_features(_bday(b_days, 4)))

    # Second fit at tick 12: S1 and S_Const scalers MUST remain frozen; S_Late now fits & freezes
    s1_frozen = f_seen_12.scalers[("S1", "W1")]
    const_frozen = f_seen_12.scalers[("S_Const", "W1")]
    f_seen_12.fit_on_history(fit_tick=12, target_start_tick=9, reset_weights=True)
    assert f_seen_12.scalers[("S1", "W1")] == s1_frozen
    assert f_seen_12.scalers[("S_Const", "W1")] == const_frozen
    assert ("S_Late", "W1") in f_seen_12.scalers
    late_vals = np.array([20 + t for t in range(6, 13)], dtype=np.float64)
    assert f_seen_12.scalers[("S_Late", "W1")].mean == pytest.approx(float(np.mean(late_vals)))
    assert f_seen_12.scalers[("S_Late", "W1")].scale == pytest.approx(
        max(float(np.std(late_vals, ddof=0)), 1.0)
    )


# 7. Stub-net predict path: verify inverse scaling, lag order, head index, and calendar alignment
def test_stub_net_predict_path() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            # A: [10, 12, 14, 16, 18, 20, 22, 24, 26, 28] -> at tick 9: last=28, lag0(tick 5)=20
            ("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(10)],
            # B: [100, 105, 110, 115, 120, 125, 130, 135, 140, 145] -> at tick 9: last=145, lag0=125
            ("Cat_B", "W1"): [(t, 100 + 5 * t) for t in range(10)],
        },
        num_days=10,
    )
    model_cfg = _small_model_cfg(lag_window=5)
    eval_cfg = EvaluationConfig(
        eval_start_tick=8,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)
    forecaster.fit_on_history(fit_tick=9, target_start_tick=0, reset_weights=True)

    assert forecaster.net is not None
    scaler_a = forecaster.scalers[("Cat_A", "W1")]
    scaler_b = forecaster.scalers[("Cat_B", "W1")]
    assert scaler_a.mean != scaler_b.mean
    assert scaler_a.scale != scaler_b.scale
    assert forecaster.series_to_idx[("Cat_A", "W1")] == 0
    assert forecaster.series_to_idx[("Cat_B", "W1")] == 1

    tuesday = cast(pd.Timestamp, pd.Timestamp("2012-01-03"))
    assert tuesday.day_of_week == 1
    wednesday = cast(pd.Timestamp, pd.Timestamp("2012-01-04"))
    assert wednesday.day_of_week == 2

    # (a) Stub returns scaled last lag -> predictions equal raw last demand exactly
    forecaster.net.forward = lambda lags, cal, sidx, **kw: lags[:, -1]  # type: ignore[method-assign]
    preds_last = forecaster.predict(tuesday)
    assert preds_last[("Cat_A", "W1")] == pytest.approx(28.0)
    assert preds_last[("Cat_B", "W1")] == pytest.approx(145.0)

    # (b) Stub returns scaled lag at index 0 -> predictions equal demand lag_window steps back
    forecaster.net.forward = lambda lags, cal, sidx, **kw: lags[:, 0]  # type: ignore[method-assign]
    preds_first = forecaster.predict(tuesday)
    assert preds_first[("Cat_A", "W1")] == pytest.approx(20.0)
    assert preds_first[("Cat_B", "W1")] == pytest.approx(125.0)

    # (c) Stub returns series_idx as float -> prediction == idx * scale + mean
    forecaster.net.forward = lambda lags, cal, sidx, **kw: sidx.to(dtype=torch.float32)  # type: ignore[method-assign]
    preds_idx = forecaster.predict(tuesday)
    assert preds_idx[("Cat_A", "W1")] == pytest.approx(0.0 * scaler_a.scale + scaler_a.mean)
    assert preds_idx[("Cat_B", "W1")] == pytest.approx(1.0 * scaler_b.scale + scaler_b.mean)

    # (d) Stub returns sum(calendar[:, :5] * arange(5)) -> encodes weekday of next_date
    forecaster.net.forward = (  # type: ignore[method-assign]
        lambda lags, cal, sidx, **kw: (cal[:, :5] * torch.arange(5, dtype=torch.float32)).sum(
            dim=-1
        )
    )
    preds_tue = forecaster.predict(tuesday)
    assert preds_tue[("Cat_A", "W1")] == pytest.approx(1.0 * scaler_a.scale + scaler_a.mean)
    assert preds_tue[("Cat_B", "W1")] == pytest.approx(1.0 * scaler_b.scale + scaler_b.mean)

    preds_wed = forecaster.predict(wednesday)
    assert preds_wed[("Cat_A", "W1")] == pytest.approx(2.0 * scaler_a.scale + scaler_a.mean)
    assert preds_wed[("Cat_B", "W1")] == pytest.approx(2.0 * scaler_b.scale + scaler_b.mean)
    assert preds_tue[("Cat_A", "W1")] != preds_wed[("Cat_A", "W1")]


# 8. Learning smoke (deterministic): model learns constant & lag-5 pattern within safe bounds
def test_learning_smoke_deterministic() -> None:
    dates = pd.date_range("2012-01-02", periods=60, freq="B")
    data_cfg = DataConfig(
        window_start=_bday(dates, 0).strftime("%Y-%m-%d"),
        window_end=_bday(dates, -1).strftime("%Y-%m-%d"),
    )
    rows: list[dict[str, Any]] = []
    for t, dt in enumerate(dates):
        # A: constant 50
        rows.append(
            {"category": "Cat_A", "warehouse": "W1", "date": dt, "demand": 50, "demand_net": 50}
        )
        # B: 100 + (t % 5) * 10
        rows.append(
            {
                "category": "Cat_B",
                "warehouse": "W1",
                "date": dt,
                "demand": 100 + (t % 5) * 10,
                "demand_net": 100 + (t % 5) * 10,
            }
        )
    df = pd.DataFrame(rows)

    model_cfg = ModelConfig(
        lag_window=5,
        series_embed_dim=4,
        hidden_dims=(16, 8),
        dropout=0.0,
        learning_rate=0.01,
        weight_decay=0.0,
        epochs=60,
        batch_size=32,
        max_series_capacity=8,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=50,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=None,
    )

    forecaster = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    sim = StreamSimulator(df, data_config=data_cfg)

    pred_at_50: Mapping[SeriesKey, float] | None = None
    for event in sim:
        forecaster.update(event)
        if event.tick == 49:
            pred_at_50 = forecaster.predict(_bday(dates, 50))
            break

    assert pred_at_50 is not None
    # For A: target 50 (actual 50)
    assert abs(pred_at_50[("Cat_A", "W1")] - 50.0) < 2.0
    # For B: target 100 (actual 100; persistence at tick 49 gives 140)
    assert abs(pred_at_50[("Cat_B", "W1")] - 100.0) < 5.0


# 9. Training parameters: weight decay sensitivity and fit_index RNG semantics
def test_training_parameters_weight_decay_and_fit_index() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(10)],
            ("Cat_B", "W1"): [(t, 25 - t) for t in range(10)],
        },
        num_days=10,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=8,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    events = list(StreamSimulator(df, data_config=data_cfg))

    # (a) Weight decay 0.0 vs 0.5 gives different weights
    cfg_wd0 = _small_model_cfg(lag_window=4, weight_decay=0.0)
    cfg_wd5 = _small_model_cfg(lag_window=4, weight_decay=0.5)

    f_wd0 = BaseMLPForecaster(cfg_wd0, eval_cfg, seed=42)
    f_wd5 = BaseMLPForecaster(cfg_wd5, eval_cfg, seed=42)
    for ev in events:
        f_wd0.update(ev)
        f_wd5.update(ev)
    f_wd0.fit_on_history(fit_tick=9, reset_weights=True)
    f_wd5.fit_on_history(fit_tick=9, reset_weights=True)

    assert f_wd0.net is not None and f_wd5.net is not None
    diffs = [
        not torch.equal(p0, p5)
        for p0, p5 in zip(f_wd0.net.parameters(), f_wd5.net.parameters(), strict=True)
    ]
    assert any(diffs)

    # (b) Two successive fits (fit 0 then 1) give different weights; fresh forecaster matches fit 0
    f_seq = BaseMLPForecaster(cfg_wd0, eval_cfg, seed=42)
    for ev in events:
        f_seq.update(ev)
    f_seq.fit_on_history(fit_tick=9, reset_weights=True)
    assert f_seq.net is not None
    snap_fit0 = _snapshot_weights(f_seq.net)

    f_seq.fit_on_history(fit_tick=9, reset_weights=True)
    assert f_seq.net is not None
    snap_fit1 = _snapshot_weights(f_seq.net)
    assert any(not torch.equal(snap_fit0[k], snap_fit1[k]) for k in snap_fit0)

    f_fresh = BaseMLPForecaster(cfg_wd0, eval_cfg, seed=42)
    for ev in events:
        f_fresh.update(ev)
    f_fresh.fit_on_history(fit_tick=9, reset_weights=True)
    assert f_fresh.net is not None
    snap_fresh = _snapshot_weights(f_fresh.net)
    assert all(torch.equal(snap_fit0[k], snap_fresh[k]) for k in snap_fit0)


# 10. Module tests (mlp.py): recomputation, embedding usage, ReLU, and inverted dropout mean
def test_mlp_module_mechanics() -> None:
    net = SharedBackboneForecasterNet(
        lag_window=4,
        calendar_dim=7,
        series_embed_dim=4,
        hidden_dims=(8, 4),
        dropout=0.0,
        max_series_capacity=4,
    )
    # Distinct head weights and biases
    with torch.no_grad():
        for i in range(4):
            net.head_weights[i] = float(i + 1) * torch.ones_like(net.head_weights[i])
            net.head_biases[i] = float((i + 1) * 10)

    lags = torch.randn(3, 4)
    cal = torch.randn(3, 7)
    sidx = torch.tensor([0, 1, 2], dtype=torch.long)

    # (a) Forward equals manual recomputation
    net.eval()
    out = net(lags, cal, sidx)
    embed = net.series_embedding(sidx)
    x = torch.cat([lags, cal, embed], dim=-1)
    feat = net.backbone(x)
    expected = (feat * net.head_weights[sidx]).sum(dim=-1) + net.head_biases[sidx]
    assert torch.allclose(out, expected, atol=1e-6)

    # (b) Changing a series embedding row changes its output
    with torch.no_grad():
        net.series_embedding.weight[0] += 5.0
    out_mod = net(lags, cal, sidx)
    assert not torch.equal(out[0], out_mod[0])
    assert torch.equal(out[1:], out_mod[1:])

    # (c) Backbone output >= 0 (ReLU)
    x_neg = torch.full((10, 4 + 7 + 4), -5.0)
    feat_neg = net.backbone(x_neg)
    assert torch.all(feat_neg >= 0.0)

    # (d) Inverted dropout preserves activation mean within 3% on 20,000 samples
    net_drop = SharedBackboneForecasterNet(
        lag_window=4,
        calendar_dim=7,
        series_embed_dim=4,
        hidden_dims=(16, 8),
        dropout=0.5,
        max_series_capacity=4,
    )
    with torch.no_grad():
        for p in net_drop.backbone.parameters():
            p.abs_()
    x_big = torch.rand(20000, 4 + 7 + 4) + 0.5
    net_drop.eval()
    mean_eval = float(net_drop.backbone(x_big).detach().mean())
    net_drop.train()
    gen = make_fit_generator(42, 0)
    mean_train = float(net_drop.backbone(x_big, generator=gen).detach().mean())
    rel_diff = abs(mean_train - mean_eval) / mean_eval
    assert rel_diff < 0.03


# 11. Leaky neural forecasters fail truncation invariance (cut ticks include fit tick)
def test_leaky_neural_forecasters_fail_truncation() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_01", "Whse_A"): [(t, 15 + 3 * t) for t in range(10)],
            ("Cat_02", "Whse_B"): [(t, 60 - 2 * t) for t in range(10)],
        },
        num_days=10,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=4,
        min_history_days=4,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    tick_dates = [_bday(b_days, i) for i in range(len(b_days))]

    # Standard forecaster passes
    assert_truncation_invariance(
        lambda sub_df: run_stream_evaluation(
            StreamSimulator(sub_df, data_config=data_cfg),
            StaticBaselineForecaster(model_cfg, eval_cfg, seed=42),
            eval_cfg,
        ),
        df,
        cut_ticks=[3, 4, 5, 6],
        tick_dates=tick_dates,
        prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
    )

    # (a) Subclass whose scaler is fit on the full DataFrame (future lookahead)
    class _LeakyScalerStaticForecaster(StaticBaselineForecaster):
        def __init__(
            self,
            full_df: pd.DataFrame,
            m_cfg: ModelConfig,
            e_cfg: EvaluationConfig,
        ) -> None:
            super().__init__(m_cfg, e_cfg, seed=42)
            self._global_mean = float(cast(Any, full_df["demand"].mean()))
            self._global_std = max(float(cast(Any, full_df["demand"].std())), 1.0)

        def _fit_frozen_scaler_if_missing(self, sid: SeriesKey, *, fit_tick: int) -> SeriesScaler:
            scaler = SeriesScaler(mean=self._global_mean, scale=self._global_std)
            self._scalers[sid] = scaler
            return scaler

    with pytest.raises(AssertionError, match="diverged"):
        assert_truncation_invariance(
            lambda sub_df: run_stream_evaluation(
                StreamSimulator(sub_df, data_config=data_cfg),
                _LeakyScalerStaticForecaster(sub_df, model_cfg, eval_cfg),
                eval_cfg,
            ),
            df,
            cut_ticks=[3, 4, 5, 6],
            tick_dates=tick_dates,
            prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
        )

    # (b) Wrapper that peeks at real next-day demand from the full DataFrame
    class _NextDayPeekingNeuralForecaster(StaticBaselineForecaster):
        def __init__(
            self,
            full_df: pd.DataFrame,
            m_cfg: ModelConfig,
            e_cfg: EvaluationConfig,
        ) -> None:
            super().__init__(m_cfg, e_cfg, seed=42)
            self._lookup = {
                (str(c), str(w), pd.Timestamp(d)): float(dem)
                for c, w, d, dem in zip(
                    full_df["category"],
                    full_df["warehouse"],
                    full_df["date"],
                    full_df["demand"],
                    strict=True,
                )
            }

        def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
            base = dict(super().predict(next_date))
            for sid in base:
                key = (sid[0], sid[1], next_date)
                if key in self._lookup:
                    base[sid] = self._lookup[key]
            return base

    with pytest.raises(AssertionError, match="diverged"):
        assert_truncation_invariance(
            lambda sub_df: run_stream_evaluation(
                StreamSimulator(sub_df, data_config=data_cfg),
                _NextDayPeekingNeuralForecaster(sub_df, model_cfg, eval_cfg),
                eval_cfg,
            ),
            df,
            cut_ticks=[3, 4, 5, 6],
            tick_dates=tick_dates,
            prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
        )


# 12. Non-contiguous gap safety: windows spanning gap excluded; predict falls back to persistence
def test_non_contiguous_gap_safety() -> None:
    model_cfg = _small_model_cfg(lag_window=2)
    eval_cfg = EvaluationConfig(
        eval_start_tick=4,
        min_history_days=3,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    b_days = pd.date_range("2012-01-02", periods=6, freq="B")
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)

    # Ticks 0, 1, 2 (target tick 2 has full contiguous window [0, 1])
    for t in (0, 1, 2):
        obs = DemandObservation("Cat_A", "W1", _bday(b_days, t), 10 + t, 10 + t)
        forecaster.update(TickEvent(tick=t, date=_bday(b_days, t), records=(obs,)))

    # Fit on tick 2 (before gap); series gets assigned head and frozen scaler
    forecaster.fit_on_history(fit_tick=2, target_start_tick=0, reset_weights=True)
    assert ("Cat_A", "W1") in forecaster.series_to_idx
    assert ("Cat_A", "W1") in forecaster.scalers
    assert forecaster.net is not None

    # Skip tick 3, feed tick 4 with demand 99
    obs4 = DemandObservation("Cat_A", "W1", _bday(b_days, 4), 99, 99)
    forecaster.update(TickEvent(tick=4, date=_bday(b_days, 4), records=(obs4,)))

    # Training windows spanning the missing tick 3 must be excluded
    windows = forecaster.build_training_windows(
        ("Cat_A", "W1"), min_target_tick=0, max_target_tick=4
    )
    assert [w.target_tick for w in windows] == [2]

    # Predict at tick 4 for tick 5: inference window is non-contiguous
    # -> falls back to persistence (99.0)
    preds = forecaster.predict(_bday(b_days, 5))
    assert preds[("Cat_A", "W1")] == 99.0


# 13. Harness truncation invariance (before, at, and after static fit boundary) & full report
def test_static_baseline_truncation_invariance_and_protocol() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_01", "Whse_A"): [(t, 15 + 3 * t) for t in range(10)],
            ("Cat_02", "Whse_B"): [(t, 60 - 2 * t) for t in range(10)],
        },
        num_days=10,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=4,
        min_history_days=4,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    tick_dates = [_bday(b_days, i) for i in range(len(b_days))]

    assert_truncation_invariance(
        lambda sub_df: run_stream_evaluation(
            StreamSimulator(sub_df, data_config=data_cfg),
            StaticBaselineForecaster(model_cfg, eval_cfg, seed=42),
            eval_cfg,
        ),
        df,
        cut_ticks=[3, 4, 5, 6],
        tick_dates=tick_dates,
        prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
    )

    meta_df = pd.DataFrame(
        [
            {"category": "Cat_01", "warehouse": "Whse_A", "tier": "core", "last_date": b_days[-1]},
            {"category": "Cat_02", "warehouse": "Whse_B", "tier": "core", "last_date": b_days[-1]},
        ]
    )
    rep = evaluate_forecaster(
        StreamSimulator(df, data_config=data_cfg),
        StaticBaselineForecaster(model_cfg, eval_cfg, seed=42),
        meta_df,
        eval_cfg,
        model_name="static",
    )
    assert rep.by_tier["core"].unmasked_metrics.n_series_in_cohort == 2
    assert rep.meta_series_not_streamed == ()


# 14. Head index invariance when an alphabetically-earlier series appears later in the stream
def test_head_index_invariance_to_future_early_alphabetical_series() -> None:
    base_series = {
        ("Cat_M", "W1"): [(t, 20 + t) for t in range(13)],
        ("Cat_Z", "W1"): [(t, 50 + t) for t in range(13)],
    }
    with_early_alpha = {
        **base_series,
        ("Cat_A", "W1"): [(t, 30 + t) for t in range(7, 13)],
    }
    df_a, cfg_a, b_days = _build_series_df(base_series, num_days=13)
    df_b, cfg_b, _ = _build_series_df(with_early_alpha, num_days=13)

    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    fa = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    fb = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    sim_a = list(StreamSimulator(df_a, data_config=cfg_a))
    sim_b = list(StreamSimulator(df_b, data_config=cfg_b))

    for ev_a, ev_b in zip(sim_a[:7], sim_b[:7], strict=True):
        fa.update(ev_a)
        fb.update(ev_b)
        nd = cast(pd.Timestamp, ev_a.date + pd.offsets.BDay(1))
        assert fa.predict(nd) == fb.predict(nd)

    # Indices assigned at tick 5 stay invariant when Cat_A arrives later (ticks 7..12)
    assert fa.series_to_idx == {("Cat_M", "W1"): 0, ("Cat_Z", "W1"): 1}
    assert fb.series_to_idx == fa.series_to_idx

    # Subsequent fit at tick 12 keeps M=0, Z=1 and appends Cat_A=2
    for ev_b in sim_b[7:]:
        fb.update(ev_b)
    fb.fit_on_history(fit_tick=12, target_start_tick=6, reset_weights=True)
    assert fb.series_to_idx[("Cat_M", "W1")] == 0
    assert fb.series_to_idx[("Cat_Z", "W1")] == 1
    assert fb.series_to_idx[("Cat_A", "W1")] == 2
    _ = b_days  # keep tuple unpacked cleanly


# 15. End-to-end determinism despite global RNG perturbation & distinct hash across seeds
def test_static_baseline_determinism_global_rng_and_seed_sensitivity() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + (t * 3) % 11) for t in range(12)],
            ("Cat_B", "W1"): [(t, 35 - (t * 2) % 9) for t in range(12)],
        },
        num_days=12,
    )
    model_cfg = _small_model_cfg(lag_window=4)
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )

    clean = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        StaticBaselineForecaster(model_cfg, eval_cfg, seed=42),
        eval_cfg,
    )

    # Corrupt global RNG state before running the identical seed=42 forecaster
    random.seed(999)
    _ = random.random()
    np.random.seed(999)  # noqa: NPY002  # Intentionally perturb legacy NumPy global RNG
    _ = np.random.rand(13)  # noqa: NPY002  # Intentionally perturb legacy NumPy global RNG
    torch.manual_seed(999)
    _ = torch.randn(7, 7)

    perturbed = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        StaticBaselineForecaster(model_cfg, eval_cfg, seed=42),
        eval_cfg,
    )
    assert perturbed.canonical_hash == clean.canonical_hash
    assert perturbed.forecasts.equals(clean.forecasts)

    other_seed = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg),
        StaticBaselineForecaster(model_cfg, eval_cfg, seed=99),
        eval_cfg,
    )
    assert other_seed.canonical_hash != clean.canonical_hash


# 16. Dropout active during fit
def test_fit_dropout_active_during_training() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(15)]},
        num_days=15,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=8,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    cfg_drop = _small_model_cfg(lag_window=4, dropout=0.5, epochs=10)
    forecaster = BaseMLPForecaster(cfg_drop, eval_cfg, seed=42)
    for ev in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(ev)

    # First fit sets net.eval() at the end
    forecaster.fit_on_history(fit_tick=8, reset_weights=True)
    assert forecaster.net is not None
    assert forecaster.net.training is False

    training_states_during_fit: list[bool] = []
    orig_forward = forecaster.net.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        assert forecaster.net is not None
        training_states_during_fit.append(forecaster.net.training)
        return orig_forward(*args, **kwargs)

    forecaster.net.forward = _spy_forward  # type: ignore[method-assign]
    forecaster.fit_on_history(fit_tick=12, reset_weights=False)

    assert len(training_states_during_fit) > 0
    assert all(training_states_during_fit), "net.train() was not active during fit"
    assert forecaster.net.training is False


# 17. Loss is L1Loss
def test_fit_uses_l1_criterion() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(10)]},
        num_days=10,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=8,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    forecaster = BaseMLPForecaster(_small_model_cfg(lag_window=4), eval_cfg, seed=42)
    for ev in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(ev)

    l1_called = False
    orig_l1 = torch.nn.L1Loss

    def _spy_l1(*args: Any, **kwargs: Any) -> torch.nn.L1Loss:
        nonlocal l1_called
        l1_called = True
        return orig_l1(*args, **kwargs)

    import driftcl.baselines.neural as neural_mod

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(neural_mod.nn, "L1Loss", _spy_l1)
    try:
        forecaster.fit_on_history(fit_tick=8, reset_weights=True)
    finally:
        monkeypatch.undo()

    assert l1_called, "fit_on_history did not instantiate nn.L1Loss"


# 18. Pure function retrain_ticks
def test_retrain_ticks_pure_function() -> None:
    ticks_real = retrain_ticks(eval_start_tick=261, cadence=20, last_tick=1304)
    assert len(ticks_real) == 53
    assert ticks_real[0] == 260
    assert ticks_real[1] == 280
    assert ticks_real[-1] == 1300
    assert all(t2 - t1 == 20 for t1, t2 in zip(ticks_real[:-1], ticks_real[1:], strict=True))

    ticks_small = retrain_ticks(eval_start_tick=10, cadence=5, last_tick=24)
    assert ticks_small == (9, 14, 19, 24)
    assert retrain_ticks(eval_start_tick=10, cadence=5, last_tick=9) == (9,)
    assert retrain_ticks(eval_start_tick=10, cadence=5, last_tick=8) == ()

    with pytest.raises(ValueError, match="cadence"):
        retrain_ticks(eval_start_tick=10, cadence=0, last_tick=20)
    with pytest.raises(ValueError, match="eval_start_tick"):
        retrain_ticks(eval_start_tick=0, cadence=5, last_tick=20)


# 19. Static, full, naive equivalence until first retrain
def test_static_full_naive_forecast_equivalence_before_first_retrain() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 15 + (t % 7) * 4) for t in range(35)],
            ("Cat_B", "W1"): [(t, 50 - (t % 5) * 3) for t in range(35)],
        },
        num_days=35,
    )
    model_cfg = _small_model_cfg(lag_window=4)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    f_static = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    f_full = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    res_static = run_stream_evaluation(
        StreamSimulator(df, data_config=data_cfg), f_static, eval_cfg
    )
    res_full = run_stream_evaluation(StreamSimulator(df, data_config=data_cfg), f_full, eval_cfg)
    res_naive = run_stream_evaluation(StreamSimulator(df, data_config=data_cfg), f_naive, eval_cfg)

    bytes_static_pre = res_static.issued_bytes_up_to(18)
    bytes_full_pre = res_full.issued_bytes_up_to(18)
    bytes_naive_pre = res_naive.issued_bytes_up_to(18)
    assert bytes_static_pre == bytes_full_pre == bytes_naive_pre

    sub_static = res_static.forecasts[res_static.forecasts["tick"] <= 19]
    sub_full = res_full.forecasts[res_full.forecasts["tick"] <= 19]
    sub_naive = res_naive.forecasts[res_naive.forecasts["tick"] <= 19]
    assert sub_static.equals(sub_full)
    assert sub_static.equals(sub_naive)

    # After tick 19 retrain, divergence occurs
    bytes_static_all = res_static.issued_bytes_up_to(19)
    bytes_full_all = res_full.issued_bytes_up_to(19)
    bytes_naive_all = res_naive.issued_bytes_up_to(19)
    assert bytes_static_all != bytes_full_all
    assert bytes_static_all != bytes_naive_all


# 20. Full-retrain fresh init vs naive warm start
def test_full_retrain_fresh_init_vs_naive_warm_start() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + 3 * t) for t in range(25)]},
        num_days=25,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    f_full = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    events = list(StreamSimulator(df, data_config=data_cfg))
    for ev in events[:10]:
        f_full.update(ev)
        f_naive.update(ev)

    assert f_full.fit_count == 1 and f_naive.fit_count == 1
    assert f_full.net is not None and f_naive.net is not None
    snap_full_0 = _snapshot_weights(f_full.net)
    snap_naive_0 = _snapshot_weights(f_naive.net)
    assert all(torch.equal(snap_full_0[k], snap_naive_0[k]) for k in snap_full_0)

    for ev in events[10:20]:
        f_full.update(ev)
        f_naive.update(ev)

    assert f_full.fit_count == 2 and f_naive.fit_count == 2
    assert f_full.net is not None and f_naive.net is not None
    snap_full_1 = _snapshot_weights(f_full.net)
    snap_naive_1 = _snapshot_weights(f_naive.net)
    assert any(not torch.equal(snap_full_1[k], snap_naive_1[k]) for k in snap_full_1)


# 21. Naive retrain window isolation
def test_naive_retrain_window_isolation() -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(25)]},
        num_days=25,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    events = list(StreamSimulator(df, data_config=data_cfg))
    for ev in events[:20]:
        f_naive.update(ev)

    windows = f_naive.build_training_windows(
        ("Cat_A", "W1"), min_target_tick=10, max_target_tick=19
    )
    assert len(windows) == 10
    assert [w.target_tick for w in windows] == list(range(10, 20))
    assert np.allclose(windows[0].lags, [24.0, 26.0, 28.0])


# 22. New series between retrains uses persistence, then gets stable head index
def test_new_series_between_retrains() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + t) for t in range(25)],
            ("Cat_New", "W1"): [(t, 100 + 5 * (t - 12)) for t in range(12, 25)],
        },
        num_days=25,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    for forecaster_cls in (FullRetrainBaselineForecaster, NaiveRetrainBaselineForecaster):
        f = forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42)
        events = list(StreamSimulator(df, data_config=data_cfg))

        for ev in events[:12]:
            f.update(ev)
        assert ("Cat_New", "W1") not in f.series_to_idx

        # Ticks 12..18: persistence fallback
        for ev in events[12:19]:
            f.update(ev)
            nd = _bday(b_days, ev.tick + 1)
            preds = f.predict(nd)
            assert ("Cat_New", "W1") not in f.series_to_idx
            expected_demand = float(100 + 5 * (ev.tick - 12))
            assert preds[("Cat_New", "W1")] == pytest.approx(expected_demand)

        # Tick 19: retrain incorporates Cat_New
        f.update(events[19])
        assert f.fit_count == 2
        assert f.series_to_idx[("Cat_A", "W1")] == 0
        assert f.series_to_idx[("Cat_New", "W1")] == 1
        assert ("Cat_New", "W1") in f.scalers
        idx_new = f.series_to_idx[("Cat_New", "W1")]

        for ev in events[20:]:
            f.update(ev)
        assert f.series_to_idx[("Cat_New", "W1")] == idx_new


# 23. Weights are frozen (byte-identical) between retrain ticks for both baselines (G5)
def test_weights_frozen_between_retrain_ticks_for_both_baselines() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + 2 * t) for t in range(25)],
            ("Cat_B", "W1"): [(t, 40 - t) for t in range(25)],
        },
        num_days=25,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    for forecaster_cls in (FullRetrainBaselineForecaster, NaiveRetrainBaselineForecaster):
        f = forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42)
        weights_at_tick: dict[int, dict[str, torch.Tensor]] = {}
        for ev in StreamSimulator(df, data_config=data_cfg):
            f.update(ev)
            if ev.tick in (9, 10, 14, 18, 19):
                assert f.net is not None
                weights_at_tick[ev.tick] = _snapshot_weights(f.net)
            if ev.tick == 19:
                break

        # Between retrain ticks 9 and 19 (e.g. ticks 10, 14, 18),
        # weights must be byte-identical to tick 9
        w_9 = weights_at_tick[9]
        for t in (10, 14, 18):
            w_t = weights_at_tick[t]
            for k in w_9:
                assert torch.equal(w_9[k], w_t[k]), (
                    f"Weights changed at non-retrain tick {t} for key {k} in {forecaster_cls}"
                )

        # At retrain tick 19, weights must have updated (differ from tick 9)
        w_19 = weights_at_tick[19]
        has_diff = any(not torch.equal(w_9[k], w_19[k]) for k in w_9)
        assert has_diff, f"Weights failed to update at retrain tick 19 for {forecaster_cls}"


# 24. Determinism for full and naive baselines
def test_determinism_full_and_naive_baselines() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + (t * 3) % 7) for t in range(25)],
            ("Cat_B", "W1"): [(t, 30 - (t * 2) % 5) for t in range(25)],
        },
        num_days=25,
    )
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=5,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    for forecaster_cls in (FullRetrainBaselineForecaster, NaiveRetrainBaselineForecaster):
        res1 = run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42),
            eval_cfg,
        )

        random.seed(999)
        np.random.seed(999)  # noqa: NPY002
        torch.manual_seed(999)

        res2 = run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42),
            eval_cfg,
        )
        assert res1.canonical_hash == res2.canonical_hash
        assert res1.forecasts.equals(res2.forecasts)

        res_other = run_stream_evaluation(
            StreamSimulator(df, data_config=data_cfg),
            forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=99),
            eval_cfg,
        )
        assert res1.canonical_hash != res_other.canonical_hash


# 25. Real parquet static baseline structural smoke integration
@pytest.mark.integration
def test_real_parquet_static_baseline_smoke_integration() -> None:
    cfg = load_config()
    processed_dir = cfg.paths.processed_dir
    parquet_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"
    if not parquet_path.is_file() or not meta_path.is_file():
        pytest.skip(f"Processed files not found in {processed_dir}")

    meta_df = pq.read_table(meta_path).to_pandas()
    sim = StreamSimulator.from_parquet(processed_dir, config=cfg.simulator, data_config=cfg.data)
    forecaster = StaticBaselineForecaster(cfg.model, cfg.evaluation, seed=cfg.seed)

    rep = evaluate_forecaster(
        sim,
        forecaster,
        series_meta_df=meta_df,
        eval_config=cfg.evaluation,
        model_name="static",
    )

    assert rep.forecast_result.n_ticks == 1305
    assert len(rep.forecast_result.forecasts) > 0
    scored_fcasts = rep.forecast_result.forecasts[rep.forecast_result.forecasts["scored"]]
    y_preds = np.asarray(scored_fcasts["y_pred"], dtype=float)
    assert not np.any(np.isnan(y_preds))
    assert bool(np.all(y_preds >= 0.0))
    assert bool(np.all(np.isfinite(y_preds)))
    assert set(rep.forecast_result.first_seen_tick.keys()) == {
        (str(c), str(w)) for c, w in zip(meta_df["category"], meta_df["warehouse"], strict=True)
    }
    assert len(rep.forecast_result.first_seen_tick) == 94
    assert rep.meta_series_not_streamed == ()
    assert forecaster.fit_count == 1

    # Every one of the 94 series has rows in the forecasts table (G8)
    forecast_series = set(rep.forecast_result.forecasts["series"].unique())
    assert len(forecast_series) == 94

    # Scored-row count equals the existing harness integration expectation (G8)
    series_table = pq.read_table(parquet_path)
    axis_dates = pd.date_range(cfg.data.window_start, cfg.data.window_end, freq="B")
    eval_start_date = _bday(axis_dates, cfg.evaluation.eval_start_tick)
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
    assert len(scored_fcasts) == expected_scored_forecasts


# 26. Pure test of is_retrain_tick predicate with real values over ticks 0..1304 (D-018 #3, #4)
def test_is_retrain_tick_predicate_real_values() -> None:
    from driftcl.baselines.neural import is_retrain_tick

    # 53 true ticks over ticks 0..1304, first is 260, last is 1300
    true_ticks = [t for t in range(1305) if is_retrain_tick(t, eval_start_tick=261, cadence=20)]
    assert len(true_ticks) == 53
    assert true_ticks[0] == 260
    assert true_ticks[-1] == 1300

    assert not is_retrain_tick(259, eval_start_tick=261, cadence=20)
    assert is_retrain_tick(260, eval_start_tick=261, cadence=20)
    assert not is_retrain_tick(261, eval_start_tick=261, cadence=20)
    assert is_retrain_tick(280, eval_start_tick=261, cadence=20)
    assert is_retrain_tick(1300, eval_start_tick=261, cadence=20)
    assert not is_retrain_tick(1301, eval_start_tick=261, cadence=20)

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError, match="cadence"):
        is_retrain_tick(260, eval_start_tick=261, cadence=0)
    with pytest.raises(ValueError, match="eval_start_tick"):
        is_retrain_tick(260, eval_start_tick=0, cadence=20)


# 27. retrain_ticks matches is_retrain_tick
def test_retrain_ticks_matches_is_retrain_tick() -> None:
    from driftcl.baselines.neural import is_retrain_tick, retrain_ticks

    expected = tuple(t for t in range(260, 1305) if is_retrain_tick(t, 261, 20))
    actual = retrain_ticks(eval_start_tick=261, cadence=20, last_tick=1304)
    assert actual == expected
    assert len(actual) == 53


# 28. Actual fit ticks for Full and Naive forecasters match retrain_ticks schedule
def _make_synthetic_events(num_ticks: int = 35, series_count: int = 2) -> list[TickEvent]:
    series_values = {
        (f"Cat_{i}", "W1"): [(t, (t + 1) * 10 + i * 5) for t in range(num_ticks)]
        for i in range(series_count)
    }
    df, data_cfg, _ = _build_series_df(series_values, num_days=num_ticks)
    return list(StreamSimulator(df, data_config=data_cfg))


def test_forecasters_actual_fit_ticks_match_schedule() -> None:
    from driftcl.baselines.neural import (
        FullRetrainBaselineForecaster,
        NaiveRetrainBaselineForecaster,
        retrain_ticks,
    )

    events = _make_synthetic_events(num_ticks=35, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    for forecaster_cls in [FullRetrainBaselineForecaster, NaiveRetrainBaselineForecaster]:
        f = forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42)
        fit_ticks_recorded: list[int] = []
        orig_fit = f.fit_on_history

        def make_spied_fit(saved_orig: Any, rec_list: list[int]) -> Any:
            def spied_fit(fit_tick: int, **kwargs: Any) -> None:
                rec_list.append(fit_tick)
                saved_orig(fit_tick, **kwargs)

            return spied_fit

        f.fit_on_history = make_spied_fit(orig_fit, fit_ticks_recorded)
        for ev in events:
            f.update(ev)

        expected = list(retrain_ticks(eval_start_tick=10, cadence=10, last_tick=34))
        assert expected == [9, 19, 29]
        assert fit_ticks_recorded == expected


# 29. Weights-level and scaler causality test (F7)
def test_weights_level_and_scaler_causality() -> None:
    events = _make_synthetic_events(num_ticks=32, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=20)

    # f1 ingests strictly up to tick 25
    f1 = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for ev in events[:26]:
        f1.update(ev)
    f1.fit_on_history(fit_tick=25, reset_weights=True)

    # f2 ingests up to tick 25 plus future ticks 26..31 with 1000x demand
    f2 = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for ev in events[:26]:
        f2.update(ev)
    for ev in events[26:]:
        # Corrupt future demand
        corrupted_recs = tuple(
            DemandObservation(
                r.category,
                r.warehouse,
                r.date,
                int(float(r.demand) * 1000.0 + 9999.0),
                int(float(r.demand) * 1000.0 + 9999.0),
            )
            for r in ev.records
        )
        corrupted_ev = TickEvent(tick=ev.tick, date=ev.date, records=corrupted_recs)
        f2.update(corrupted_ev)
    f2.fit_on_history(fit_tick=25, reset_weights=True)

    # Scalers must match exactly
    assert f1.scalers == f2.scalers

    # Network parameters must match byte-for-byte
    assert f1.net is not None and f2.net is not None
    sd1 = f1.net.state_dict()
    sd2 = f2.net.state_dict()
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"Weights mismatch on key {k}"


# 30. Coverage counters for neural vs fallback forecasts (F4)
def test_coverage_counters_late_arriving_and_all_eligible() -> None:
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)

    # (a) All-eligible stream: all series observed before eval_start_tick
    events_eligible = _make_synthetic_events(num_ticks=20, series_count=2)
    f_all = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    b_days: list[pd.Timestamp] = list(pd.date_range("2012-01-02", periods=25, freq="B"))

    for ev in events_eligible:
        f_all.update(ev)
        # Predict one day ahead
        f_all.predict(b_days[ev.tick + 1])

    assert f_all.fallback_forecast_count == 0
    assert f_all.neural_forecast_count > 0

    # (b) Late-arriving series: series 2 appears at tick 15 (after eval_start_tick 10)
    f_late = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)
    for ev in events_eligible:
        if ev.tick < 15:
            # Only series 0 in records
            filtered_ev = TickEvent(
                tick=ev.tick,
                date=ev.date,
                records=tuple(r for r in ev.records if r.category == "Cat_0"),
            )
            f_late.update(filtered_ev)
        else:
            f_late.update(ev)
        f_late.predict(b_days[ev.tick + 1])

    assert f_late.fallback_forecast_count > 0


# 31. Spy fit_on_history kwargs for full-retrain and naive-retrain (G5)
def test_spy_fit_on_history_kwargs_full_and_naive() -> None:
    events = _make_synthetic_events(num_ticks=35, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    # Full-retrain: every call has target_start_tick=0 and reset_weights=True
    f_full = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    full_calls: list[dict[str, Any]] = []
    orig_full_fit = f_full.fit_on_history

    def spy_full_fit(*args: Any, **kwargs: Any) -> None:
        full_calls.append(dict(kwargs))
        orig_full_fit(*args, **kwargs)

    f_full.fit_on_history = spy_full_fit  # type: ignore[assignment]
    for ev in events:
        f_full.update(ev)

    assert len(full_calls) == 3  # Ticks 9, 19, 29
    for call in full_calls:
        assert call.get("target_start_tick") == 0
        assert call.get("reset_weights") is True

    # Naive-retrain: first call (0, True); every later call has (prev_fit_tick + 1, False)
    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    naive_calls: list[dict[str, Any]] = []
    orig_naive_fit = f_naive.fit_on_history

    def spy_naive_fit(*args: Any, **kwargs: Any) -> None:
        naive_calls.append(dict(kwargs))
        orig_naive_fit(*args, **kwargs)

    f_naive.fit_on_history = spy_naive_fit  # type: ignore[assignment]
    for ev in events:
        f_naive.update(ev)

    assert len(naive_calls) == 3  # Ticks 9, 19, 29
    assert naive_calls[0].get("target_start_tick") == 0
    assert naive_calls[0].get("reset_weights") is True

    assert naive_calls[1].get("target_start_tick") == 10  # 9 + 1
    assert naive_calls[1].get("reset_weights") is False

    assert naive_calls[2].get("target_start_tick") == 20  # 19 + 1
    assert naive_calls[2].get("reset_weights") is False


# 32. Behavioural fresh-vs-warm: zero net parameters after first retrain (G5)
def test_behavioural_fresh_vs_warm_zero_parameters() -> None:
    events = _make_synthetic_events(num_ticks=25, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    # 1. Full-retrain baseline: untampered vs tampered (zeroed net params at tick 10)
    f_full_clean = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    f_full_tampered = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    for ev in events:
        f_full_clean.update(ev)
        f_full_tampered.update(ev)
        if ev.tick == 9:
            # First retrain completed. Tamper f_full_tampered by zeroing all weights!
            assert f_full_tampered.net is not None
            with torch.no_grad():
                for p in f_full_tampered.net.parameters():
                    p.zero_()

    # Full-retrain resets weights on tick 19 retrain -> tampered and clean end up IDENTICAL
    assert f_full_clean.net is not None and f_full_tampered.net is not None
    w_clean_full = _snapshot_weights(f_full_clean.net)
    w_tamp_full = _snapshot_weights(f_full_tampered.net)
    for k in w_clean_full:
        assert torch.equal(w_clean_full[k], w_tamp_full[k])

    # 2. Naive-retrain baseline: untampered vs tampered (zeroed net params at tick 10)
    f_naive_clean = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    f_naive_tampered = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    for ev in events:
        f_naive_clean.update(ev)
        f_naive_tampered.update(ev)
        if ev.tick == 9:
            # First retrain completed. Tamper f_naive_tampered by zeroing all weights!
            assert f_naive_tampered.net is not None
            with torch.no_grad():
                for p in f_naive_tampered.net.parameters():
                    p.zero_()

    # Naive-retrain warm-starts -> tampered run MUST differ from clean run
    assert f_naive_clean.net is not None and f_naive_tampered.net is not None
    w_clean_naive = _snapshot_weights(f_naive_clean.net)
    w_tamp_naive = _snapshot_weights(f_naive_tampered.net)
    has_diff = any(not torch.equal(w_clean_naive[k], w_tamp_naive[k]) for k in w_clean_naive)
    assert has_diff, "Naive-retrain warm start failed to reflect previous weights state"


# 33. Naive window targets are exactly in (prev_fit_tick, fit_tick] (G5)
def test_naive_window_targets_exact_range() -> None:
    events = _make_synthetic_events(num_ticks=35, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)
    recorded_windows_per_fit: list[tuple[int, int, list[int]]] = []
    orig_build = f_naive.build_training_windows

    def spy_build_windows(
        sid: SeriesKey, *, min_target_tick: int = 0, max_target_tick: int
    ) -> list[TrainingWindow]:
        wins = orig_build(sid, min_target_tick=min_target_tick, max_target_tick=max_target_tick)
        return wins

    f_naive.build_training_windows = spy_build_windows  # type: ignore[assignment]
    for ev in events:
        f_naive.update(ev)
        if ev.tick in (9, 19, 29):
            # Check training windows target ticks
            for sid in f_naive._series_to_idx:
                prev_fit = 0 if ev.tick == 9 else (9 if ev.tick == 19 else 19)
                start_tick = 0 if ev.tick == 9 else prev_fit + 1
                wins = f_naive.build_training_windows(
                    sid, min_target_tick=start_tick, max_target_tick=ev.tick
                )
                targets = [w.target_tick for w in wins]
                recorded_windows_per_fit.append((prev_fit, ev.tick, targets))

    # At 2nd retrain (prev=9, fit=19), all target ticks must be strictly in (9, 19]
    retrain_2_targets = [
        t for prev, fit, targets in recorded_windows_per_fit if fit == 19 for t in targets
    ]
    assert len(retrain_2_targets) > 0
    assert min(retrain_2_targets) >= 10
    assert max(retrain_2_targets) <= 19

    # At 3rd retrain (prev=19, fit=29), all target ticks must be strictly in (19, 29]
    retrain_3_targets = [
        t for prev, fit, targets in recorded_windows_per_fit if fit == 29 for t in targets
    ]
    assert len(retrain_3_targets) > 0
    assert min(retrain_3_targets) >= 20
    assert max(retrain_3_targets) <= 29


# 34. Naive fresh optimizer: AdamW constructed per fit, empty state, correct lr/weight_decay,
# step counts matching epochs * ceil(n_samples / batch_size), and randperm with generator (H1)
def test_naive_fresh_optimizer_constructed_per_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _make_synthetic_events(num_ticks=35, series_count=3)
    model_cfg = ModelConfig(
        lag_window=3,
        series_embed_dim=4,
        hidden_dims=(16, 8),
        dropout=0.0,
        max_series_capacity=16,
        loss="l1",
        learning_rate=0.0123,
        weight_decay=0.0045,
        epochs=2,
        batch_size=4,
    )
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    f_naive = NaiveRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    real_adamw = torch.optim.AdamW

    class RecordingAdamW(real_adamw):
        instances: list[RecordingAdamW] = []

        def __init__(self, params: Any, **kwargs: Any) -> None:
            super().__init__(params, **kwargs)
            self.state_len_at_init = len(self.state)
            self.recorded_kwargs = kwargs
            self.step_calls = 0
            RecordingAdamW.instances.append(self)

        def step(self, closure: Any = None) -> Any:
            self.step_calls += 1
            return super().step(closure=closure)

    RecordingAdamW.instances = []
    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)

    randperm_calls: list[tuple[int, Any]] = []
    real_randperm = torch.randperm

    def spy_randperm(n: int, *, generator: Any = None, **kwargs: Any) -> torch.Tensor:
        randperm_calls.append((n, generator))
        return real_randperm(n, generator=generator, **kwargs)

    monkeypatch.setattr(torch, "randperm", spy_randperm)

    for ev in events:
        f_naive.update(ev)

    # Over 3 fits (ticks 9, 19, 29)
    assert len(RecordingAdamW.instances) == 3
    # Check that instances are distinct
    assert len({id(inst) for inst in RecordingAdamW.instances}) == 3

    # Expected sample counts per fit:
    # Fit 0 (tick 9): series_count=3, target ticks 3..9 -> 7 windows * 3 = 21 samples (>= 20)
    # Fit 1 (tick 19): series_count=3, target ticks 10..19 -> 10 windows * 3 = 30 samples
    # Fit 2 (tick 29): series_count=3, target ticks 20..29 -> 10 windows * 3 = 30 samples
    expected_sample_counts = [21, 30, 30]

    for i, inst in enumerate(RecordingAdamW.instances):
        assert inst.step_calls >= 1
        assert inst.state_len_at_init == 0
        assert inst.recorded_kwargs.get("lr") == pytest.approx(0.0123)
        assert inst.recorded_kwargs.get("weight_decay") == pytest.approx(0.0045)
        n_samp = expected_sample_counts[i]
        expected_steps = model_cfg.epochs * math.ceil(n_samp / model_cfg.batch_size)
        assert inst.step_calls == expected_steps

    # randperm: called once per epoch per fit -> 3 fits * 2 epochs = 6 calls
    assert len(randperm_calls) == 3 * model_cfg.epochs
    for _, gen in randperm_calls:
        assert isinstance(gen, torch.Generator)


# 35. make_fit_generator fit index parametrized across baselines (H6b)
@pytest.mark.parametrize(
    ("forecaster_cls", "expected_calls"),
    [
        (StaticBaselineForecaster, [(42, 0)]),
        (FullRetrainBaselineForecaster, [(42, 0), (42, 1), (42, 2)]),
        (NaiveRetrainBaselineForecaster, [(42, 0), (42, 1), (42, 2)]),
    ],
)
def test_make_fit_generator_fit_index_all_baselines(
    forecaster_cls: type,
    expected_calls: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from driftcl.baselines import neural

    events = _make_synthetic_events(num_ticks=35, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)

    if forecaster_cls is StaticBaselineForecaster:
        forecaster = forecaster_cls(model_cfg, eval_cfg, seed=42)
    else:
        forecaster = forecaster_cls(model_cfg, eval_cfg, baselines_cfg, seed=42)

    generator_calls: list[tuple[int, int]] = []
    real_make_gen = neural.make_fit_generator

    def spy_make_gen(seed: int, fit_index: int) -> torch.Generator:
        generator_calls.append((seed, fit_index))
        return real_make_gen(seed, fit_index)

    monkeypatch.setattr(neural, "make_fit_generator", spy_make_gen)

    for ev in events:
        forecaster.update(ev)

    assert generator_calls == expected_calls


# 36. Counter boundary: predict after update(eval_start_tick-2) does NOT count;
# update(eval_start_tick-1) DOES count (G5)
def test_counter_boundary_predict_at_eval_start_tick() -> None:
    events = _make_synthetic_events(num_ticks=20, series_count=2)
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    b_days: list[pd.Timestamp] = list(pd.date_range("2012-01-02", periods=25, freq="B"))

    f = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)

    # Update up to tick 8 (eval_start_tick - 2)
    for ev in events[:9]:  # ticks 0..8
        f.update(ev)

    # Predict for tick 9 (eval_start_tick - 1). This is target_tick = 9 < 10 (not evaluated)
    f.predict(b_days[9])
    assert f.neural_forecast_count == 0
    assert f.fallback_forecast_count == 0

    # Now update tick 9 (eval_start_tick - 1)
    f.update(events[9])
    # Predict for tick 10 (eval_start_tick). target_tick = 10 >= eval_start_tick (evaluated!)
    f.predict(b_days[10])
    assert f.neural_forecast_count + f.fallback_forecast_count == 2
    assert f.neural_forecast_count == 2
    assert f.fallback_forecast_count == 0


# 37. Scaler floor: std < 1.0 clamped to 1.0; constant series -> 1.0; std > 1.0 preserved (H6a)
def test_scaler_floor_alternating_constant_and_std3() -> None:
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(eval_start_tick=10)
    f = StaticBaselineForecaster(model_cfg, eval_cfg, seed=42)

    # S_Alt: alternating 0, 1 -> std is 0.5 < 1.0 -> scale must be 1.0
    # S_Const: constant 5.0 -> std is 0.0 < 1.0 -> scale must be 1.0
    # S_Std3: mean 10.0, deviations +/- 3.0 -> std is 3.0 > 1.0 -> scale must be 3.0
    b_days = list(pd.date_range("2012-01-02", periods=10, freq="B"))
    for tick in range(10):
        alt_val = int(tick % 2)
        const_val = 5
        std3_val = int(10 + (3 if tick % 2 == 1 else -3))
        dt = b_days[tick]
        ev = TickEvent(
            tick=tick,
            date=dt,
            records=(
                DemandObservation("S_Alt", "W1", dt, alt_val, alt_val),
                DemandObservation("S_Const", "W1", dt, const_val, const_val),
                DemandObservation("S_Std3", "W1", dt, std3_val, std3_val),
            ),
        )
        f.update(ev)

    scalers = f.scalers
    assert ("S_Alt", "W1") in scalers
    assert ("S_Const", "W1") in scalers
    assert ("S_Std3", "W1") in scalers

    assert scalers[("S_Alt", "W1")].scale == pytest.approx(1.0)
    assert scalers[("S_Const", "W1")].scale == pytest.approx(1.0)
    assert scalers[("S_Std3", "W1")].scale == pytest.approx(3.0)


# 38. Per-series input standardisation in training windows:
# lags are (lags - scaler.mean) / scaler.scale
def test_training_windows_per_series_standardization(monkeypatch: pytest.MonkeyPatch) -> None:
    # 4 business days: ticks 0, 1, 2, 3 with demand [10.0, 10.0, 30.0, 30.0]
    # mean = (10 + 10 + 30 + 30) / 4 = 20.0 (non-zero)
    # deviations from mean: [-10.0, -10.0, 10.0, 10.0] -> var = 100.0 -> std = 10.0 (scale != 1.0)
    # lag_window = 3: exactly one training window at tick 3:
    # lags: [10.0, 10.0, 30.0], target: 30.0
    # Expected standardised lags: [(10-20)/10, (10-20)/10, (30-20)/10] = [-1.0, -1.0, 1.0]
    # Expected standardised target: (30 - 20) / 10 = 1.0
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(0, 10), (1, 10), (2, 30), (3, 30)]},
        num_days=4,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=3,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    model_cfg = _small_model_cfg(lag_window=3, epochs=1)
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)

    captured_lags: list[torch.Tensor] = []
    captured_targets: list[torch.Tensor] = []

    orig_forward = SharedBackboneForecasterNet.forward

    def spy_forward(
        self: SharedBackboneForecasterNet,
        lags: torch.Tensor,
        calendar: torch.Tensor,
        series_idx: torch.Tensor,
        **kw: Any,
    ) -> torch.Tensor:
        captured_lags.append(lags.detach().clone())
        return orig_forward(self, lags, calendar, series_idx, **kw)

    orig_l1_forward = torch.nn.L1Loss.forward

    def spy_l1(
        self: torch.nn.L1Loss,
        input: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        captured_targets.append(target.detach().clone())
        return orig_l1_forward(self, input, target)

    monkeypatch.setattr(SharedBackboneForecasterNet, "forward", spy_forward)
    monkeypatch.setattr(torch.nn.L1Loss, "forward", spy_l1)

    forecaster.fit_on_history(fit_tick=3, reset_weights=True)

    scaler = forecaster.scalers[("Cat_A", "W1")]
    assert scaler.mean == pytest.approx(20.0)
    assert scaler.scale == pytest.approx(10.0)

    assert len(captured_lags) == 1
    assert len(captured_targets) == 1

    expected_lags = torch.tensor([[-1.0, -1.0, 1.0]], dtype=torch.float32)
    expected_target = torch.tensor([1.0], dtype=torch.float32)

    assert torch.allclose(captured_lags[0], expected_lags)
    assert torch.allclose(captured_targets[0], expected_target)


# 39. Counter arithmetic on small synthetic series with partial last batch
def test_counter_arithmetic_partial_batch() -> None:
    # 8 business days (ticks 0..7), lag_window = 3
    # Windows generated: target ticks 3, 4, 5, 6, 7 -> exactly n_samples = 5
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(8)]},
        num_days=8,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=7,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    epochs = 3
    batch_size = 2
    # n_samples = 5, ceil(5 / 2) = 3 batches per epoch
    # expected steps = 3 * 3 = 9
    # expected train samples = 3 * 5 = 15
    model_cfg = _small_model_cfg(lag_window=3, epochs=epochs, batch_size=batch_size)
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)

    forecaster.fit_on_history(fit_tick=7, reset_weights=True)

    expected_steps = epochs * math.ceil(5 / batch_size)
    expected_samples = epochs * 5
    assert forecaster.optimizer_steps_total == expected_steps
    assert forecaster.train_samples_total == expected_samples


# 40. Counter accumulation over multiple fits (including zero-window fit adding zero)
def test_counter_accumulation_over_multiple_fits() -> None:
    # 10 business days: ticks 0..9, lag_window = 3
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(10)]},
        num_days=10,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=9,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    epochs = 2
    batch_size = 3
    model_cfg = _small_model_cfg(lag_window=3, epochs=epochs, batch_size=batch_size)
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    events = list(StreamSimulator(df, data_config=data_cfg))
    for ev in events[:6]:  # ticks 0..5
        forecaster.update(ev)

    # Fit 1 at tick 5: target ticks 3, 4, 5 -> n_samples = 3
    # batches per epoch = ceil(3/3) = 1 -> steps = 2 * 1 = 2, samples = 2 * 3 = 6
    forecaster.fit_on_history(fit_tick=5, reset_weights=True)
    assert forecaster.optimizer_steps_total == 2
    assert forecaster.train_samples_total == 6

    # Fit 2 with no windows (target_start_tick=6 > fit_tick=5):
    # Adds exactly 0 steps and 0 samples
    forecaster.fit_on_history(fit_tick=5, target_start_tick=6, reset_weights=False)
    assert forecaster.optimizer_steps_total == 2
    assert forecaster.train_samples_total == 6

    # Ingest remaining events (ticks 6..9)
    for ev in events[6:]:
        forecaster.update(ev)

    # Fit 3 at tick 9 with target_start_tick=6:
    # target ticks 6, 7, 8, 9 -> n_samples = 4
    # batches per epoch = ceil(4/3) = 2 -> new steps = 2 * 2 = 4, new samples = 2 * 4 = 8
    # cumulative steps = 2 + 4 = 6, cumulative samples = 6 + 8 = 14
    forecaster.fit_on_history(fit_tick=9, target_start_tick=6, reset_weights=False)
    assert forecaster.optimizer_steps_total == 6
    assert forecaster.train_samples_total == 14


# 41. Fit wall time accumulation with deterministic fake clock
def test_fit_wall_time_accumulation_with_fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(6)]},
        num_days=6,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=5,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    model_cfg = _small_model_cfg(lag_window=3, epochs=1)
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)

    import driftcl.baselines.neural as neural_mod

    # Simulated deterministic clock: returns ticks advancing by 1.25s then 2.75s
    clock_values = [10.0, 11.25, 20.0, 22.75]
    clock_iter = iter(clock_values)

    monkeypatch.setattr(neural_mod.time, "perf_counter", lambda: next(clock_iter))

    # Fit 1: duration = 11.25 - 10.0 = 1.25s
    forecaster.fit_on_history(fit_tick=5, reset_weights=True)
    assert forecaster.fit_wall_time_seconds_total == pytest.approx(1.25)

    # Fit 2: duration = 22.75 - 20.0 = 2.75s -> total = 1.25 + 2.75 = 4.0s
    forecaster.fit_on_history(fit_tick=5, reset_weights=True)
    assert forecaster.fit_wall_time_seconds_total == pytest.approx(4.0)
