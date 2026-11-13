"""Tests for Slice 3a neural reproducibility, backbone, causal features, and static baseline."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch

from driftcl.baselines.neural import (
    CALENDAR_DIM,
    BaseMLPForecaster,
    SeriesScaler,
    StaticBaselineForecaster,
    build_calendar_features,
)
from driftcl.config import DataConfig, EvaluationConfig, ModelConfig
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
        batch_size=8,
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
    model_cfg = _small_model_cfg(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=5,
        min_history_days=4,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    b_days = pd.date_range("2012-01-02", periods=6, freq="B")
    forecaster = BaseMLPForecaster(model_cfg, eval_cfg, seed=42)

    # Ticks 0, 1, 2
    for t in (0, 1, 2):
        obs = DemandObservation("Cat_A", "W1", _bday(b_days, t), 10 + t, 10 + t)
        forecaster.update(TickEvent(tick=t, date=_bday(b_days, t), records=(obs,)))

    # Skip tick 3, feed tick 4 with demand 99
    obs4 = DemandObservation("Cat_A", "W1", _bday(b_days, 4), 99, 99)
    forecaster.update(TickEvent(tick=4, date=_bday(b_days, 4), records=(obs4,)))

    # Training windows spanning the missing tick 3 must be excluded
    windows = forecaster.build_training_windows(
        ("Cat_A", "W1"), min_target_tick=0, max_target_tick=4
    )
    assert len(windows) == 0

    # Fit on tick 2 (before gap); predicting at tick 4 must fall back to persistence (99.0)
    forecaster.fit_on_history(fit_tick=2, target_start_tick=0, reset_weights=True)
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
