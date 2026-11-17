"""Causal neural baseline forecasters using the shared-backbone MLP (D-018, spec 6.3.2)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from driftcl.config import BaselinesConfig, EvaluationConfig, ModelConfig
from driftcl.evaluation.harness import SeriesKey
from driftcl.models.mlp import SharedBackboneForecasterNet
from driftcl.reproducibility import make_fit_generator
from driftcl.simulator import TickEvent

CALENDAR_DIM = 7
_DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class SeriesScaler:
    """Frozen per-series standardization parameters `(mean, max(std, 1.0))` (D-018 #5)."""

    mean: float
    scale: float


@dataclass(frozen=True)
class TrainingWindow:
    """Single causal training sample `(target_tick - L .. target_tick - 1) -> target_tick`."""

    series_id: SeriesKey
    target_tick: int
    lags: np.ndarray
    calendar: np.ndarray
    target: float


def build_calendar_features(date: pd.Timestamp) -> np.ndarray:
    """Build deterministic 7-dim features from `next_date`: 5-dim DOW one-hot + sin/cos DOY."""
    feats = np.zeros(CALENDAR_DIM, dtype=np.float32)
    dow = int(date.day_of_week)
    if 0 <= dow < 5:
        feats[dow] = 1.0
    angle = (2.0 * math.pi * float(date.day_of_year)) / _DAYS_PER_YEAR
    feats[5] = math.sin(angle)
    feats[6] = math.cos(angle)
    return feats


class BaseMLPForecaster:
    """Causal shared-backbone MLP forecaster implementing the `Forecaster` protocol (D-018)."""

    def __init__(
        self,
        model_config: ModelConfig,
        evaluation_config: EvaluationConfig,
        *,
        seed: int = 42,
        name: str = "base_mlp",
    ) -> None:
        self.model_config = model_config
        self.evaluation_config = evaluation_config
        self.seed = seed
        self.name = name

        # Causal state built exclusively from `update(event)`
        self._ticks: dict[SeriesKey, list[int]] = {}
        self._dates: dict[SeriesKey, list[pd.Timestamp]] = {}
        self._values: dict[SeriesKey, list[float]] = {}
        self._observed_series: set[SeriesKey] = set()
        self._last_tick: int | None = None

        # Incremental model/scaler state populated only at fit boundaries
        self._series_to_idx: dict[SeriesKey, int] = {}
        self._scalers: dict[SeriesKey, SeriesScaler] = {}
        self._net: SharedBackboneForecasterNet | None = None
        self._fit_count = 0
        self.neural_forecast_count = 0
        self.fallback_forecast_count = 0
        self._fit_wall_time_seconds_total: float = 0.0
        self._optimizer_steps_total: int = 0
        self._train_samples_total: int = 0

    @property
    def series_to_idx(self) -> dict[SeriesKey, int]:
        return dict(self._series_to_idx)

    @property
    def scalers(self) -> dict[SeriesKey, SeriesScaler]:
        return dict(self._scalers)

    @property
    def fit_count(self) -> int:
        return self._fit_count

    @property
    def net(self) -> SharedBackboneForecasterNet | None:
        return self._net

    @property
    def fit_wall_time_seconds_total(self) -> float:
        return self._fit_wall_time_seconds_total

    @property
    def optimizer_steps_total(self) -> int:
        return self._optimizer_steps_total

    @property
    def train_samples_total(self) -> int:
        return self._train_samples_total

    def update(self, event: TickEvent) -> None:
        """Ingest all demand records observed at `event.tick` strictly in causal order."""
        if self._last_tick is not None and event.tick <= self._last_tick:
            raise ValueError(
                f"TickEvent tick ({event.tick}) must strictly increase after ({self._last_tick})"
            )
        self._last_tick = event.tick
        for rec in event.records:
            sid: SeriesKey = (rec.category, rec.warehouse)
            self._observed_series.add(sid)
            self._ticks.setdefault(sid, []).append(event.tick)
            self._dates.setdefault(sid, []).append(rec.date)
            self._values.setdefault(sid, []).append(float(rec.demand))

    def build_training_windows(
        self,
        series_id: SeriesKey,
        *,
        min_target_tick: int,
        max_target_tick: int,
    ) -> list[TrainingWindow]:
        """Extract contiguous lag-L windows in `[min_target_tick, max_target_tick]`."""
        ticks = self._ticks.get(series_id)
        if not ticks:
            return []
        dates = self._dates[series_id]
        values = self._values[series_id]
        lag_w = self.model_config.lag_window
        windows: list[TrainingWindow] = []
        for pos in range(lag_w, len(ticks)):
            target_tick = ticks[pos]
            if target_tick < min_target_tick:
                continue
            if target_tick > max_target_tick:
                break
            # Require an unbroken contiguous block of `lag_w` business-day ticks before target_tick
            if target_tick - ticks[pos - lag_w] != lag_w:
                continue
            lags = np.asarray(values[pos - lag_w : pos], dtype=np.float32)
            cal = build_calendar_features(dates[pos])
            windows.append(
                TrainingWindow(
                    series_id=series_id,
                    target_tick=target_tick,
                    lags=lags,
                    calendar=cal,
                    target=float(values[pos]),
                )
            )
        return windows

    def _assign_series_index(self, sid: SeriesKey) -> int:
        existing = self._series_to_idx.get(sid)
        if existing is not None:
            return existing
        next_idx = len(self._series_to_idx)
        if next_idx >= self.model_config.max_series_capacity:
            raise RuntimeError(
                f"Active series count exceeded max_series_capacity "
                f"({self.model_config.max_series_capacity})"
            )
        self._series_to_idx[sid] = next_idx
        return next_idx

    def _fit_frozen_scaler_if_missing(self, sid: SeriesKey, *, fit_tick: int) -> SeriesScaler:
        existing = self._scalers.get(sid)
        if existing is not None:
            return existing
        ticks = self._ticks[sid]
        vals = self._values[sid]
        # Restrict strictly to observations with tick <= fit_tick
        upto = [v for t, v in zip(ticks, vals, strict=True) if t <= fit_tick]
        arr = np.asarray(upto, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=0))
        scaler = SeriesScaler(mean=mean, scale=max(std, 1.0))
        self._scalers[sid] = scaler
        return scaler

    def fit_on_history(
        self,
        fit_tick: int,
        *,
        target_start_tick: int = 0,
        reset_weights: bool = True,
    ) -> None:
        """Fit (or warm-start) the MLP strictly on history with `tick <= fit_tick`."""
        t0 = time.perf_counter()
        try:
            # Restrict strictly to series already observed up to `fit_tick` (first-seen order
            # across fits because `_series_to_idx` never re-assigns existing keys).
            eligible_series = sorted(
                (
                    sid
                    for sid in self._observed_series
                    if self._ticks[sid] and self._ticks[sid][0] <= fit_tick
                ),
                key=lambda sid: (self._ticks[sid][0], sid),
            )

            all_windows: list[TrainingWindow] = []
            for sid in eligible_series:
                all_windows.extend(
                    self.build_training_windows(
                        sid,
                        min_target_tick=target_start_tick,
                        max_target_tick=fit_tick,
                    )
                )

            gen = make_fit_generator(self.seed, self._fit_count)
            self._fit_count += 1

            if reset_weights or self._net is None:
                self._net = SharedBackboneForecasterNet(
                    lag_window=self.model_config.lag_window,
                    calendar_dim=CALENDAR_DIM,
                    series_embed_dim=self.model_config.series_embed_dim,
                    hidden_dims=self.model_config.hidden_dims,
                    dropout=self.model_config.dropout,
                    max_series_capacity=self.model_config.max_series_capacity,
                )
                self._net.reset_parameters(generator=gen)

            if not all_windows:
                self._net.eval()
                return

            # Freeze scalers and assign incremental head indices ONLY for series with
            # training windows up to `fit_tick`. Newly encountered series without full
            # windows stay on persistence.
            window_series = sorted(
                {w.series_id for w in all_windows},
                key=lambda sid: (self._ticks[sid][0], sid),
            )
            for sid in window_series:
                self._assign_series_index(sid)
                self._fit_frozen_scaler_if_missing(sid, fit_tick=fit_tick)

            n_samples = len(all_windows)
            lag_w = self.model_config.lag_window
            lags_np = np.empty((n_samples, lag_w), dtype=np.float32)
            cals_np = np.empty((n_samples, CALENDAR_DIM), dtype=np.float32)
            sidx_np = np.empty(n_samples, dtype=np.int64)
            targets_np = np.empty(n_samples, dtype=np.float32)

            for i, win in enumerate(all_windows):
                scaler = self._scalers[win.series_id]
                lags_np[i] = (win.lags - scaler.mean) / scaler.scale
                cals_np[i] = win.calendar
                sidx_np[i] = self._series_to_idx[win.series_id]
                targets_np[i] = (win.target - scaler.mean) / scaler.scale

            lags_t = torch.from_numpy(lags_np)
            cals_t = torch.from_numpy(cals_np)
            sidx_t = torch.from_numpy(sidx_np)
            targets_t = torch.from_numpy(targets_np)

            optimizer = torch.optim.AdamW(
                self._net.parameters(),
                lr=self.model_config.learning_rate,
                weight_decay=self.model_config.weight_decay,
            )
            criterion = nn.L1Loss()

            self._net.train()
            batch_size = self.model_config.batch_size
            self._train_samples_total += self.model_config.epochs * n_samples
            for _ in range(self.model_config.epochs):
                perm = torch.randperm(n_samples, generator=gen)
                for start in range(0, n_samples, batch_size):
                    idx = perm[start : start + batch_size]
                    optimizer.zero_grad()
                    preds = self._net(lags_t[idx], cals_t[idx], sidx_t[idx], generator=gen)
                    loss = criterion(preds, targets_t[idx])
                    loss.backward()
                    optimizer.step()
                    self._optimizer_steps_total += 1

            self._net.eval()
        finally:
            self._fit_wall_time_seconds_total += time.perf_counter() - t0

    def _has_contiguous_inference_window(self, sid: SeriesKey) -> bool:
        ticks = self._ticks[sid]
        lag_w = self.model_config.lag_window
        if len(ticks) < lag_w or self._last_tick is None:
            return False
        # Require lags ending at the latest stream tick with no missing ticks inside the window
        return ticks[-1] == self._last_tick and (ticks[-1] - ticks[-lag_w] == lag_w - 1)

    def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
        """Predict one step ahead (`next_date`) for all series observed so far."""
        if self._last_tick is None:
            return {}

        lag_w = self.model_config.lag_window
        cal_feat = build_calendar_features(next_date)
        is_eval = (self._last_tick + 1) >= self.evaluation_config.eval_start_tick

        preds: dict[SeriesKey, float] = {}
        neural_sids: list[SeriesKey] = []
        neural_lags: list[np.ndarray] = []
        neural_sidx: list[int] = []

        for sid in sorted(self._observed_series):
            idx = self._series_to_idx.get(sid)
            scaler = self._scalers.get(sid)
            if (
                self._net is not None
                and idx is not None
                and scaler is not None
                and self._has_contiguous_inference_window(sid)
            ):
                raw_lags = np.asarray(self._values[sid][-lag_w:], dtype=np.float32)
                neural_sids.append(sid)
                neural_lags.append((raw_lags - scaler.mean) / scaler.scale)
                neural_sidx.append(idx)
                if is_eval:
                    self.neural_forecast_count += 1
            else:
                preds[sid] = max(0.0, float(self._values[sid][-1]))
                if is_eval:
                    self.fallback_forecast_count += 1

        if neural_sids:
            assert self._net is not None
            self._net.eval()
            lags_t = torch.from_numpy(np.stack(neural_lags, axis=0))
            cal_t = torch.from_numpy(
                np.broadcast_to(cal_feat, (len(neural_sids), CALENDAR_DIM)).copy()
            )
            sidx_t = torch.tensor(neural_sidx, dtype=torch.long)
            with torch.no_grad():
                scaled_out = self._net(lags_t, cal_t, sidx_t).cpu().numpy()
            for sid, y_scaled in zip(neural_sids, scaled_out, strict=True):
                scaler = self._scalers[sid]
                y_raw = float(y_scaled) * scaler.scale + scaler.mean
                preds[sid] = max(0.0, y_raw)

        return preds


def is_retrain_tick(tick: int, eval_start_tick: int, cadence: int) -> bool:
    """Predicate: whether `tick` is a scheduled retraining tick (D-018 #3, #4).

    First retrain is at tick `eval_start_tick - 1` (end of warm-up).
    Subsequent retrains occur every `cadence` ticks thereafter.
    """
    if cadence <= 0:
        raise ValueError(f"cadence must be > 0, got {cadence}")
    if eval_start_tick <= 0:
        raise ValueError(f"eval_start_tick must be >= 1, got {eval_start_tick}")
    start = eval_start_tick - 1
    if tick < start:
        return False
    return (tick - start) % cadence == 0


def retrain_ticks(eval_start_tick: int, cadence: int, last_tick: int) -> tuple[int, ...]:
    """Calculate the deterministic sequence of retrain ticks (D-018 #3, #4)."""
    if cadence <= 0:
        raise ValueError(f"cadence must be > 0, got {cadence}")
    if eval_start_tick <= 0:
        raise ValueError(f"eval_start_tick must be >= 1, got {eval_start_tick}")
    start = eval_start_tick - 1
    if start > last_tick:
        return ()
    return tuple(
        t for t in range(start, last_tick + 1) if is_retrain_tick(t, eval_start_tick, cadence)
    )


class StaticBaselineForecaster(BaseMLPForecaster):
    """Static baseline (D-018 #2): fits once at `eval_start_tick - 1`, then stays frozen."""

    def __init__(
        self,
        model_config: ModelConfig,
        evaluation_config: EvaluationConfig,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__(model_config, evaluation_config, seed=seed, name="static")
        self._fit_tick = evaluation_config.eval_start_tick - 1
        self._has_fitted = False

    def update(self, event: TickEvent) -> None:
        """Ingest `event` and fit once when `event.tick == eval_start_tick - 1`."""
        super().update(event)
        if not self._has_fitted and event.tick == self._fit_tick:
            self.fit_on_history(fit_tick=event.tick, target_start_tick=0, reset_weights=True)
            self._has_fitted = True


class FullRetrainBaselineForecaster(BaseMLPForecaster):
    """Full-retrain baseline (D-018 #3): periodic fresh retraining on all historical data."""

    def __init__(
        self,
        model_config: ModelConfig,
        evaluation_config: EvaluationConfig,
        baselines_config: BaselinesConfig,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__(model_config, evaluation_config, seed=seed, name="full-retrain")
        self.baselines_config = baselines_config

    def update(self, event: TickEvent) -> None:
        """Ingest `event` and retrain freshly at scheduled cadence ticks."""
        super().update(event)
        cadence = self.baselines_config.retrain_every_days
        if is_retrain_tick(event.tick, self.evaluation_config.eval_start_tick, cadence):
            self.fit_on_history(fit_tick=event.tick, target_start_tick=0, reset_weights=True)


class NaiveRetrainBaselineForecaster(BaseMLPForecaster):
    """Naive-retrain baseline (D-018 #4): periodic warm-start on the latest window of data."""

    def __init__(
        self,
        model_config: ModelConfig,
        evaluation_config: EvaluationConfig,
        baselines_config: BaselinesConfig,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__(model_config, evaluation_config, seed=seed, name="naive-retrain")
        self.baselines_config = baselines_config
        self._prev_fit_tick: int | None = None

    def update(self, event: TickEvent) -> None:
        """Ingest `event` and retrain via warm-start on recent window at cadence ticks."""
        super().update(event)
        cadence = self.baselines_config.retrain_every_days
        if is_retrain_tick(event.tick, self.evaluation_config.eval_start_tick, cadence):
            if self._prev_fit_tick is None:
                self.fit_on_history(fit_tick=event.tick, target_start_tick=0, reset_weights=True)
            else:
                target_start_tick = self._prev_fit_tick + 1
                self.fit_on_history(
                    fit_tick=event.tick,
                    target_start_tick=target_start_tick,
                    reset_weights=False,
                )
            self._prev_fit_tick = event.tick
