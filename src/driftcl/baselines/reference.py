"""Non-learned reference forecasters (persistence and lag-5 seasonal-naive).

These are evaluation reference forecasters (D-017), distinct from M3's neural
baselines (static, full-retrain, naive-retrain). Both forecast `demand` (D-009).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import pandas as pd

from driftcl.evaluation.metrics import SeriesKey
from driftcl.simulator import TickEvent


class PersistenceForecaster:
    """Reference forecaster predicting each series' last observed demand."""

    name: str = "persistence"

    def __init__(self) -> None:
        self._last_demand: dict[SeriesKey, float] = {}

    def update(self, event: TickEvent) -> None:
        """Record the latest realized demand for each series in the tick event."""
        for rec in event.records:
            self._last_demand[(rec.category, rec.warehouse)] = float(rec.demand)

    def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
        """Predict next business day demand as the most recent observed demand."""
        _ = next_date
        return dict(self._last_demand)


class SeasonalNaiveForecaster:
    """Reference forecaster predicting demand from `seasonal_period` business days ago.

    During cold-start when fewer than `seasonal_period` observations have been seen for
    a series, falls back to persistence (the most recently observed demand, `buf[-1]`).
    """

    name: str = "seasonal-naive"

    def __init__(self, seasonal_period: int = 5) -> None:
        if seasonal_period < 1:
            raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}")
        self._seasonal_period = seasonal_period
        self._history: dict[SeriesKey, deque[float]] = {}

    def update(self, event: TickEvent) -> None:
        """Append realized demand for each series in the tick event."""
        for rec in event.records:
            sid: SeriesKey = (rec.category, rec.warehouse)
            buf = self._history.get(sid)
            if buf is None:
                buf = deque(maxlen=self._seasonal_period)
                self._history[sid] = buf
            buf.append(float(rec.demand))

    def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
        """Predict demand at t+1 as y_{t+1-m}, or y_t during cold start (< m obs)."""
        _ = next_date
        preds: dict[SeriesKey, float] = {}
        for sid, buf in self._history.items():
            if len(buf) == self._seasonal_period:
                preds[sid] = buf[0]
            else:
                # Cold-start persistence fallback before a full seasonal cycle accumulates.
                preds[sid] = buf[-1]
        return preds
