"""Baseline and reference forecaster implementations."""

from __future__ import annotations

from driftcl.baselines.neural import BaseMLPForecaster, StaticBaselineForecaster
from driftcl.baselines.reference import PersistenceForecaster, SeasonalNaiveForecaster

__all__ = [
    "BaseMLPForecaster",
    "PersistenceForecaster",
    "SeasonalNaiveForecaster",
    "StaticBaselineForecaster",
]
