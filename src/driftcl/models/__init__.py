"""Neural forecasting architectures (provisional D-004 shared backbone + per-series heads)."""

from __future__ import annotations

from driftcl.models.mlp import SharedBackboneForecasterNet, SharedMLPBackbone

__all__ = [
    "SharedBackboneForecasterNet",
    "SharedMLPBackbone",
]
