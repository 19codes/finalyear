"""Provisional shared-backbone + per-series-head MLP architecture (D-004, D-018, spec 6.3.2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_linear(layer: nn.Linear, *, generator: torch.Generator | None = None) -> None:
    """Initialize a Linear layer identically to PyTorch defaults using an optional generator."""
    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
    if layer.bias is not None:
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(layer.weight)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(layer.bias, -bound, bound, generator=generator)


class SharedMLPBackbone(nn.Module):
    """Temporal feature encoder shared across all series (EWC-eligible parameters)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim ({input_dim}) must be > 0")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError(f"hidden_dims ({hidden_dims}) must be non-empty and > 0")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout ({dropout}) must satisfy 0.0 <= dropout < 1.0")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = float(dropout)
        self.output_dim = self.hidden_dims[-1]

        layers: list[nn.Linear] = []
        in_features = input_dim
        for out_features in self.hidden_dims:
            layers.append(nn.Linear(in_features, out_features))
            in_features = out_features
        self.layers = nn.ModuleList(layers)
        self.reset_parameters()

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Reset all backbone linear layer weights deterministically."""
        for layer in self.layers:
            assert isinstance(layer, nn.Linear)
            _init_linear(layer, generator=generator)

    def forward(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Encode flattened `[lags, calendar, series_embedding]` features into hidden space."""
        h = x
        for layer in self.layers:
            h = F.relu(layer(h))
            if self.training and self.dropout > 0.0:
                keep_prob = 1.0 - self.dropout
                # Explicit generator mask avoids consuming PyTorch global RNG state.
                mask = (
                    torch.rand(h.shape, generator=generator, device=h.device, dtype=h.dtype)
                    < keep_prob
                ).to(dtype=h.dtype)
                h = (h * mask) / keep_prob
        return h


class SharedBackboneForecasterNet(nn.Module):
    """Shared MLP backbone + per-series embedding and linear heads (D-004 provisional)."""

    def __init__(
        self,
        *,
        lag_window: int,
        calendar_dim: int,
        series_embed_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float = 0.0,
        max_series_capacity: int = 128,
    ) -> None:
        super().__init__()
        if lag_window <= 0 or calendar_dim < 0 or series_embed_dim <= 0:
            raise ValueError("Invalid feature or embedding dimensions")
        if max_series_capacity <= 0:
            raise ValueError(f"max_series_capacity ({max_series_capacity}) must be > 0")

        self.lag_window = lag_window
        self.calendar_dim = calendar_dim
        self.series_embed_dim = series_embed_dim
        self.max_series_capacity = max_series_capacity

        self.series_embedding = nn.Embedding(max_series_capacity, series_embed_dim)
        self.backbone = SharedMLPBackbone(
            input_dim=lag_window + calendar_dim + series_embed_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
        self.head_weights = nn.Parameter(
            torch.empty((max_series_capacity, self.backbone.output_dim), dtype=torch.float32)
        )
        self.head_biases = nn.Parameter(torch.zeros(max_series_capacity, dtype=torch.float32))
        self.reset_parameters()

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Reset embedding, backbone, and per-series head parameters using an optional generator."""
        nn.init.normal_(self.series_embedding.weight, mean=0.0, std=0.1, generator=generator)
        self.backbone.reset_parameters(generator=generator)
        nn.init.kaiming_uniform_(self.head_weights, a=math.sqrt(5), generator=generator)
        nn.init.zeros_(self.head_biases)

    def forward(
        self,
        lags: torch.Tensor,
        calendar: torch.Tensor,
        series_idx: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Predict scaled one-step demand (unclamped; clamp >= 0.0 only at inference)."""
        embed = self.series_embedding(series_idx)
        x = torch.cat([lags, calendar, embed], dim=-1)
        features = self.backbone(x, generator=generator)
        w = self.head_weights[series_idx]
        b = self.head_biases[series_idx]
        return (features * w).sum(dim=-1) + b

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)
