"""Sample-level batching and masking utilities for shared-backbone models (spec 6.3.2).

The frozen MLP forecaster uses fixed 20-lag windows, so there is no timestep padding.
Spec 6.3.2's masking requirement is implemented as a per-sample boolean mask
(True = real row, False = padded dummy row). Fixed-size batches are padded with
whole dummy rows.

This module provides the single shared collate/loss/reduction path for training,
replay, and Fisher computation (spec 6.3.2, spec section 12 item 25; clarification
recorded in docs/SPEC_ISSUES.md #21).

Components:
  1. SampleBatch: frozen dataclass representing a verified sample-level batch.
  2. collate_samples: collate function creating padded or unpadded SampleBatch instances.
  3. masked_l1_loss: sample-masked L1 loss with strict zero-leakage via torch.where.
  4. masked_mean: sample-masked batch reduction for per-sample tensors (e.g. Fisher).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


class BatchDtypeError(ValueError, TypeError):
    """Raised when tensor dtype does not match specification."""


@dataclass(frozen=True)
class SampleBatch:
    """Sample-level batch container for shared-backbone forecaster (spec 6.3.2).

    Attributes:
        lags: Lagged demand history [B, L], float32.
        calendar: Calendar/exogenous features [B, C], float32.
        series_idx: Series integer identifier [B], int64.
        target: Ground truth one-step target demand [B], float32.
        mask: Sample validity indicator [B], bool (True = real sample, False = padded).
    """

    lags: torch.Tensor
    calendar: torch.Tensor
    series_idx: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor

    def __post_init__(self) -> None:
        # Check instance types
        for name, val in [
            ("lags", self.lags),
            ("calendar", self.calendar),
            ("series_idx", self.series_idx),
            ("target", self.target),
            ("mask", self.mask),
        ]:
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(val).__name__}")

        # Check dtypes
        if self.lags.dtype != torch.float32:
            raise BatchDtypeError(f"lags must have dtype torch.float32, got {self.lags.dtype}")
        if self.calendar.dtype != torch.float32:
            raise BatchDtypeError(
                f"calendar must have dtype torch.float32, got {self.calendar.dtype}"
            )
        if self.series_idx.dtype != torch.int64:
            raise BatchDtypeError(
                f"series_idx must have dtype torch.int64, got {self.series_idx.dtype}"
            )
        if self.target.dtype != torch.float32:
            raise BatchDtypeError(f"target must have dtype torch.float32, got {self.target.dtype}")
        if self.mask.dtype != torch.bool:
            raise BatchDtypeError(f"mask must have dtype torch.bool, got {self.mask.dtype}")

        # Check ranks
        if self.lags.ndim != 2:
            raise ValueError(
                f"lags must be rank 2 [B, L], got rank {self.lags.ndim} "
                f"with shape {self.lags.shape}"
            )
        if self.calendar.ndim != 2:
            raise ValueError(
                f"calendar must be rank 2 [B, C], got rank {self.calendar.ndim} "
                f"with shape {self.calendar.shape}"
            )
        if self.series_idx.ndim != 1:
            raise ValueError(
                f"series_idx must be rank 1 [B], got rank {self.series_idx.ndim} "
                f"with shape {self.series_idx.shape}"
            )
        if self.target.ndim != 1:
            raise ValueError(
                f"target must be rank 1 [B], got rank {self.target.ndim} "
                f"with shape {self.target.shape}"
            )
        if self.mask.ndim != 1:
            raise ValueError(
                f"mask must be rank 1 [B], got rank {self.mask.ndim} with shape {self.mask.shape}"
            )

        # Check batch dimension B
        b = self.lags.shape[0]
        if b < 1:
            raise ValueError(f"Batch size B must be >= 1, got {b}")
        if self.calendar.shape[0] != b:
            raise ValueError(
                f"Batch size mismatch: lags has B={b}, calendar has B={self.calendar.shape[0]}"
            )
        if self.series_idx.shape[0] != b:
            raise ValueError(
                f"Batch size mismatch: lags has B={b}, series_idx has B={self.series_idx.shape[0]}"
            )
        if self.target.shape[0] != b:
            raise ValueError(
                f"Batch size mismatch: lags has B={b}, target has B={self.target.shape[0]}"
            )
        if self.mask.shape[0] != b:
            raise ValueError(
                f"Batch size mismatch: lags has B={b}, mask has B={self.mask.shape[0]}"
            )

        # Check non-negative series indices
        if (self.series_idx < 0).any():
            raise ValueError("series_idx must not contain negative values")

    @property
    def batch_size(self) -> int:
        """Return the batch dimension B."""
        return int(self.lags.shape[0])


def _check_series_idx_integer_dtype(x: torch.Tensor | np.ndarray) -> None:
    """Validate that series_idx has an integer dtype."""
    t = torch.as_tensor(x)
    if t.dtype.is_floating_point or t.dtype.is_complex or t.dtype == torch.bool:
        raise TypeError(f"series_idx must have an integer dtype, got {t.dtype}")


def collate_samples(
    lags: torch.Tensor | np.ndarray,
    calendar: torch.Tensor | np.ndarray,
    series_idx: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    pad_to: int | None = None,
) -> SampleBatch:
    """Collate sample inputs into a SampleBatch, optionally padding to fixed capacity (spec 6.3.2).

    Accepts numpy arrays or PyTorch tensors for N real samples. N may be 0 only if
    pad_to is given and >= 1. Real samples are copied bit-for-bit into the batch.
    Returned tensors NEVER share memory with the caller's inputs in either path.

    If pad_to is None, creates an unpadded batch with mask all True.
    If pad_to is given, pad_to must be a plain int >= N; exactly pad_to - N padded rows are
    appended with lags 0, calendar 0, target 0, series_idx 0, and mask False.
    Callers can never supply their own padding values.

    Args:
        lags: Lag history array/tensor [N, L], float32.
        calendar: Calendar features array/tensor [N, C], float32.
        series_idx: Series integer index array/tensor [N], integer dtype.
        target: Target demand array/tensor [N], float32.
        pad_to: Optional fixed batch size to pad up to (plain int >= N).

    Returns:
        SampleBatch with verified ranks, shapes, dtypes, and no shared memory.
    """
    if pad_to is not None and (isinstance(pad_to, bool) or not isinstance(pad_to, int)):
        raise TypeError(f"pad_to must be None or a plain int, got {type(pad_to).__name__}")

    _check_series_idx_integer_dtype(series_idx)

    lags_t = torch.as_tensor(lags, dtype=torch.float32)
    calendar_t = torch.as_tensor(calendar, dtype=torch.float32)
    series_idx_t = torch.as_tensor(series_idx, dtype=torch.int64)
    target_t = torch.as_tensor(target, dtype=torch.float32)

    if lags_t.ndim != 2:
        raise ValueError(
            f"lags must be rank 2 [N, L], got rank {lags_t.ndim} with shape {lags_t.shape}"
        )
    if calendar_t.ndim != 2:
        raise ValueError(
            f"calendar must be rank 2 [N, C], got rank {calendar_t.ndim} "
            f"with shape {calendar_t.shape}"
        )
    if series_idx_t.ndim != 1:
        raise ValueError(
            f"series_idx must be rank 1 [N], got rank {series_idx_t.ndim} "
            f"with shape {series_idx_t.shape}"
        )
    if target_t.ndim != 1:
        raise ValueError(
            f"target must be rank 1 [N], got rank {target_t.ndim} with shape {target_t.shape}"
        )

    n = lags_t.shape[0]
    if not (calendar_t.shape[0] == n and series_idx_t.shape[0] == n and target_t.shape[0] == n):
        raise ValueError(
            f"Mismatched sample lengths: lags has {n}, calendar has {calendar_t.shape[0]}, "
            f"series_idx has {series_idx_t.shape[0]}, target has {target_t.shape[0]}"
        )

    if (series_idx_t < 0).any():
        raise ValueError("series_idx must not contain negative values")

    if pad_to is None:
        if n < 1:
            raise ValueError(f"Batch size N must be >= 1 when pad_to is None, got {n}")
        mask = torch.ones(n, dtype=torch.bool, device=lags_t.device)
        return SampleBatch(
            lags=lags_t.clone(),
            calendar=calendar_t.clone(),
            series_idx=series_idx_t.clone(),
            target=target_t.clone(),
            mask=mask,
        )

    if pad_to < n:
        raise ValueError(f"pad_to ({pad_to}) must be >= N ({n})")
    if pad_to < 1:
        raise ValueError(f"pad_to ({pad_to}) must be >= 1 (SampleBatch requires B >= 1)")

    b = pad_to
    l_dim = lags_t.shape[1]
    c_dim = calendar_t.shape[1]
    device = lags_t.device

    out_lags = torch.zeros((b, l_dim), dtype=torch.float32, device=device)
    out_calendar = torch.zeros((b, c_dim), dtype=torch.float32, device=device)
    out_series_idx = torch.zeros(b, dtype=torch.int64, device=device)
    out_target = torch.zeros(b, dtype=torch.float32, device=device)
    out_mask = torch.zeros(b, dtype=torch.bool, device=device)

    if n > 0:
        out_lags[:n] = lags_t
        out_calendar[:n] = calendar_t
        out_series_idx[:n] = series_idx_t
        out_target[:n] = target_t
        out_mask[:n] = True

    return SampleBatch(
        lags=out_lags,
        calendar=out_calendar,
        series_idx=out_series_idx,
        target=out_target,
        mask=out_mask,
    )


def masked_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute sample-masked L1 loss over valid batch samples (spec 6.3.2).

    When mask is None, delegates directly to torch.nn.functional.l1_loss for bitwise
    identical numerical behavior to the baselines.
    When mask is provided, computes the sum of absolute errors over valid rows divided
    by the valid sample count using torch.where(mask, err, zeros) and NOT multiplication
    by the mask (to prevent NaN/inf in padded rows from leaking into forward/backward passes).
    If no valid samples exist (all-False mask), returns a differentiable 0.0 with zero gradients.

    Args:
        pred: Predicted demand tensor [B].
        target: Ground truth target demand tensor matching pred shape [B].
        mask: Optional boolean validity mask [B].

    Returns:
        Scalar tensor containing the masked L1 loss.
    """
    if pred.ndim != 1:
        raise ValueError(f"pred must be rank 1 [B], got rank {pred.ndim} with shape {pred.shape}")
    if target.ndim != 1:
        raise ValueError(
            f"target must be rank 1 [B], got rank {target.ndim} with shape {target.shape}"
        )
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")

    if mask is None:
        return F.l1_loss(pred, target)

    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise BatchDtypeError(f"mask must have dtype torch.bool, got {mask.dtype}")
    if mask.ndim != 1:
        raise ValueError(f"mask must be rank 1 [B], got rank {mask.ndim}")
    if pred.shape[0] != mask.shape[0]:
        raise ValueError(
            f"Batch dimension mismatch: pred has {pred.shape[0]}, mask has {mask.shape[0]}"
        )

    err = torch.abs(pred - target)
    zeros = torch.zeros_like(err)
    masked_err = torch.where(mask, err, zeros)

    valid_count = mask.sum().to(dtype=pred.dtype)
    if valid_count == 0:
        safe_pred = torch.where(mask, pred, zeros)
        return (safe_pred * 0.0).sum()

    return masked_err.sum() / valid_count


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean of values along the batch dimension over valid samples (spec 6.3.2).

    Broadcasts mask over trailing dimensions and applies torch.where-based masking
    so that padded/masked rows do not contribute or leak invalid values into the reduction.
    If no valid rows exist (all-False mask), returns exact zeros of shape values.shape[1:].
    This is the shared reduction used for empirical Fisher accumulation across tasks.

    Args:
        values: Tensor of per-sample values [B, ...].
        mask: Boolean validity mask [B].

    Returns:
        Tensor of shape values.shape[1:] containing the masked mean over the batch dimension.
    """
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"values must be a torch.Tensor, got {type(values).__name__}")
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"mask must be a torch.Tensor, got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise BatchDtypeError(f"mask must have dtype torch.bool, got {mask.dtype}")
    if mask.ndim != 1:
        raise ValueError(f"mask must be rank 1 [B], got rank {mask.ndim}")
    if values.ndim < 1:
        raise ValueError(f"values must have at least 1 dimension [B, ...], got rank {values.ndim}")
    if values.shape[0] != mask.shape[0]:
        raise ValueError(
            f"Batch dimension mismatch: values has {values.shape[0]}, mask has {mask.shape[0]}"
        )

    broadcast_mask = (
        mask.view(-1, *(1 for _ in range(values.ndim - 1))) if values.ndim > 1 else mask
    )
    zeros = torch.zeros_like(values)
    safe_values = torch.where(broadcast_mask, values, zeros)

    valid_count = mask.sum().to(dtype=values.dtype)
    if valid_count == 0:
        return (safe_values * 0.0).sum(dim=0)

    return safe_values.sum(dim=0) / valid_count


__all__ = [
    "BatchDtypeError",
    "SampleBatch",
    "collate_samples",
    "masked_l1_loss",
    "masked_mean",
]
