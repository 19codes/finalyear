"""Unit and invariance tests for sample-level batching and masking (spec 6.3.2)."""

from __future__ import annotations

import copy
import dataclasses
from typing import cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from driftcl.models.batching import (
    BatchDtypeError,
    SampleBatch,
    collate_samples,
    masked_l1_loss,
    masked_mean,
)
from driftcl.models.mlp import SharedBackboneForecasterNet

# Project model defaults as specified in spec 6.3.2 and D-004
LAG_WINDOW: int = 20
CALENDAR_DIM: int = 7
SERIES_EMBED_DIM: int = 8
HIDDEN_DIMS: tuple[int, ...] = (32, 16)
MAX_SERIES_CAPACITY: int = 128


def _make_model(
    *,
    dropout: float = 0.0,
    seed: int = 42,
    train_mode: bool = False,
) -> SharedBackboneForecasterNet:
    """Build a standard SharedBackboneForecasterNet instance with fixed seed."""
    net = SharedBackboneForecasterNet(
        lag_window=LAG_WINDOW,
        calendar_dim=CALENDAR_DIM,
        series_embed_dim=SERIES_EMBED_DIM,
        hidden_dims=HIDDEN_DIMS,
        dropout=dropout,
        max_series_capacity=MAX_SERIES_CAPACITY,
    )
    generator = torch.Generator().manual_seed(seed)
    net.reset_parameters(generator=generator)
    return net.train() if train_mode else net.eval()


def _make_sample_data(
    n: int = 8,
    *,
    seed: int = 42,
    series_subset: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic synthetic feature and target tensors."""
    gen = torch.Generator().manual_seed(seed)
    lags = torch.randn(n, LAG_WINDOW, generator=gen, dtype=torch.float32)
    calendar = torch.randn(n, CALENDAR_DIM, generator=gen, dtype=torch.float32)
    if series_subset is not None:
        indices = [series_subset[i % len(series_subset)] for i in range(n)]
        series_idx = torch.tensor(indices, dtype=torch.int64)
    else:
        series_idx = torch.randint(
            1,
            MAX_SERIES_CAPACITY,
            (n,),
            generator=gen,
            dtype=torch.int64,
        )
    target = torch.randn(n, generator=gen, dtype=torch.float32)
    return lags, calendar, series_idx, target


def test_collate_without_padding() -> None:
    """Test 1: collate without padding: shapes, dtypes, mask all True, bit-identical values."""
    n = 8
    lags, cal, s, tgt = _make_sample_data(n=n, seed=101)

    batch = collate_samples(lags, cal, s, tgt, pad_to=None)

    assert isinstance(batch, SampleBatch)
    assert batch.lags.shape == (n, LAG_WINDOW)
    assert batch.calendar.shape == (n, CALENDAR_DIM)
    assert batch.series_idx.shape == (n,)
    assert batch.target.shape == (n,)
    assert batch.mask.shape == (n,)

    assert batch.lags.dtype == torch.float32
    assert batch.calendar.dtype == torch.float32
    assert batch.series_idx.dtype == torch.int64
    assert batch.target.dtype == torch.float32
    assert batch.mask.dtype == torch.bool

    assert torch.equal(batch.mask, torch.ones(n, dtype=torch.bool))
    assert torch.equal(batch.lags, lags)
    assert torch.equal(batch.calendar, cal)
    assert torch.equal(batch.series_idx, s)
    assert torch.equal(batch.target, tgt)


def test_collate_with_padding() -> None:
    """Test 2: collate with padding: bit-identical real rows, zero padding, checks and errors."""
    n = 5
    pad_to = 12
    lags, cal, s, tgt = _make_sample_data(n=n, seed=102)

    batch = collate_samples(lags, cal, s, tgt, pad_to=pad_to)

    # First N rows bit-identical
    assert torch.equal(batch.lags[:n], lags)
    assert torch.equal(batch.calendar[:n], cal)
    assert torch.equal(batch.series_idx[:n], s)
    assert torch.equal(batch.target[:n], tgt)
    assert torch.equal(batch.mask[:n], torch.ones(n, dtype=torch.bool))

    # Padded rows are exactly zero with series_idx 0 and mask False
    k = pad_to - n
    assert torch.equal(batch.lags[n:], torch.zeros((k, LAG_WINDOW), dtype=torch.float32))
    assert torch.equal(batch.calendar[n:], torch.zeros((k, CALENDAR_DIM), dtype=torch.float32))
    assert torch.equal(batch.series_idx[n:], torch.zeros(k, dtype=torch.int64))
    assert torch.equal(batch.target[n:], torch.zeros(k, dtype=torch.float32))
    assert torch.equal(batch.mask[n:], torch.zeros(k, dtype=torch.bool))

    # pad_to == N adds nothing
    batch_eq = collate_samples(lags, cal, s, tgt, pad_to=n)
    assert torch.equal(batch_eq.lags, lags)
    assert torch.equal(batch_eq.calendar, cal)
    assert torch.equal(batch_eq.series_idx, s)
    assert torch.equal(batch_eq.target, tgt)
    assert torch.equal(batch_eq.mask, torch.ones(n, dtype=torch.bool))

    # pad_to < N raises ValueError
    with pytest.raises(ValueError, match=r"pad_to .* must be >= N"):
        collate_samples(lags, cal, s, tgt, pad_to=n - 1)

    # N == 0 with pad_to works and gives an all-False mask
    empty_lags = torch.empty((0, LAG_WINDOW), dtype=torch.float32)
    empty_cal = torch.empty((0, CALENDAR_DIM), dtype=torch.float32)
    empty_s = torch.empty((0,), dtype=torch.int64)
    empty_tgt = torch.empty((0,), dtype=torch.float32)
    batch_zero = collate_samples(empty_lags, empty_cal, empty_s, empty_tgt, pad_to=6)
    assert batch_zero.lags.shape == (6, LAG_WINDOW)
    assert torch.equal(batch_zero.mask, torch.zeros(6, dtype=torch.bool))
    assert torch.equal(batch_zero.lags, torch.zeros((6, LAG_WINDOW), dtype=torch.float32))
    assert torch.equal(batch_zero.calendar, torch.zeros((6, CALENDAR_DIM), dtype=torch.float32))
    assert torch.equal(batch_zero.series_idx, torch.zeros(6, dtype=torch.int64))
    assert torch.equal(batch_zero.target, torch.zeros(6, dtype=torch.float32))

    # numpy and tensor inputs give identical batches
    lags_np = lags.numpy()
    cal_np = cal.numpy()
    s_np = s.numpy()
    tgt_np = tgt.numpy()
    batch_from_np = collate_samples(lags_np, cal_np, s_np, tgt_np, pad_to=pad_to)
    assert torch.equal(batch.lags, batch_from_np.lags)
    assert torch.equal(batch.calendar, batch_from_np.calendar)
    assert torch.equal(batch.series_idx, batch_from_np.series_idx)
    assert torch.equal(batch.target, batch_from_np.target)
    assert torch.equal(batch.mask, batch_from_np.mask)

    # mismatched lengths raise ValueError
    with pytest.raises(ValueError, match="Mismatched sample lengths"):
        collate_samples(lags[:4], cal, s, tgt)
    with pytest.raises(ValueError, match="Mismatched sample lengths"):
        collate_samples(lags, cal[:4], s, tgt)
    with pytest.raises(ValueError, match="Mismatched sample lengths"):
        collate_samples(lags, cal, s[:4], tgt)
    with pytest.raises(ValueError, match="Mismatched sample lengths"):
        collate_samples(lags, cal, s, tgt[:4])

    # wrong ranks raise ValueError
    with pytest.raises(ValueError, match=r"lags must be rank 2"):
        collate_samples(lags.unsqueeze(0), cal, s, tgt)
    with pytest.raises(ValueError, match=r"lags must be rank 2"):
        collate_samples(lags[:, 0], cal, s, tgt)
    with pytest.raises(ValueError, match=r"calendar must be rank 2"):
        collate_samples(lags, cal[:, 0], s, tgt)
    with pytest.raises(ValueError, match=r"series_idx must be rank 1"):
        collate_samples(lags, cal, s.unsqueeze(-1), tgt)
    with pytest.raises(ValueError, match=r"target must be rank 1"):
        collate_samples(lags, cal, s, tgt.unsqueeze(-1))


def test_sample_batch_rejects_int_and_float_masks() -> None:
    """Test 3: SampleBatch rejects int and float masks and enforces dtypes and B >= 1."""
    n = 4
    lags, cal, s, tgt = _make_sample_data(n=n, seed=103)

    # Int masks
    int32_mask = torch.ones(n, dtype=torch.int32)
    int64_mask = torch.ones(n, dtype=torch.int64)
    with pytest.raises(BatchDtypeError):
        SampleBatch(lags, cal, s, tgt, mask=int32_mask)
    with pytest.raises(BatchDtypeError):
        SampleBatch(lags, cal, s, tgt, mask=int64_mask)

    # Float masks
    float32_mask = torch.ones(n, dtype=torch.float32)
    float64_mask = torch.ones(n, dtype=torch.float64)
    with pytest.raises(BatchDtypeError):
        SampleBatch(lags, cal, s, tgt, mask=float32_mask)
    with pytest.raises(BatchDtypeError):
        SampleBatch(lags, cal, s, tgt, mask=float64_mask)

    # Rejection of B < 1
    with pytest.raises(ValueError, match=r"Batch size B must be >= 1"):
        SampleBatch(
            torch.empty((0, LAG_WINDOW), dtype=torch.float32),
            torch.empty((0, CALENDAR_DIM), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int64),
            torch.empty((0,), dtype=torch.float32),
            torch.empty((0,), dtype=torch.bool),
        )


def test_masked_l1_loss_mask_none_bitwise_equal() -> None:
    """Test 4: masked_l1_loss(mask=None) is bitwise equal (torch.equal) to F.l1_loss."""
    gen = torch.Generator().manual_seed(104)
    pred = torch.randn(25, generator=gen)
    target = torch.randn(25, generator=gen)

    loss_masked = masked_l1_loss(pred, target, mask=None)
    loss_f = F.l1_loss(pred, target)

    assert torch.equal(loss_masked, loss_f)


def test_masked_l1_loss_all_true_mask_close() -> None:
    """Test 5: masked_l1_loss with an all-True mask is close to F.l1_loss (atol 1e-7)."""
    gen = torch.Generator().manual_seed(105)
    pred = torch.randn(50, generator=gen)
    target = torch.randn(50, generator=gen)
    mask = torch.ones(50, dtype=torch.bool)

    loss_masked = masked_l1_loss(pred, target, mask=mask)
    loss_f = F.l1_loss(pred, target)

    assert torch.allclose(loss_masked, loss_f, atol=1e-7)


def test_loss_padding_invariance() -> None:
    """Test 6: loss on N real samples equals padded loss for K in (1, 5, 37) (atol 1e-6)."""
    net = _make_model(seed=106)
    n = 10
    lags, cal, s, tgt = _make_sample_data(n=n, seed=106)

    batch_real = collate_samples(lags, cal, s, tgt, pad_to=None)
    pred_real = net(batch_real.lags, batch_real.calendar, batch_real.series_idx)
    loss_real = masked_l1_loss(pred_real, batch_real.target, mask=batch_real.mask)

    for k in (1, 5, 37):
        batch_padded = collate_samples(lags, cal, s, tgt, pad_to=n + k)
        pred_padded = net(batch_padded.lags, batch_padded.calendar, batch_padded.series_idx)
        loss_padded = masked_l1_loss(pred_padded, batch_padded.target, mask=batch_padded.mask)
        torch.testing.assert_close(loss_real, loss_padded, atol=1e-6, rtol=1e-5)


def test_padding_content_invariance() -> None:
    """Test 7: overwriting padded rows with extreme values (+/-1e6) preserves loss and grads."""
    net_clean = _make_model(seed=107)
    net_dirty = copy.deepcopy(net_clean)

    n = 8
    pad_to = 16
    lags, cal, s, tgt = _make_sample_data(n=n, seed=107)
    batch_clean = collate_samples(lags, cal, s, tgt, pad_to=pad_to)

    pred_clean = net_clean(batch_clean.lags, batch_clean.calendar, batch_clean.series_idx)
    loss_clean = masked_l1_loss(pred_clean, batch_clean.target, mask=batch_clean.mask)
    loss_clean.backward()

    # Create dirty batch by directly mutating padded rows
    dirty_lags = batch_clean.lags.clone()
    dirty_cal = batch_clean.calendar.clone()
    dirty_s = batch_clean.series_idx.clone()
    dirty_tgt = batch_clean.target.clone()
    dirty_mask = batch_clean.mask.clone()

    k = pad_to - n
    dirty_lags[n:] = 1e6
    dirty_cal[n:] = -1e6
    dirty_s[n:] = torch.tensor([5, 127] * ((k + 1) // 2), dtype=torch.int64)[:k]
    dirty_tgt[n:] = 1e6

    pred_dirty = net_dirty(dirty_lags, dirty_cal, dirty_s)
    loss_dirty = masked_l1_loss(pred_dirty, dirty_tgt, mask=dirty_mask)
    loss_dirty.backward()

    torch.testing.assert_close(loss_clean, loss_dirty, atol=1e-6, rtol=1e-5)
    for (name, p_clean), (_, p_dirty) in zip(
        net_clean.named_parameters(),
        net_dirty.named_parameters(),
        strict=True,
    ):
        assert p_clean.grad is not None and p_dirty.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(p_clean.grad, p_dirty.grad, atol=1e-6, rtol=1e-5)


def test_gradient_padding_invariance() -> None:
    """Test 8: all 7 parameter gradients match between padded and unpadded batches (atol 1e-6).

    Slots that appear in no real sample have exactly zero gradient in head_weights,
    head_biases, and series_embedding, including slot 0 used by padded rows.
    """
    net_unpad = _make_model(seed=108)
    net_pad = copy.deepcopy(net_unpad)

    n = 6
    k = 8
    # Restrict real series to slots 1 and 2; slots 0, 3..127 appear in NO real sample
    lags, cal, s, tgt = _make_sample_data(n=n, seed=108, series_subset=[1, 2])

    # Unpadded pass
    pred_unpad = net_unpad(lags, cal, s)
    loss_unpad = masked_l1_loss(pred_unpad, tgt, mask=None)
    loss_unpad.backward()

    # Padded pass (pad_to = n + k; padded rows use series_idx 0)
    batch_pad = collate_samples(lags, cal, s, tgt, pad_to=n + k)
    pred_pad = net_pad(batch_pad.lags, batch_pad.calendar, batch_pad.series_idx)
    loss_pad = masked_l1_loss(pred_pad, batch_pad.target, mask=batch_pad.mask)
    loss_pad.backward()

    # Verify all 7 parameter tensors match
    unpad_params = dict(net_unpad.named_parameters())
    pad_params = dict(net_pad.named_parameters())
    assert len(unpad_params) == 7
    assert len(pad_params) == 7

    for name in unpad_params:
        g_unpad = unpad_params[name].grad
        g_pad = pad_params[name].grad
        assert g_unpad is not None and g_pad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(g_unpad, g_pad, atol=1e-6, rtol=1e-5)

    # Slots not in real samples (including slot 0 used by padded rows) must have exactly zero grad
    hw_grad = pad_params["head_weights"].grad
    hb_grad = pad_params["head_biases"].grad
    se_grad = pad_params["series_embedding.weight"].grad
    assert hw_grad is not None and hb_grad is not None and se_grad is not None

    real_slots = {1, 2}
    for slot in [0, 3, 5, 127]:
        assert slot not in real_slots
        assert torch.equal(hw_grad[slot], torch.zeros_like(hw_grad[slot]))
        assert torch.equal(hb_grad[slot], torch.zeros_like(hb_grad[slot]))
        assert torch.equal(se_grad[slot], torch.zeros_like(se_grad[slot]))


def test_fisher_style_invariance() -> None:
    """Test 9: per-sample squared gradients via vmap reduced with masked_mean are invariant."""
    net = _make_model(seed=109)
    n = 6
    k = 5
    lags, cal, s, tgt = _make_sample_data(n=n, seed=109)

    batch_real = collate_samples(lags, cal, s, tgt, pad_to=None)
    batch_pad = collate_samples(lags, cal, s, tgt, pad_to=n + k)

    params = cast(dict[str, torch.Tensor], dict(net.named_parameters()))
    buffers = cast(dict[str, torch.Tensor], dict(net.named_buffers()))

    def single_sample_loss(
        p: dict[str, torch.Tensor],
        l_row: torch.Tensor,
        c_row: torch.Tensor,
        s_row: torch.Tensor,
        y_row: torch.Tensor,
    ) -> torch.Tensor:
        pred = functional_call(
            net,
            (p, buffers),
            (l_row.unsqueeze(0), c_row.unsqueeze(0), s_row.unsqueeze(0)),
        ).squeeze(0)
        return torch.abs(pred - y_row)

    compute_grad = vmap(grad(single_sample_loss), in_dims=(None, 0, 0, 0, 0))
    g_real = compute_grad(
        params,
        batch_real.lags,
        batch_real.calendar,
        batch_real.series_idx,
        batch_real.target,
    )
    g_pad = compute_grad(
        params,
        batch_pad.lags,
        batch_pad.calendar,
        batch_pad.series_idx,
        batch_pad.target,
    )

    for p_name in params:
        f_real = masked_mean(g_real[p_name] ** 2, batch_real.mask)
        f_pad = masked_mean(g_pad[p_name] ** 2, batch_pad.mask)
        torch.testing.assert_close(f_real, f_pad, atol=1e-6, rtol=1e-5)


def test_dropout_padding_invariance() -> None:
    """Verify dropout=0.0 train-mode and dropout=0.1 eval-mode padding invariance.

    Note:
        Train-mode invariance with dropout > 0 does not hold because the random number
        generator (RNG) stream draws masks based on the tensor shape [B, hidden], so a
        padded batch [B+K, hidden] consumes different random values than an unpadded batch.
        In eval mode (used for Fisher pass), dropout is disabled, so invariance strictly holds.
    """
    n = 6
    k = 4
    lags, cal, s, tgt = _make_sample_data(n=n, seed=110)

    # 1. dropout=0.0 in train mode
    net0_unpad = _make_model(dropout=0.0, seed=110, train_mode=True)
    net0_pad = copy.deepcopy(net0_unpad).train()

    p0_unpad = net0_unpad(lags, cal, s)
    loss0_unpad = masked_l1_loss(p0_unpad, tgt, mask=None)
    loss0_unpad.backward()

    batch0_pad = collate_samples(lags, cal, s, tgt, pad_to=n + k)
    p0_pad = net0_pad(batch0_pad.lags, batch0_pad.calendar, batch0_pad.series_idx)
    loss0_pad = masked_l1_loss(p0_pad, batch0_pad.target, mask=batch0_pad.mask)
    loss0_pad.backward()

    torch.testing.assert_close(loss0_unpad, loss0_pad, atol=1e-6, rtol=1e-5)
    for (_name1, p1), (_, p2) in zip(
        net0_unpad.named_parameters(),
        net0_pad.named_parameters(),
        strict=True,
    ):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    # 2. dropout=0.1 in eval mode (Fisher pass mode)
    net1_unpad = _make_model(dropout=0.1, seed=110, train_mode=False)
    net1_pad = copy.deepcopy(net1_unpad).eval()

    p1_unpad = net1_unpad(lags, cal, s)
    loss1_unpad = masked_l1_loss(p1_unpad, tgt, mask=None)
    loss1_unpad.backward()

    batch1_pad = collate_samples(lags, cal, s, tgt, pad_to=n + k)
    p1_pad = net1_pad(batch1_pad.lags, batch1_pad.calendar, batch1_pad.series_idx)
    loss1_pad = masked_l1_loss(p1_pad, batch1_pad.target, mask=batch1_pad.mask)
    loss1_pad.backward()

    torch.testing.assert_close(loss1_unpad, loss1_pad, atol=1e-6, rtol=1e-5)
    for (_name1, p1), (_, p2) in zip(
        net1_unpad.named_parameters(),
        net1_pad.named_parameters(),
        strict=True,
    ):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)


def test_all_false_mask() -> None:
    """Test 11: all-False mask gives 0.0 loss, zero grads, no NaN, and zeros in masked_mean."""
    net = _make_model(seed=111)
    n = 6
    lags, cal, s, tgt = _make_sample_data(n=n, seed=111)
    mask = torch.zeros(n, dtype=torch.bool)

    pred = net(lags, cal, s)
    loss = masked_l1_loss(pred, tgt, mask=mask)

    assert loss.item() == 0.0
    assert not torch.isnan(loss)
    loss.backward()

    for name, p in net.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert not torch.isnan(p.grad).any(), f"NaN in grad for {name}"
        assert torch.equal(p.grad, torch.zeros_like(p.grad)), f"Non-zero grad for {name}"

    # masked_mean with all-False mask returns exact zeros
    values_2d = torch.randn(n, 4)
    out_2d = masked_mean(values_2d, mask)
    assert torch.equal(out_2d, torch.zeros(4, dtype=torch.float32))

    values_1d = torch.randn(n)
    out_1d = masked_mean(values_1d, mask)
    assert torch.equal(out_1d, torch.tensor(0.0, dtype=torch.float32))


def test_nan_safety_in_loss() -> None:
    """Test 12: NaN and inf in mask-False rows do not leak (forward only), huge errors ignored."""
    pred = torch.tensor([1.0, 2.0, float("nan"), float("inf")], dtype=torch.float32)
    target = torch.tensor([1.5, 2.5, 0.0, 0.0], dtype=torch.float32)
    mask = torch.tensor([True, True, False, False], dtype=torch.bool)

    loss = masked_l1_loss(pred, target, mask=mask)
    assert torch.isfinite(loss).item() is True
    # (abs(1.0 - 1.5) + abs(2.0 - 2.5)) / 2 = 1.0 / 2 = 0.5
    assert loss.item() == pytest.approx(0.5)

    # Huge finite error in mask-False rows does not change the result
    pred_huge = torch.tensor([1.0, 2.0, 1e12, -1e12], dtype=torch.float32)
    loss_huge = masked_l1_loss(pred_huge, target, mask=mask)
    assert torch.equal(loss, loss_huge)


def test_masked_mean_nan_inf_safety_and_gradients() -> None:
    """Test A: masked_mean NaN/inf safety across 1D/2D/3D tensors and autograd gradients."""
    # 1. 1D values: B=4, 2 valid rows, 2 invalid rows with NaN and inf
    v1 = torch.tensor([2.0, 4.0, float("nan"), float("inf")], requires_grad=True)
    m1 = torch.tensor([True, True, False, False], dtype=torch.bool)
    res1 = masked_mean(v1, m1)
    assert res1.item() == 3.0  # (2.0 + 4.0) / 2
    res1.backward()
    assert v1.grad is not None
    assert torch.isfinite(v1.grad).all()
    assert v1.grad[2].item() == 0.0
    assert v1.grad[3].item() == 0.0
    torch.testing.assert_close(v1.grad, torch.tensor([0.5, 0.5, 0.0, 0.0]))

    # 2. 2D values [B, 2]: B=4, 2 valid rows, 2 invalid rows
    v2 = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [float("nan"), float("inf")],
            [float("inf"), float("nan")],
        ],
        requires_grad=True,
    )
    m2 = torch.tensor([True, True, False, False], dtype=torch.bool)
    res2 = masked_mean(v2, m2)
    expected2 = torch.tensor([2.0, 3.0])  # mean of [1, 2] and [3, 4]
    torch.testing.assert_close(res2, expected2)
    res2.sum().backward()
    assert v2.grad is not None
    assert torch.isfinite(v2.grad).all()
    expected_grad2 = torch.tensor(
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    torch.testing.assert_close(v2.grad, expected_grad2)
    assert (v2.grad[2:] == 0.0).all()

    # 3. 3D values [B, 2, 3]: B=3, 2 valid rows, 1 invalid row
    v3 = torch.tensor(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
            [
                [float("nan"), float("inf"), float("nan")],
                [float("inf"), float("nan"), float("inf")],
            ],
        ],
        requires_grad=True,
    )
    m3 = torch.tensor([True, True, False], dtype=torch.bool)
    res3 = masked_mean(v3, m3)
    expected3 = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    torch.testing.assert_close(res3, expected3)
    res3.sum().backward()
    assert v3.grad is not None
    assert torch.isfinite(v3.grad).all()
    expected_grad3 = torch.tensor(
        [
            [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    torch.testing.assert_close(v3.grad, expected_grad3)
    assert (v3.grad[2] == 0.0).all()


def test_masked_l1_loss_gradient_nan_safety() -> None:
    """Test B: masked_l1_loss gradient NaN safety in masked rows and sign()/count in valid rows."""
    pred = torch.tensor(
        [3.0, 1.0, float("nan"), float("inf")],
        requires_grad=True,
        dtype=torch.float32,
    )
    target = torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=torch.float32)
    mask = torch.tensor([True, True, False, False], dtype=torch.bool)

    loss = masked_l1_loss(pred, target, mask=mask)
    loss.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[2].item() == 0.0
    assert pred.grad[3].item() == 0.0

    # sign(3.0 - 1.0) / 2 = +0.5; sign(1.0 - 2.0) / 2 = -0.5
    expected_grad = torch.sign(pred[:2] - target[:2]) / 2.0
    torch.testing.assert_close(pred.grad[:2], expected_grad)
    torch.testing.assert_close(pred.grad, torch.tensor([0.5, -0.5, 0.0, 0.0]))


def test_masked_l1_loss_input_validation() -> None:
    """Test C: input validation checks and error messages for masked_l1_loss."""
    pred = torch.randn(4)
    target = torch.randn(4)

    # Int mask
    with pytest.raises(BatchDtypeError, match=r"mask must have dtype torch.bool"):
        masked_l1_loss(pred, target, mask=torch.ones(4, dtype=torch.int32))

    # Float mask
    with pytest.raises(BatchDtypeError, match=r"mask must have dtype torch.bool"):
        masked_l1_loss(pred, target, mask=torch.ones(4, dtype=torch.float32))

    # Rank-2 mask
    with pytest.raises(ValueError, match=r"mask must be rank 1"):
        masked_l1_loss(pred, target, mask=torch.ones((4, 1), dtype=torch.bool))

    # Pred batch 4 vs mask batch 1
    with pytest.raises(ValueError, match=r"Batch dimension mismatch: pred has 4, mask has 1"):
        masked_l1_loss(pred, target, mask=torch.ones(1, dtype=torch.bool))

    # Pred [4] vs target [4, 1]
    with pytest.raises(ValueError, match=r"target must be rank 1"):
        masked_l1_loss(pred, target.unsqueeze(-1))

    # Rank-2 pred
    with pytest.raises(ValueError, match=r"pred must be rank 1"):
        masked_l1_loss(pred.unsqueeze(-1), target)


def test_masked_mean_input_validation() -> None:
    """Test D: input validation checks and error messages for masked_mean."""
    v = torch.randn(4, 2)

    # Int mask
    with pytest.raises(BatchDtypeError, match=r"mask must have dtype torch.bool"):
        masked_mean(v, torch.ones(4, dtype=torch.int32))

    # Float mask
    with pytest.raises(BatchDtypeError, match=r"mask must have dtype torch.bool"):
        masked_mean(v, torch.ones(4, dtype=torch.float32))

    # Rank-2 mask
    with pytest.raises(ValueError, match=r"mask must be rank 1"):
        masked_mean(v, torch.ones((4, 1), dtype=torch.bool))

    # Values batch != mask batch
    with pytest.raises(ValueError, match=r"Batch dimension mismatch: values has 4, mask has 2"):
        masked_mean(v, torch.ones(2, dtype=torch.bool))

    # 0-dim values
    with pytest.raises(ValueError, match=r"values must have at least 1 dimension"):
        masked_mean(torch.tensor(1.0), torch.ones(1, dtype=torch.bool))

    # Non-tensor inputs
    with pytest.raises(TypeError, match=r"values must be a torch.Tensor"):
        masked_mean([1.0, 2.0], torch.ones(2, dtype=torch.bool))  # type: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r"mask must be a torch.Tensor"):
        masked_mean(torch.randn(2), [True, True])  # type: ignore[reportArgumentType]


def test_sample_batch_direct_construction_validation() -> None:
    """Test E: SampleBatch direct construction validations and properties."""
    lags = torch.randn(4, LAG_WINDOW, dtype=torch.float32)
    calendar = torch.randn(4, CALENDAR_DIM, dtype=torch.float32)
    series_idx = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    target = torch.randn(4, dtype=torch.float32)
    mask = torch.ones(4, dtype=torch.bool)

    # Wrong dtypes for each field
    with pytest.raises(BatchDtypeError, match=r"lags must have dtype torch.float32"):
        SampleBatch(lags.to(torch.float64), calendar, series_idx, target, mask)

    with pytest.raises(BatchDtypeError, match=r"calendar must have dtype torch.float32"):
        SampleBatch(lags, calendar.to(torch.float64), series_idx, target, mask)

    with pytest.raises(BatchDtypeError, match=r"target must have dtype torch.float32"):
        SampleBatch(lags, calendar, series_idx, target.to(torch.float64), mask)

    with pytest.raises(BatchDtypeError, match=r"series_idx must have dtype torch.int64"):
        SampleBatch(lags, calendar, series_idx.to(torch.int32), target, mask)

    # Mismatched batch sizes in each field
    with pytest.raises(ValueError, match=r"Batch size mismatch: lags has B=4, calendar has B=3"):
        SampleBatch(lags, calendar[:3], series_idx, target, mask)

    with pytest.raises(ValueError, match=r"Batch size mismatch: lags has B=4, series_idx has B=3"):
        SampleBatch(lags, calendar, series_idx[:3], target, mask)

    with pytest.raises(ValueError, match=r"Batch size mismatch: lags has B=4, target has B=3"):
        SampleBatch(lags, calendar, series_idx, target[:3], mask)

    with pytest.raises(ValueError, match=r"Batch size mismatch: lags has B=4, mask has B=3"):
        SampleBatch(lags, calendar, series_idx, target, mask[:3])

    # Negative series_idx
    with pytest.raises(ValueError, match=r"series_idx must not contain negative values"):
        SampleBatch(
            lags,
            calendar,
            torch.tensor([0, -1, 2, 3], dtype=torch.int64),
            target,
            mask,
        )

    # Non-tensor field
    with pytest.raises(TypeError, match=r"lags must be a torch.Tensor"):
        SampleBatch([[1.0] * LAG_WINDOW] * 4, calendar, series_idx, target, mask)  # type: ignore[reportArgumentType]

    # Frozen dataclass check
    batch = SampleBatch(lags, calendar, series_idx, target, mask)
    with pytest.raises(dataclasses.FrozenInstanceError):
        batch.lags = torch.randn(4, LAG_WINDOW)  # type: ignore[reportGeneralTypeIssues]

    # batch_size property
    assert batch.batch_size == 4


def test_collate_samples_validation_and_memory_isolation() -> None:
    """Test F: collate_samples memory isolation, type safety, and edge-case handling."""
    lags_in = torch.randn(4, LAG_WINDOW, dtype=torch.float32)
    cal_in = torch.randn(4, CALENDAR_DIM, dtype=torch.float32)
    series_in = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    target_in = torch.randn(4, dtype=torch.float32)

    l_orig = lags_in.clone()
    c_orig = cal_in.clone()
    s_orig = series_in.clone()
    t_orig = target_in.clone()

    # 1. Memory isolation in pad_to=None path
    batch_none = collate_samples(lags_in, cal_in, series_in, target_in, pad_to=None)
    assert batch_none.lags.data_ptr() != lags_in.data_ptr()
    assert batch_none.calendar.data_ptr() != cal_in.data_ptr()
    assert batch_none.series_idx.data_ptr() != series_in.data_ptr()
    assert batch_none.target.data_ptr() != target_in.data_ptr()

    # In-place mutations on inputs do NOT affect collated batch
    lags_in.add_(100.0)
    cal_in.fill_(-99.0)
    series_in.add_(10)
    target_in.zero_()

    torch.testing.assert_close(batch_none.lags, l_orig)
    torch.testing.assert_close(batch_none.calendar, c_orig)
    torch.testing.assert_close(batch_none.series_idx, s_orig)
    torch.testing.assert_close(batch_none.target, t_orig)

    # 2. Memory isolation in padded path
    l_fresh = l_orig.clone()
    batch_pad = collate_samples(l_fresh, c_orig, s_orig, t_orig, pad_to=8)
    assert batch_pad.lags.data_ptr() != l_fresh.data_ptr()
    l_fresh.add_(50.0)
    torch.testing.assert_close(batch_pad.lags[:4], l_orig)

    # 3. float series_idx raises TypeError
    with pytest.raises(TypeError, match=r"series_idx must have an integer dtype"):
        collate_samples(l_orig, c_orig, torch.tensor([1.0, 2.0, 3.0, 4.0]), t_orig)

    with pytest.raises(TypeError, match=r"series_idx must have an integer dtype"):
        collate_samples(
            l_orig,
            c_orig,
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            t_orig,
        )

    # 4. bool series_idx raises TypeError
    with pytest.raises(TypeError, match=r"series_idx must have an integer dtype"):
        collate_samples(l_orig, c_orig, torch.tensor([True, False, True, False]), t_orig)

    with pytest.raises(TypeError, match=r"series_idx must have an integer dtype"):
        collate_samples(
            l_orig,
            c_orig,
            np.array([True, False, True, False], dtype=bool),
            t_orig,
        )

    # 5. Negative series_idx raises ValueError
    with pytest.raises(ValueError, match=r"series_idx must not contain negative values"):
        collate_samples(l_orig, c_orig, torch.tensor([1, -2, 3, 4], dtype=torch.int64), t_orig)

    # 6. pad_to as float or bool raises TypeError
    with pytest.raises(TypeError, match=r"pad_to must be None or a plain int"):
        collate_samples(l_orig, c_orig, s_orig, t_orig, pad_to=8.0)  # type: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r"pad_to must be None or a plain int"):
        collate_samples(l_orig, c_orig, s_orig, t_orig, pad_to=True)  # type: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r"pad_to must be None or a plain int"):
        collate_samples(l_orig, c_orig, s_orig, t_orig, pad_to=False)  # type: ignore[reportArgumentType]

    # 7. N == 0 with pad_to=None raises ValueError matching spec message
    empty_l = torch.empty((0, LAG_WINDOW), dtype=torch.float32)
    empty_c = torch.empty((0, CALENDAR_DIM), dtype=torch.float32)
    empty_s = torch.empty((0,), dtype=torch.int64)
    empty_t = torch.empty((0,), dtype=torch.float32)

    with pytest.raises(ValueError, match=r"Batch size N must be >= 1 when pad_to is None"):
        collate_samples(empty_l, empty_c, empty_s, empty_t, pad_to=None)

    # 8. N == 0 with pad_to=0 raises ValueError
    with pytest.raises(ValueError, match=r"pad_to .* must be >= 1"):
        collate_samples(empty_l, empty_c, empty_s, empty_t, pad_to=0)

    # 9. int32 series_idx input is accepted and converted to int64
    s_int32 = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    batch_int32 = collate_samples(l_orig, c_orig, s_int32, t_orig)
    assert batch_int32.series_idx.dtype == torch.int64
    torch.testing.assert_close(batch_int32.series_idx, s_orig)


def test_masked_l1_loss_mask_none_delegation_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test G: masked_l1_loss delegates to F.l1_loss once when mask=None, never when mask given."""
    pred = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    target = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float32)
    mask = torch.tensor([True, True, True], dtype=torch.bool)
    sentinel = torch.tensor(-12345.678, dtype=torch.float32)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def mock_l1_loss(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        calls.append((p, t))
        return sentinel

    monkeypatch.setattr("driftcl.models.batching.F.l1_loss", mock_l1_loss)

    # 1. With mask=None: called exactly once, returns sentinel
    res_none = masked_l1_loss(pred, target, mask=None)
    assert len(calls) == 1
    assert calls[0][0] is pred
    assert calls[0][1] is target
    assert res_none is sentinel

    # 2. With mask given: F.l1_loss is NOT called
    res_masked = masked_l1_loss(pred, target, mask=mask)
    assert len(calls) == 1
    assert res_masked is not sentinel


def test_masked_l1_loss_shape_mismatch() -> None:
    """Test H: pred vs target shape mismatches raise ValueError with and without mask."""
    pred = torch.randn(4)
    target_3 = torch.randn(3)
    target_1 = torch.randn(1)
    mask = torch.ones(4, dtype=torch.bool)

    # pred [4] vs target [3]
    with pytest.raises(ValueError, match="Shape mismatch"):
        masked_l1_loss(pred, target_3, mask=None)
    with pytest.raises(ValueError, match="Shape mismatch"):
        masked_l1_loss(pred, target_3, mask=mask)

    # pred [4] vs target [1] (silent broadcast case)
    with pytest.raises(ValueError, match="Shape mismatch"):
        masked_l1_loss(pred, target_1, mask=None)
    with pytest.raises(ValueError, match="Shape mismatch"):
        masked_l1_loss(pred, target_1, mask=mask)


def test_masked_l1_loss_all_false_mask_with_nan_pred() -> None:
    """Test I: all-False mask with NaN/inf in pred gives 0.0 loss and finite zero gradients."""
    pred = torch.tensor(
        [1.0, float("nan"), float("inf"), -float("inf")],
        requires_grad=True,
        dtype=torch.float32,
    )
    target = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    mask = torch.zeros(4, dtype=torch.bool)

    loss = masked_l1_loss(pred, target, mask=mask)
    assert not torch.isnan(loss)
    assert loss.item() == 0.0

    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert torch.equal(pred.grad, torch.zeros_like(pred.grad))


def test_masked_l1_loss_rejects_non_tensor_mask() -> None:
    """Test J: passing a Python list as mask raises TypeError."""
    pred = torch.randn(4)
    target = torch.randn(4)
    mask_list = [True, True, False, False]
    with pytest.raises(TypeError, match="mask must be a torch.Tensor"):
        masked_l1_loss(pred, target, mask=mask_list)  # type: ignore[reportArgumentType]


def test_collate_series_idx_integer_kinds() -> None:
    """Test K: integer kind acceptance and float/bool/complex rejection for series_idx."""
    lags = torch.randn(4, LAG_WINDOW, dtype=torch.float32)
    cal = torch.randn(4, CALENDAR_DIM, dtype=torch.float32)
    target = torch.randn(4, dtype=torch.float32)
    expected_s = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

    # 1. Accepted integer kinds (torch and numpy): int8, uint8, int16, int32, int64
    torch_int_dtypes = [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]
    for dt in torch_int_dtypes:
        s_t = torch.tensor([0, 1, 2, 3], dtype=dt)
        batch = collate_samples(lags, cal, s_t, target)
        assert batch.series_idx.dtype == torch.int64
        assert torch.equal(batch.series_idx, expected_s)

    np_int_dtypes = [np.int8, np.uint8, np.int16, np.int32, np.int64]
    for np_dt in np_int_dtypes:
        s_np = np.array([0, 1, 2, 3], dtype=np_dt)
        batch = collate_samples(lags, cal, s_np, target)
        assert batch.series_idx.dtype == torch.int64
        assert torch.equal(batch.series_idx, expected_s)

    # 2. Rejected kinds: float16, float32, float64, bool, complex64
    torch_bad_dtypes = [
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bool,
        torch.complex64,
    ]
    for dt in torch_bad_dtypes:
        s_bad_t = torch.tensor([0, 1, 2, 3], dtype=dt)
        with pytest.raises(TypeError, match="series_idx must have an integer dtype"):
            collate_samples(lags, cal, s_bad_t, target)

    np_bad_dtypes = [
        np.float16,
        np.float32,
        np.float64,
        np.bool_,
        np.complex64,
    ]
    for np_dt in np_bad_dtypes:
        s_bad_np = np.array([0, 1, 2, 3], dtype=np_dt)
        with pytest.raises(TypeError, match="series_idx must have an integer dtype"):
            collate_samples(lags, cal, s_bad_np, target)


def test_masked_mean_all_false_mask_with_non_finite_values() -> None:
    """Test masked_mean returns zeros and zero grads with all-False mask and non-finite values."""
    mask = torch.zeros(4, dtype=torch.bool)

    # 1. Shape [4]
    v1 = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), 10.0],
        requires_grad=True,
        dtype=torch.float32,
    )
    res1 = masked_mean(v1, mask)
    assert not torch.isnan(res1)
    assert torch.equal(res1, torch.zeros(v1.shape[1:], dtype=torch.float32))
    res1.sum().backward()
    assert v1.grad is not None
    assert torch.isfinite(v1.grad).all()
    assert torch.equal(v1.grad, torch.zeros_like(v1.grad))

    # 2. Shape [4, 2]
    v2 = torch.tensor(
        [
            [float("nan"), 1.0],
            [2.0, float("inf")],
            [float("-inf"), 3.0],
            [4.0, float("nan")],
        ],
        requires_grad=True,
        dtype=torch.float32,
    )
    res2 = masked_mean(v2, mask)
    assert not torch.isnan(res2).any()
    assert torch.equal(res2, torch.zeros(v2.shape[1:], dtype=torch.float32))
    res2.sum().backward()
    assert v2.grad is not None
    assert torch.isfinite(v2.grad).all()
    assert torch.equal(v2.grad, torch.zeros_like(v2.grad))

    # 3. Shape [4, 2, 3]
    v3 = torch.tensor(
        [
            [[float("nan"), 1.0, 2.0], [3.0, 4.0, 5.0]],
            [[6.0, float("inf"), 7.0], [8.0, 9.0, 10.0]],
            [[11.0, 12.0, float("-inf")], [13.0, 14.0, 15.0]],
            [[16.0, 17.0, 18.0], [19.0, float("nan"), 20.0]],
        ],
        requires_grad=True,
        dtype=torch.float32,
    )
    res3 = masked_mean(v3, mask)
    assert not torch.isnan(res3).any()
    assert torch.equal(res3, torch.zeros(v3.shape[1:], dtype=torch.float32))
    res3.sum().backward()
    assert v3.grad is not None
    assert torch.isfinite(v3.grad).all()
    assert torch.equal(v3.grad, torch.zeros_like(v3.grad))
