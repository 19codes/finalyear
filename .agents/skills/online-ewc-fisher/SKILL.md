---
name: online-ewc-fisher
description: Use when implementing or reviewing online EWC, the diagonal empirical Fisher (per-sample gradients with torch.func), masked batching, or the lambda ablation for the shared-backbone forecaster.
---

# Online EWC with per-sample Fisher (shared backbone only)

Spec refs: 6.3, 6.3.1, 6.3.2, Objective 3. Rules: `.agents/rules/03-ml-invariants.md` items 10-16.

## When to use this skill
- Writing `src/driftcl/cl/fisher.py`, `ewc.py`, `replay.py`
- Reviewing any change that touches the loss, the collate function, or the Fisher computation

## Design in one paragraph
Model = shared backbone + per-series heads (embedding/head table with reserved spare slots).
EWC penalty applies to backbone parameters only. After each task (a drift-triggered retrain), compute
the diagonal empirical Fisher on replay + new-task samples, merge it into the running Fisher with decay,
and store the end-of-task backbone parameters as the anchor.

## Per-sample Fisher pattern (verify with the tests before trusting it)
```python
import torch
from torch.func import functional_call, vmap, grad

def fisher_diag(model, backbone_names, xs, ys, masks):
    """xs: [N,T,F], ys: [N,T], masks: [N,T] bool (True = real timestep). Returns {name: tensor}."""
    params = {n: p.detach() for n, p in model.named_parameters() if n in backbone_names}
    buffers = {n: b.detach() for n, b in model.named_buffers()}

    def sample_loss(p, x, y, m):
        pred = functional_call(model, ({**p}, buffers), (x.unsqueeze(0),)).squeeze(0)  # [T]
        mf = m.to(pred.dtype)
        return (mf * (pred - y) ** 2).sum() / mf.sum().clamp(min=1.0)

    g = vmap(grad(sample_loss), in_dims=(None, 0, 0, 0))(params, xs, ys, masks)
    return {n: (gi ** 2).mean(dim=0) for n, gi in g.items()}
```
Notes: the model's forward must accept the same mask path used in training; the head for each sample's
series must be selected inside the forward (series id is part of the input). Put the mask-building in
ONE collate function shared by training, replay and Fisher.

## Online update rule
```
F_running = gamma * F_running + F_task          # gamma in (0,1], config value
theta_anchor = backbone params at end of task
penalty = 0.5 * lambda * sum_i F_running[i] * (theta[i] - theta_anchor[i])**2
```

## Checklist before declaring done
- [ ] Test: vmap Fisher equals a manual per-sample loop on a tiny model (atol 1e-6)
- [ ] Test: changing values in padded positions does not change loss, grads, or Fisher
- [ ] Test: heads are not in the penalty; new-series slots have no Fisher entry
- [ ] Lambda grid ablation (at least 4 values incl. 0) logged to MLflow with retention + adaptation
- [ ] Per-series (no shared backbone) variant exists to separate "sharing helps" from "EWC helps"
- [ ] Magnitude-scaled lambda uses the FROZEN pre-trigger residual std and falls back to static lambda
      when history is too short

## Common mistakes
- Squaring a batch-mean gradient and calling it the Fisher
- Letting padded zeros flow through the loss
- Penalizing per-series heads (defeats adaptation)
- Computing Fisher with the drifted series' stale pre-boundary data in the replay set
- Using the rolling (anomaly-contaminated) std to normalize the lambda heuristic
