"""Seed and isolated CPU RNG utilities for deterministic experiments (Slice 3a)."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch CPU RNGs and configure deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  # Intentionally seed legacy NumPy global RNG
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)


def make_fit_generator(seed: int, fit_index: int) -> torch.Generator:
    """Build an isolated CPU torch.Generator deterministically from `(seed, fit_index)`.

    Uses SHA-256 over the pair rather than touching global Python/NumPy/Torch RNGs so
    unrelated global draws never shift training initialization or batch shuffling.
    """
    if fit_index < 0:
        raise ValueError(f"fit_index ({fit_index}) must be >= 0")
    digest = hashlib.sha256(f"{seed}:{fit_index}".encode("ascii")).digest()
    sub_seed = int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**63 - 1)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sub_seed)
    return gen
