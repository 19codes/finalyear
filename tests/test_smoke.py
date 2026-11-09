"""Smoke test: the package imports and the per-sample-gradient machinery exists."""

import pytest


def test_package_imports() -> None:
    import driftcl  # noqa: F401


def test_torch_func_available() -> None:
    torch = pytest.importorskip("torch")
    from torch.func import functional_call, grad, vmap  # noqa: F401

    assert int(torch.__version__.split(".")[0]) >= 2
