"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import pytest

# Numerical tolerance: f32 accumulation of K terms drifts; rtol scales with K.
def gemm_tolerance(K: int) -> tuple[float, float]:
    """Return (rtol, atol) for an f32 GEMM with inner dim K."""
    return (1e-3, 1e-3 * K**0.5)


@pytest.fixture(scope="session")
def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def pytest_collection_modifyitems(config, items):
    """Skip GPU tests if no CUDA available."""
    import torch
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="No CUDA device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
