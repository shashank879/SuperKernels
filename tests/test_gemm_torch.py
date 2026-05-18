"""Numerical parity tests: SuperKernels GEMM vs torch.matmul."""

from __future__ import annotations

import pytest
import torch

from superkernels.torch_ops import gemm
from tests.conftest import gemm_tolerance

pytestmark = pytest.mark.gpu


VARIANTS = ["naive", "shared", "vectorized"]
SHAPES = [
    (32, 32, 32),
    (64, 128, 64),
    (128, 64, 256),
    (127, 65, 129),    # non-power-of-two on all dims
    (256, 256, 256),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("M,K,N", SHAPES)
def test_gemm_matches_torch(variant: str, M: int, K: int, N: int):
    if variant == "vectorized" and N % 4 != 0:
        pytest.skip("vectorized requires N % 4 == 0")

    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.float32, device="cuda")
    B = torch.randn(K, N, dtype=torch.float32, device="cuda")

    expected = A @ B
    actual   = gemm(A, B, variant=variant)

    rtol, atol = gemm_tolerance(K)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_gemm_out_kwarg():
    torch.manual_seed(0)
    A = torch.randn(64, 64, dtype=torch.float32, device="cuda")
    B = torch.randn(64, 64, dtype=torch.float32, device="cuda")
    out = torch.empty(64, 64, dtype=torch.float32, device="cuda")
    returned = gemm(A, B, variant="shared", out=out)
    assert returned.data_ptr() == out.data_ptr()


def test_gemm_rejects_wrong_dtype():
    A = torch.randn(8, 8, dtype=torch.float64, device="cuda")
    B = torch.randn(8, 8, dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="float32"):
        gemm(A, B)


def test_gemm_rejects_shape_mismatch():
    A = torch.randn(8, 16, dtype=torch.float32, device="cuda")
    B = torch.randn(8, 16, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="Shape mismatch"):
        gemm(A, B)
