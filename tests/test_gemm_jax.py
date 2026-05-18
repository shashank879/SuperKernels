"""Numerical parity tests: SuperKernels GEMM vs jnp.matmul."""

from __future__ import annotations

import pytest

jax     = pytest.importorskip("jax")
jnp     = pytest.importorskip("jax.numpy")

from superkernels.jax_ops import gemm
from tests.conftest import gemm_tolerance

pytestmark = pytest.mark.gpu


VARIANTS = ["naive", "shared", "vectorized"]
SHAPES = [
    (32, 32, 32),
    (64, 128, 64),
    (128, 64, 256),
    (127, 65, 129),
    (256, 256, 256),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("M,K,N", SHAPES)
def test_gemm_matches_jax(variant: str, M: int, K: int, N: int):
    if variant == "vectorized" and N % 4 != 0:
        pytest.skip("vectorized requires N % 4 == 0")

    key = jax.random.PRNGKey(0)
    kA, kB = jax.random.split(key)
    A = jax.random.normal(kA, (M, K), dtype=jnp.float32)
    B = jax.random.normal(kB, (K, N), dtype=jnp.float32)

    expected = jnp.matmul(A, B, precision=jax.lax.Precision.HIGHEST)
    actual   = gemm(A, B, variant=variant)

    rtol, atol = gemm_tolerance(K)
    assert jnp.allclose(actual, expected, rtol=rtol, atol=atol), (
        f"Max abs diff: {jnp.max(jnp.abs(actual - expected))}"
    )
