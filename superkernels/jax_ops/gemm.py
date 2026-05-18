"""JAX adapter for SuperKernels GEMM using jax.ffi.

This adapter calls into our CUDA kernel directly via JAX's foreign function
interface — no host roundtrip, JIT-compatible, stream-aware.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from superkernels import _C

if not getattr(_C, "HAS_JAX_FFI", False):
    raise ImportError(
        "SuperKernels was built without JAX FFI support. Ensure JAX is "
        "installed before building, then reinstall: "
        "`pip install -e . --no-deps --force-reinstall`."
    )

_VARIANT_MAP = {
    "naive":      int(_C.gemm.Variant.Naive.value),
    "shared":     int(_C.gemm.Variant.Shared.value),
    "vectorized": int(_C.gemm.Variant.Vectorized.value),
}

# Register the FFI target with JAX once at module import time.
jax.ffi.register_ffi_target(
    "superkernels_gemm_f32",
    _C.gemm.jax_ffi_handler(),
    platform="CUDA",
)


def gemm(A: jax.Array, B: jax.Array, variant: str = "vectorized") -> jax.Array:
    """Compute ``A @ B`` using a SuperKernels GEMM variant via jax.ffi.

    Args:
        A: ``[M, K]`` float32 JAX array on a CUDA device.
        B: ``[K, N]`` float32 JAX array on a CUDA device.
        variant: One of ``"naive"``, ``"shared"``, ``"vectorized"``.

    Returns:
        ``[M, N]`` float32 array on the same device.
    """
    if variant not in _VARIANT_MAP:
        raise ValueError(
            f"Unknown variant {variant!r}. Choose from {sorted(_VARIANT_MAP)}."
        )
    if A.dtype != jnp.float32 or B.dtype != jnp.float32:
        raise ValueError("A and B must be float32")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2-D")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"Shape mismatch: A {A.shape}, B {B.shape}")

    M, _ = A.shape
    _, N = B.shape

    out_type = jax.ShapeDtypeStruct((M, N), jnp.float32)

    call = jax.ffi.ffi_call("superkernels_gemm_f32", out_type)
    return call(A, B, variant=np.int32(_VARIANT_MAP[variant]))
