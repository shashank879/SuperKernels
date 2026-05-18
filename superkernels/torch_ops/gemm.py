"""PyTorch adapter for the SuperKernels GEMM kernels."""

from __future__ import annotations

import torch

from superkernels import _C

_VARIANT_MAP = {
    "naive":      _C.gemm.Variant.Naive,
    "shared":     _C.gemm.Variant.Shared,
    "vectorized": _C.gemm.Variant.Vectorized,
}


def gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    variant: str = "vectorized",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``A @ B`` using a SuperKernels GEMM variant.

    Args:
        A: ``[M, K]`` float32 CUDA tensor, contiguous.
        B: ``[K, N]`` float32 CUDA tensor, contiguous.
        variant: One of ``"naive"``, ``"shared"``, ``"vectorized"``.
        out: Optional pre-allocated ``[M, N]`` output tensor. If ``None``,
            one is allocated.

    Returns:
        ``[M, N]`` float32 tensor on the same CUDA device as the inputs.
    """
    if variant not in _VARIANT_MAP:
        raise ValueError(
            f"Unknown variant {variant!r}. Choose from {sorted(_VARIANT_MAP)}."
        )

    for name, t in (("A", A), ("B", B)):
        if not t.is_cuda:
            raise ValueError(f"{name} must be on a CUDA device")
        if t.dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {t.dtype}")
        if t.dim() != 2:
            raise ValueError(f"{name} must be 2-D, got shape {tuple(t.shape)}")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous (call .contiguous())")

    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(f"Shape mismatch: A is [{M}, {K}], B is [{K2}, {N}]")

    if out is None:
        out = torch.empty((M, N), dtype=torch.float32, device=A.device)
    else:
        if out.shape != (M, N) or out.dtype != torch.float32 or not out.is_cuda:
            raise ValueError("out has wrong shape/dtype/device")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")

    stream_handle = torch.cuda.current_stream(A.device).cuda_stream

    _C.gemm.gemm_f32(A, B, out, int(_VARIANT_MAP[variant].value), stream_handle)
    return out
