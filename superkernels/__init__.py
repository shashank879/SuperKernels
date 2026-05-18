"""SuperKernels: high-performance CUDA kernels with PyTorch and JAX bindings."""

from superkernels import _C

__version__ = _C.__version__

__all__ = ["_C", "__version__"]
