# SuperKernels

High-performance CUDA kernels with PyTorch and JAX bindings.

SuperKernels is a learning-by-building project that implements common GPU
kernels from scratch, profiles them rigorously, and documents the
optimization journey. The goal is to develop and demonstrate practical
GPU performance engineering — understanding *why* a kernel is fast or
slow, not just whether it produces the right answer.

## Status

Early development. Currently implements:

- **GEMM** (general matrix multiplication, float32):
  - Naive — one thread per output element, no shared memory.
  - Shared-memory tiled — square tiles, scalar loads.
  - Shared-memory + vectorized — `float4` loads/stores on aligned rows.

Each kernel is callable from both PyTorch and JAX via a single underlying
C++/CUDA implementation. The bindings layer uses
[nanobind](https://github.com/wjakob/nanobind) for the PyTorch path and
[`jax.ffi`](https://docs.jax.dev/en/latest/ffi.html) for the JAX path —
neither framework owns the kernel.

## Setup

The supported development environment is the included Docker image
(CUDA 12.5, Python 3.10, virtualenv robust to bind-mounted user homes).

```bash
# Build the dev image
docker build \
  --build-arg USERNAME=$(whoami) \
  --build-arg USER_UID=$(id -u) \
  -t superkernels:dev .

# Run with GPU and the project bind-mounted
docker run --rm -it --gpus all \
  -v "$(pwd):/home/$(whoami)/SuperKernels" \
  superkernels:dev

# Inside the container
pip install -e . --no-deps --no-build-isolation
pytest tests/ -v
```

## Usage

```python
# PyTorch
import torch
from superkernels.torch_ops import gemm

A = torch.randn(256, 128, dtype=torch.float32, device="cuda")
B = torch.randn(128, 256, dtype=torch.float32, device="cuda")
C = gemm(A, B, variant="vectorized")  # or "naive", "shared"
```

```python
# JAX
import jax
import jax.numpy as jnp
from superkernels.jax_ops import gemm

A = jax.random.normal(jax.random.PRNGKey(0), (256, 128), dtype=jnp.float32)
B = jax.random.normal(jax.random.PRNGKey(1), (128, 256), dtype=jnp.float32)
C = gemm(A, B, variant="vectorized")
```

## Project layout

```
csrc/                  C++/CUDA extension source
  bindings/            nanobind aggregator (one line per op)
  common/              shared utilities (error checking, etc.)
  gemm/                GEMM kernels, host launcher, PyTorch + JAX bindings
superkernels/          Python package
  torch_ops/           PyTorch adapters
  jax_ops/             JAX adapters via jax.ffi
tests/                 Numerical parity tests vs torch.matmul / jnp.matmul
docs/                  Optimization-journey writeups (in progress)
```

## Hardware

Developed on NVIDIA RTX A5000 (Ampere, sm_86). Compatible with any
CUDA-capable NVIDIA GPU; target additional architectures with:

```bash
pip install -e . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="86;89;90"
```

## Roadmap

- [x] GEMM kernels (naive / shared / vectorized) + PyTorch + JAX bindings
- [x] Numerical parity tests
- [ ] nvbench-based microbenchmark harness
- [ ] Nsight Compute profiling scripts and roofline plots
- [ ] First optimization-journey writeup: GEMM
- [ ] Reduction, softmax, layernorm kernels
- [ ] FP16 / BF16 / TF32 variants
- [ ] Fused attention kernels

## License

Apache-2.0. See [LICENSE](LICENSE).