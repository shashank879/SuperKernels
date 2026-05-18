// Public C++ API for GEMM (general matrix multiply).
//
// All variants compute C = A @ B where:
//   A is [M, K] row-major
//   B is [K, N] row-major
//   C is [M, N] row-major
//
// Kernels take raw device pointers + shapes + a CUDA stream. They do not
// allocate, do not own memory, and do not throw — caller handles all of that.

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace superkernels::gemm {

enum class Variant : std::uint8_t {
    Naive       = 0,  // 1 thread per output element, no shared memory
    Shared      = 1,  // Square shared-memory tiling
    Vectorized  = 2,  // Shared memory + float4 vectorized loads/stores
};

// Launch the selected GEMM variant. Throws std::invalid_argument on bad inputs.
// All pointers must reference device memory.
void launch_gemm_f32(
    const float* A,
    const float* B,
    float*       C,
    int          M,
    int          K,
    int          N,
    Variant      variant,
    cudaStream_t stream
);

}  // namespace superkernels::gemm
