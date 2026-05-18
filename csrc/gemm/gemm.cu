#include "gemm.h"
#include "gemm_kernels.cuh"
#include "../common/cuda_check.h"

#include <stdexcept>

namespace superkernels::gemm {

namespace {

constexpr int TILE_SHARED      = 16;
constexpr int BM_VEC           = 16;
constexpr int BN_VEC           = 16;
constexpr int TILE_K_VEC       = 16;

void launch_naive(const float* A, const float* B, float* C,
                  int M, int K, int N, cudaStream_t stream) {
    constexpr int BLOCK = 16;
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);
    kernels::gemm_naive_f32<<<grid, block, 0, stream>>>(A, B, C, M, K, N);
}

void launch_shared(const float* A, const float* B, float* C,
                   int M, int K, int N, cudaStream_t stream) {
    dim3 block(TILE_SHARED, TILE_SHARED);
    dim3 grid((N + TILE_SHARED - 1) / TILE_SHARED,
              (M + TILE_SHARED - 1) / TILE_SHARED);
    kernels::gemm_shared_f32<TILE_SHARED><<<grid, block, 0, stream>>>(A, B, C, M, K, N);
}

void launch_vectorized(const float* A, const float* B, float* C,
                       int M, int K, int N, cudaStream_t stream) {
    dim3 block(BN_VEC, BM_VEC);
    // BN_VEC threads in x each produce 4 columns
    dim3 grid((N / 4 + BN_VEC - 1) / BN_VEC,
              (M + BM_VEC - 1) / BM_VEC);
    kernels::gemm_vectorized_f32<BM_VEC, BN_VEC, TILE_K_VEC>
        <<<grid, block, 0, stream>>>(A, B, C, M, K, N);
}

bool can_use_vectorized(const float* B, const float* C, int N) {
    if (N % 4 != 0) return false;
    if (reinterpret_cast<std::uintptr_t>(B) % 16 != 0) return false;
    if (reinterpret_cast<std::uintptr_t>(C) % 16 != 0) return false;
    return true;
}

}  // namespace

void launch_gemm_f32(
    const float* A, const float* B, float* C,
    int M, int K, int N,
    Variant variant, cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || N <= 0) {
        throw std::invalid_argument("gemm: M, K, N must all be positive");
    }
    if (A == nullptr || B == nullptr || C == nullptr) {
        throw std::invalid_argument("gemm: device pointers must be non-null");
    }

    switch (variant) {
        case Variant::Naive:
            launch_naive(A, B, C, M, K, N, stream);
            break;
        case Variant::Shared:
            launch_shared(A, B, C, M, K, N, stream);
            break;
        case Variant::Vectorized:
            if (!can_use_vectorized(B, C, N)) {
                throw std::invalid_argument(
                    "gemm: Vectorized variant requires N % 4 == 0 and "
                    "16-byte alignment on B and C"
                );
            }
            launch_vectorized(A, B, C, M, K, N, stream);
            break;
    }

    CUDA_CHECK(cudaGetLastError());
}

}  // namespace superkernels::gemm
