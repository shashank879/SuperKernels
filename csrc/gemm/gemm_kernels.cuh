// GEMM kernel implementations. Internal header; not exposed to bindings.

#pragma once

#include <cuda_runtime.h>

namespace superkernels::gemm::kernels {

// Variant 0: naive. One thread per output element, no shared memory.
__global__ void gemm_naive_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__       C,
    int M, int K, int N
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[m * K + k] * B[k * N + n];
    }
    C[m * N + n] = sum;
}

// Variant 1: square shared-memory tiling.
template <int TILE>
__global__ void gemm_shared_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__       C,
    int M, int K, int N
) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m  = blockIdx.y * TILE + ty;
    const int n  = blockIdx.x * TILE + tx;

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        tileA[ty][tx] = (m < M && a_col < K) ? A[m * K + a_col]    : 0.0f;
        tileB[ty][tx] = (b_row < K && n < N) ? B[b_row * N + n]    : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        __syncthreads();
    }

    if (m < M && n < N) {
        C[m * N + n] = sum;
    }
}

// Variant 2: shared memory + float4 vectorized stores. Each thread produces
// 4 output columns. Requires N % 4 == 0 and 16-byte alignment on B, C.
template <int BM, int BN, int TILE_K>
__global__ void gemm_vectorized_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__       C,
    int M, int K, int N
) {
    __shared__ float tileA[BM][TILE_K];
    __shared__ float tileB[TILE_K][BN * 4];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m  = blockIdx.y * BM + ty;
    const int n  = (blockIdx.x * BN + tx) * 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = 0; t < (K + TILE_K - 1) / TILE_K; ++t) {
        // Load A tile (scalar)
        const int a_col = t * TILE_K + tx;
        tileA[ty][tx] = (m < M && a_col < K) ? A[m * K + a_col] : 0.0f;

        // Load B tile (vectorized via float4)
        const int b_row = t * TILE_K + ty;
        if (b_row < K && n + 3 < N) {
            const float4 v = *reinterpret_cast<const float4*>(&B[b_row * N + n]);
            tileB[ty][tx * 4 + 0] = v.x;
            tileB[ty][tx * 4 + 1] = v.y;
            tileB[ty][tx * 4 + 2] = v.z;
            tileB[ty][tx * 4 + 3] = v.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                tileB[ty][tx * 4 + i] = (b_row < K && n + i < N) ? B[b_row * N + n + i] : 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_K; ++k) {
            const float a = tileA[ty][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i] += a * tileB[k][tx * 4 + i];
            }
        }

        __syncthreads();
    }

    if (m < M && n + 3 < N) {
        *reinterpret_cast<float4*>(&C[m * N + n]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    } else if (m < M) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (n + i < N) C[m * N + n + i] = acc[i];
        }
    }
}

}  // namespace superkernels::gemm::kernels
