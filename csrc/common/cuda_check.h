// Exception-throwing CUDA error checks.
//
// Use CUDA_CHECK(...) around any cudaXxx call. On error it throws a
// std::runtime_error with file/line/error-name/error-string. This is the
// pattern used by PyTorch, CUTLASS, and the broader ecosystem; never
// call exit() inside a library.

#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace superkernels {

inline void cuda_check_impl(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << "\n"
            << "  expression : " << expr << "\n"
            << "  error code : " << static_cast<int>(err) << " (" << cudaGetErrorName(err) << ")\n"
            << "  message    : " << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

// Synchronous kernel-launch check. Use AFTER a kernel launch. Forces a sync,
// so reserve for debug builds or single-shot validation, not perf-critical paths.
inline void cuda_check_last_impl(const char* expr, const char* file, int line) {
    cudaError_t err = cudaGetLastError();
    cuda_check_impl(err, expr, file, line);
    err = cudaDeviceSynchronize();
    cuda_check_impl(err, "cudaDeviceSynchronize after launch", file, line);
}

}  // namespace superkernels

#define CUDA_CHECK(expr) ::superkernels::cuda_check_impl((expr), #expr, __FILE__, __LINE__)

#define CUDA_CHECK_LAST(expr) ::superkernels::cuda_check_last_impl(#expr, __FILE__, __LINE__)
