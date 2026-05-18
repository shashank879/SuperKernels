// PyTorch-compatible nanobind bindings for the GEMM kernels.
// Owned by the gemm op; the top-level module.cpp just calls register_gemm().

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>

#include "gemm.h"

namespace nb = nanobind;

namespace superkernels::gemm {

#ifdef SUPERKERNELS_HAS_JAX_FFI
// Defined in gemm_jax_ffi.cu
void register_gemm_jax_ffi(nb::module_& gemm_module);
#endif

namespace {

using F32CudaArray = nb::ndarray<float, nb::ndim<2>, nb::device::cuda, nb::c_contig>;

void gemm_f32_py(
    F32CudaArray   A,
    F32CudaArray   B,
    F32CudaArray   C,
    int            variant_int,
    std::uintptr_t stream_handle
) {
    const int M = static_cast<int>(A.shape(0));
    const int K = static_cast<int>(A.shape(1));
    const int N = static_cast<int>(B.shape(1));

    if (static_cast<int>(B.shape(0)) != K) {
        throw std::invalid_argument("gemm: A.shape[1] != B.shape[0]");
    }
    if (static_cast<int>(C.shape(0)) != M || static_cast<int>(C.shape(1)) != N) {
        throw std::invalid_argument("gemm: C has wrong shape");
    }

    auto variant = static_cast<Variant>(variant_int);
    auto stream  = reinterpret_cast<cudaStream_t>(stream_handle);

    launch_gemm_f32(A.data(), B.data(), C.data(),
                    M, K, N, variant, stream);
}

}  // namespace

void register_gemm(nb::module_& parent) {
    auto m = parent.def_submodule("gemm", "GEMM (matrix multiplication) kernels");

    nb::enum_<Variant>(m, "Variant")
        .value("Naive",      Variant::Naive)
        .value("Shared",     Variant::Shared)
        .value("Vectorized", Variant::Vectorized);

    m.def("gemm_f32", &gemm_f32_py,
          nb::arg("A"), nb::arg("B"), nb::arg("C"),
          nb::arg("variant"), nb::arg("stream"),
          "Compute C = A @ B for float32 CUDA tensors (PyTorch path).");

#ifdef SUPERKERNELS_HAS_JAX_FFI
    register_gemm_jax_ffi(m);
#endif
}

}  // namespace superkernels::gemm
