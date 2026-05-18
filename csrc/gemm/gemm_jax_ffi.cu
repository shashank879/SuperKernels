// JAX FFI handler for SuperKernels GEMM.
//
// JAX's FFI runtime calls this handler with on-device buffers and the
// correct CUDA stream, eliminating the host roundtrip of pure_callback.

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

#include "gemm.h"

#include <stdexcept>

namespace ffi = xla::ffi;

namespace {

ffi::Error gemm_f32_fwd(
    cudaStream_t                        stream,
    int32_t                             variant,
    ffi::Buffer<ffi::F32>               A,
    ffi::Buffer<ffi::F32>               B,
    ffi::Result<ffi::Buffer<ffi::F32>>  C
) {
    auto a_dims = A.dimensions();
    auto b_dims = B.dimensions();

    if (a_dims.size() != 2 || b_dims.size() != 2) {
        return ffi::Error(
            XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "gemm_f32: A and B must be 2-D"
        );
    }

    const int M = static_cast<int>(a_dims[0]);
    const int K = static_cast<int>(a_dims[1]);
    const int N = static_cast<int>(b_dims[1]);

    if (static_cast<int>(b_dims[0]) != K) {
        return ffi::Error(
            XLA_FFI_Error_Code_INVALID_ARGUMENT,
            "gemm_f32: A.shape[1] != B.shape[0]"
        );
    }

    try {
        superkernels::gemm::launch_gemm_f32(
            A.typed_data(),
            B.typed_data(),
            C->typed_data(),
            M, K, N,
            static_cast<superkernels::gemm::Variant>(variant),
            stream
        );
    } catch (const std::exception& e) {
        return ffi::Error(XLA_FFI_Error_Code_INTERNAL, e.what());
    }

    return ffi::Error::Success();
}

}  // namespace

// Declares a symbol `GemmF32Handler` of type `XLA_FFI_Error*(XLA_FFI_CallFrame*)`
// that JAX can register and invoke. The Bind() chain MUST match the function
// signature order: Ctx, Attrs, Args, Rets.
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GemmF32Handler,
    gemm_f32_fwd,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Attr<int32_t>("variant")
        .Arg<ffi::Buffer<ffi::F32>>()   // A
        .Arg<ffi::Buffer<ffi::F32>>()   // B
        .Ret<ffi::Buffer<ffi::F32>>()   // C
);

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace superkernels::gemm {

void register_gemm_jax_ffi(nb::module_& gemm_module) {
    gemm_module.def("jax_ffi_handler", []() {
        return nb::capsule(reinterpret_cast<void*>(GemmF32Handler));
    });
}

}  // namespace superkernels::gemm
