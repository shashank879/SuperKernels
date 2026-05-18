// SuperKernels: aggregator for all per-op nanobind registrations.
//
// Each operation owns its bindings inside its own csrc/<op>/ directory and
// exposes a register_<op>(nb::module_&) function. This file does nothing
// but call them. New ops add one #include and one line below.

#include <nanobind/nanobind.h>

namespace nb = nanobind;

// --- Forward declarations of per-op registration functions -----------------

namespace superkernels::gemm {
    void register_gemm(nb::module_& m);
}

// (Future ops follow the same pattern:)
// namespace superkernels::softmax    { void register_softmax(nb::module_& m); }
// namespace superkernels::reduction  { void register_reduction(nb::module_& m); }

// --- Module entry point ----------------------------------------------------

NB_MODULE(_C, m) {
    m.doc() = "SuperKernels C++/CUDA extension module";
    m.attr("__version__") = "0.0.1";

#ifdef SUPERKERNELS_HAS_JAX_FFI
    m.attr("HAS_JAX_FFI") = true;
#else
    m.attr("HAS_JAX_FFI") = false;
#endif

    // Register every op's bindings into the module.
    superkernels::gemm::register_gemm(m);

    // superkernels::softmax::register_softmax(m);     // future
    // superkernels::reduction::register_reduction(m); // future
}
