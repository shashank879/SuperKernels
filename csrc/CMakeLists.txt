set(SUPERKERNELS_SOURCES
    bindings/module.cpp
    gemm/gemm.cu
    gemm/gemm_bindings.cpp
)

if(SUPERKERNELS_BUILD_JAX_FFI)
    list(APPEND SUPERKERNELS_SOURCES gemm/gemm_jax_ffi.cu)
endif()

nanobind_add_module(
    _C
    NB_STATIC
    ${SUPERKERNELS_SOURCES}
)

target_include_directories(_C PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(_C PRIVATE CUDA::cudart)

if(SUPERKERNELS_BUILD_JAX_FFI)
    target_include_directories(_C PRIVATE ${JAX_FFI_INCLUDE_DIR})
    target_compile_definitions(_C PRIVATE SUPERKERNELS_HAS_JAX_FFI=1)
endif()

set_target_properties(_C PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

install(TARGETS _C LIBRARY DESTINATION superkernels)
