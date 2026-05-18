cmake_minimum_required(VERSION 3.26)

project(superkernels
    LANGUAGES CXX CUDA
    VERSION 0.0.1
    DESCRIPTION "High-performance CUDA kernels with PyTorch and JAX bindings"
)

# C++17 — matches PyTorch, CUTLASS 3.x baseline, nvbench.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default arch: A5000 (sm_86). Override with -DCMAKE_CUDA_ARCHITECTURES="86;89;90"
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86")
endif()

# PIC needed for Python extension modules.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# For clang-tidy and IDE indexing.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python 3.10
    REQUIRED COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule
)
find_package(CUDAToolkit REQUIRED)

# Locate nanobind via the Python package (installed by scikit-build-core).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

# Locate JAX FFI headers (header-only, ships in jaxlib).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import jaxlib, os; print(os.path.join(os.path.dirname(jaxlib.__file__), 'include'))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE JAX_FFI_INCLUDE_DIR
    RESULT_VARIABLE JAX_FFI_INCLUDE_RESULT
)

if(JAX_FFI_INCLUDE_RESULT EQUAL 0
   AND EXISTS "${JAX_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
    message(STATUS "JAX FFI include dir:    ${JAX_FFI_INCLUDE_DIR}")
    set(SUPERKERNELS_BUILD_JAX_FFI ON)
else()
    message(STATUS "JAX FFI headers not found; JAX bindings will be skipped.")
    message(STATUS "  To enable, install JAX before building: pip install 'jax[cuda12]>=0.4.31'")
    set(SUPERKERNELS_BUILD_JAX_FFI OFF)
endif()

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr --expt-extended-lambda")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3 --use_fast_math -lineinfo")
set(CMAKE_CUDA_FLAGS_DEBUG   "${CMAKE_CUDA_FLAGS_DEBUG} -G -g -O0")

add_subdirectory(csrc)

message(STATUS "")
message(STATUS "=== SuperKernels Build Configuration ===")
message(STATUS "C++ standard:          ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA standard:         ${CMAKE_CUDA_STANDARD}")
message(STATUS "CUDA architectures:    ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build type:            ${CMAKE_BUILD_TYPE}")
message(STATUS "")
message(STATUS "Build JAX FFI:         ${SUPERKERNELS_BUILD_JAX_FFI}")
