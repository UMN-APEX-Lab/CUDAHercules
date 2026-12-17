cmake_minimum_required(VERSION 3.18)
project(cuSZp_bench CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O3 -Wall")

set(CUSZP_CORE_SOURCES
    cuSZp_kernels_1D_f32.cu
    cuSZp_kernels_1D_f64.cu
    cuSZp_kernels_2D_f32.cu
    cuSZp_kernels_2D_f64.cu
    cuSZp_kernels_3D_f32.cu
    cuSZp_kernels_3D_f64.cu
    cuSZp_entry_1D_f32.cu
    cuSZp_entry_1D_f64.cu
    cuSZp_entry_2D_f32.cu
    cuSZp_entry_2D_f64.cu
    cuSZp_entry_3D_f32.cu
    cuSZp_entry_3D_f64.cu
    cuSZp_timer.cu
)

add_executable(cuSZp_bench
    main.cu
    ${CUSZP_CORE_SOURCES}
)

add_executable(cuSZp_regime_check
    cuszp_regime_check.cu
    ${CUSZP_CORE_SOURCES}
)

foreach(_TGT cuSZp_bench cuSZp_regime_check)
    target_include_directories(${_TGT} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include/cuSZp
    )
endforeach()

# Allow CUDA_GENCODE env var to override architecture flags; otherwise detect live GPU SM.
if(DEFINED ENV{CUDA_GENCODE} AND NOT "$ENV{CUDA_GENCODE}" STREQUAL "")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} $ENV{CUDA_GENCODE}")
    foreach(_TGT cuSZp_bench cuSZp_regime_check)
        set_target_properties(${_TGT} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_ARCHITECTURES OFF
        )
    endforeach()
else()
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _GPU_CC_RAW
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" _GPU_CC_FIRST "${_GPU_CC_RAW}")
    string(REPLACE "." "" _GPU_SM "${_GPU_CC_FIRST}")
    if(_GPU_SM)
        set(_CUSZP_ARCH "${_GPU_SM}")
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(_CUSZP_ARCH "native")
    else()
        set(_CUSZP_ARCH "80")
    endif()
    foreach(_TGT cuSZp_bench cuSZp_regime_check)
        set_target_properties(${_TGT} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_ARCHITECTURES "${_CUSZP_ARCH}"
        )
    endforeach()
endif()
