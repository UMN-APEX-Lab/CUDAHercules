cmake_minimum_required(VERSION 3.18)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
project(groth16_bench LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED ICICLE_SRC_DIR)
    if(DEFINED ENV{CUDA_HERCULES_ROOT})
        set(ICICLE_SRC_DIR "$ENV{CUDA_HERCULES_ROOT}/reference_sources/icicle")
    else()
        set(ICICLE_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../reference_sources/icicle")
    endif()
endif()
set(ICICLE_BUILD_DIR "${ICICLE_SRC_DIR}/build")

add_executable(groth16_bench groth16_bench.cpp)
target_include_directories(groth16_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${ICICLE_SRC_DIR}/include"
)
target_link_directories(groth16_bench PRIVATE "${ICICLE_BUILD_DIR}")
target_link_libraries(groth16_bench PRIVATE
    icicle_curve_bn254
    icicle_field_bn254
    icicle_device
    CUDA::cudart
    ${CMAKE_DL_LIBS}
)
set_target_properties(groth16_bench PROPERTIES
    BUILD_RPATH "${ICICLE_BUILD_DIR}"
    INSTALL_RPATH "${ICICLE_BUILD_DIR}"
)
