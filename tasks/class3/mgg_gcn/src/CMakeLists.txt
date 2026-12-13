cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(MGG_GCN LANGUAGES CXX CUDA)

# CUDA / NVSHMEM / MPI paths (auto-detect with env overrides)
if(DEFINED ENV{CUDA_HOME})
    set(CUDA_HOME "$ENV{CUDA_HOME}")
else()
    set(CUDA_HOME "/usr/local/cuda")
endif()

if(DEFINED ENV{NVSHMEM_HOME} AND EXISTS "$ENV{NVSHMEM_HOME}/include/nvshmem.h")
    set(NVSHMEM_INCLUDE "$ENV{NVSHMEM_HOME}/include")
elseif(EXISTS "/usr/include/nvshmem_12/nvshmem.h")
    set(NVSHMEM_INCLUDE "/usr/include/nvshmem_12")
elseif(EXISTS "/usr/include/nvshmem_13/nvshmem.h")
    set(NVSHMEM_INCLUDE "/usr/include/nvshmem_13")
else()
    set(NVSHMEM_INCLUDE "/usr/include/nvshmem")
endif()

if(DEFINED ENV{MPI_HOME})
    set(MPI_HOME "$ENV{MPI_HOME}")
else()
    set(MPI_HOME "/usr/lib/x86_64-linux-gnu/openmpi")
endif()

# Allow CUDA_GENCODE env var to override architecture flags; otherwise auto-detect live GPU
if(DEFINED ENV{CUDA_GENCODE} AND NOT "$ENV{CUDA_GENCODE}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES OFF)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} $ENV{CUDA_GENCODE} -O3 --use_fast_math -std=c++17 -rdc=true --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-Wno-psabi")
else()
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _GPU_CAP_RAW
        RESULT_VARIABLE _GPU_CAP_RC
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_GPU_CAP_RC EQUAL 0 AND NOT "${_GPU_CAP_RAW}" STREQUAL "")
        string(REGEX MATCH "^[0-9]+\\.[0-9]+" _FIRST_CAP "${_GPU_CAP_RAW}")
        string(REPLACE "." "" _DETECTED_SM "${_FIRST_CAP}")
    endif()
    if(_DETECTED_SM)
        set(CMAKE_CUDA_ARCHITECTURES "${_DETECTED_SM}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "90;120")
    endif()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -std=c++17 -rdc=true --expt-relaxed-constexpr --expt-extended-lambda -Xcompiler=-Wno-psabi")
endif()

# Include paths
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${NVSHMEM_INCLUDE})
include_directories(${MPI_HOME}/include)

# Link paths
link_directories(/usr/lib/x86_64-linux-gnu)
link_directories(${MPI_HOME}/lib)

# NVSHMEM device library (static, must be linked with -rdc=true)
set(NVSHMEM_DEVICE_LIB "/usr/lib/x86_64-linux-gnu/libnvshmem_device.a")

# Main executable
add_executable(mgg_gcn
    main.cu
    include/loss.cu
    include/layer.cu
)

target_link_libraries(mgg_gcn
    ${NVSHMEM_DEVICE_LIB}
    nvshmem_host
    cuda
    cublas
    cublasLt
    cudnn
    mpi
    nvidia-ml
)

set_target_properties(mgg_gcn PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
