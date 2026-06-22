cmake_minimum_required(VERSION 3.24)

project(cuda_learning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(cuda_learning 7_GEMM.cu)

target_compile_options(cuda_learning PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
)

set_target_properties(cuda_learning PROPERTIES
    CUDA_ARCHITECTURES native
)