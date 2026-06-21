cmake_minimum_required(VERSION 3.24)

project(cuda_learning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(cuda_learning 6_matMul.cu)

set_target_properties(cuda_learning PROPERTIES
    CUDA_ARCHITECTURES native
)