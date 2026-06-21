#include <cstdio>
#include <cuda_runtime.h>

__global__ void hello_kernel()
{
    printf("Hello CUDA from thread %d\n", threadIdx.x);
}

int main()
{
    hello_kernel<<<1, 4>>>();

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    return 0;
}