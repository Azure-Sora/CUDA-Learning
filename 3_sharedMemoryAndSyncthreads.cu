#include <iostream>
#include <cuda_runtime.h>

__global__ void blockReduceSum(float *input, float *partialSums, int n)
{
    __shared__ float sdata[64];

    int tid = threadIdx.x;
    int i = blockDim.x * blockIdx.x * 2 + threadIdx.x;

    float initSum = 0.0f;

    if (i < n)
    {
        initSum += input[i];
    }
    if (i + blockDim.x < n)
    {
        initSum += input[i + blockDim.x];
    }

    sdata[tid] = initSum;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            sdata[tid] += sdata[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        partialSums[blockIdx.x] = sdata[0];
    }
}

int main()
{
    int numsCnt = 256;
    int sumCnt = 4;
    float *h_nums = new float[numsCnt];
    std::fill(h_nums, h_nums + numsCnt, 1.0f);
    float *h_sum = new float[sumCnt];
    std::fill(h_sum, h_sum + sumCnt, 0.0f);
    float *d_nums, *d_sum;
    cudaMalloc(&d_nums, numsCnt * sizeof(float));
    cudaMalloc(&d_sum, sumCnt * sizeof(float));

    cudaMemcpy(d_nums, h_nums, numsCnt * sizeof(float), cudaMemcpyKind::cudaMemcpyDefault);

    blockReduceSum<<<2, 64>>>(d_nums, d_sum, numsCnt);
    cudaDeviceSynchronize();

    cudaMemcpy(h_sum, d_sum, sumCnt * sizeof(float), cudaMemcpyDefault);

    std::cout << h_sum[0] << '\n'
              << h_sum[1] << '\n'
              << h_sum[2] << '\n'
              << h_sum[3] << '\n';

    return 0;
}