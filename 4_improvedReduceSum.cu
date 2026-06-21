#include <iostream>
#include <cuda_runtime.h>

__inline__ __device__ float warpReduceSum(float val)
{
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    return val;
}

__global__ void reduceSum(const float *input, float *partialSums, int n)
{
    __shared__ float warpSums[32];

    int tid = threadIdx.x;
    int lane = tid % warpSize;
    int warpId = tid / warpSize;

    int gridSize = blockDim.x * gridDim.x * 2;

    float sum = 0.0f;

    for (int i = blockIdx.x * blockDim.x * 2 + tid;
         i < n;
         i += gridSize)
    {
        sum += input[i];

        if (i + blockDim.x < n)
        {
            sum += input[i + blockDim.x];
        }
    }

    sum = warpReduceSum(sum);

    if (lane == 0)
    {
        warpSums[warpId] = sum;
    }

    __syncthreads();

    sum = 0.0f;

    if (warpId == 0)
    {
        int numWarps = (blockDim.x + warpSize - 1) / warpSize;

        if (lane < numWarps)
        {
            sum = warpSums[lane];
        }

        sum = warpReduceSum(sum);

        if (lane == 0)
        {
            partialSums[blockIdx.x] = sum;
        }
    }
}

int main()
{
    int numsCnt = 288;
    int sumCnt = 4;
    float *h_nums = new float[numsCnt];
    std::fill(h_nums, h_nums + numsCnt, 1.0f);
    float *h_sum = new float[sumCnt];
    std::fill(h_sum, h_sum + sumCnt, 0.0f);
    float *d_nums, *d_sum;
    cudaMalloc(&d_nums, numsCnt * sizeof(float));
    cudaMalloc(&d_sum, sumCnt * sizeof(float));

    cudaMemcpy(d_nums, h_nums, numsCnt * sizeof(float), cudaMemcpyKind::cudaMemcpyDefault);

    reduceSum<<<1, 1024>>>(d_nums, d_sum, numsCnt);
    cudaDeviceSynchronize();

    cudaMemcpy(h_sum, d_sum, sumCnt * sizeof(float), cudaMemcpyDefault);

    std::cout << h_sum[0] << '\n';

    return 0;
}