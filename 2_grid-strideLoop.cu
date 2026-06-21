#include <iostream>
#include <cuda_runtime.h>

__global__ void vectorAdd(float *l, float *r, float *result, int n)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n; i += stride)
    {
        result[i] = l[i] + r[i];
    }
}

int main()
{
    int n = 1 << 24;
    size_t size = n * sizeof(float);
    float *h_a = new float[n];
    float *h_b = new float[n];
    float *h_c = new float[n];

    for (int i = 0; i < n; ++i)
    {
        h_a[i] = 1.0;
        h_b[i] = 2.0;
        h_c[i] = 0.0;
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, size);
    cudaMalloc(&d_b, size);
    cudaMalloc(&d_c, size);

    cudaMemcpy(d_a, h_a, size, cudaMemcpyKind::cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyKind::cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    int blockSize = 256;
    // int blockCnt = (int)(ceil((double)n / (double)blockSize));
    int blockCnt = 32;

    vectorAdd<<<blockCnt, blockSize>>>(d_a, d_b, d_c, n);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(h_c, d_c, size, cudaMemcpyKind::cudaMemcpyDeviceToHost);

    bool success = true;

    for (auto it = h_c; it != (h_c + n); ++it)
    {
        if ((*it) != 3.0)
        {
            success = false;
            break;
        }
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    double gbps = (n * sizeof(float) * 3) / (ms / 1000.0) / 1e9;

    std::cout << (success ? "success\n" : "error\n");
    std::cout << ms << '\n';
    std::cout << gbps << '\n';
    return 0;
}
