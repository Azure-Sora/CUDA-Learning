#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

const int tileSize = 32;
const int blockRows = 8;

__global__ void transposeTiled(const float *in, float *out, int rows, int cols)
{
    __shared__ float tile[tileSize][tileSize + 1]; // 一个bank正好4B，一共32个bank，不加一的话会有bank conflict

    int in_col = blockIdx.x * tileSize + threadIdx.x;
    int in_row = blockIdx.y * tileSize + threadIdx.y;

    for (int i = 0; i < tileSize; i += blockRows) // 一个warp一次扫一行，8个warp每个扫四行
    {
        if (in_row + i < rows && in_col < cols)
        {
            tile[threadIdx.y + i][threadIdx.x] = in[(in_row + i) * cols + in_col];
        }
    }

    __syncthreads();

    int out_col = blockIdx.y * tileSize + threadIdx.x; // tile转置了位置，但为了连续写入，线程的相对位置不变
    int out_row = blockIdx.x * tileSize + threadIdx.y;

    for (int i = 0; i < tileSize; i += blockRows)
    {
        if (out_row + i < cols && out_col < rows)
        {
            // 转置后矩阵的列数变成了rows
            out[(out_row + i) * rows + out_col] = tile[threadIdx.x][threadIdx.y + i]; // tile里的一列转置到out里一行
        }
    }
}

int main()
{
    int rows = 4096;
    int cols = 2048;

    size_t n = (size_t)rows * cols;
    size_t bytes = n * sizeof(float);

    std::vector<float> h_in(n);
    std::vector<float> h_out(n);
    std::vector<float> h_ref(n);

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            h_in[r * cols + c] = r * 0.1f + c;
        }
    }

    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            h_ref[c * rows + r] = h_in[r * cols + c];
        }
    }

    float *d_in;
    float *d_out;

    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(tileSize, blockRows);
    dim3 grid((cols + tileSize - 1) / tileSize,
              (rows + tileSize - 1) / tileSize);

    transposeTiled<<<grid, block>>>(d_in, d_out, rows, cols);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    bool ok = true;
    for (size_t i = 0; i < n; ++i)
    {
        if (std::fabs(h_out[i] - h_ref[i]) > 1e-5)
        {
            std::cout << "Wrong at " << i
                      << ", GPU = " << h_out[i]
                      << ", CPU = " << h_ref[i] << std::endl;
            ok = false;
            break;
        }
    }

    std::cout << "Check: " << (ok ? "PASS" : "FAIL") << std::endl;

    int repeat = 100;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    for (int i = 0; i < repeat; ++i)
    {
        transposeTiled<<<grid, block>>>(d_in, d_out, rows, cols);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    float avgMs = ms / repeat;

    double totalBytes = 2.0 * rows * cols * sizeof(float);
    double bandwidth = totalBytes / (avgMs / 1000.0) / 1e9;

    std::cout << "Average time: " << avgMs << " ms" << std::endl;
    std::cout << "Bandwidth: " << bandwidth << " GB/s" << std::endl;

    cudaFree(d_in);
    cudaFree(d_out);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}