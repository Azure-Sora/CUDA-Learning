#include <iostream>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

/*
A: M x K
B: K x N
C: M x N
*/

template <
    int BM = 128,
    int BN = 128,
    int BK = 8,
    int TM = 8,
    int TN = 8>
__global__ void matMul(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K)
{

    constexpr int B_GROUP = 8;
    constexpr int B_STRIDE = 12;
    constexpr int B_SMEM_COLS = (BN / B_GROUP) * B_STRIDE;

    __shared__ float ATile[BM][BK];
    __shared__ float BTile[BK][B_SMEM_COLS];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int tid = ty * blockDim.x + tx;
    int numThreads = blockDim.x * blockDim.y;

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    int threadRow = ty * TM;
    int threadCol = tx * TN;

    float acc[TM][TN];

    for (int i = 0; i < TM; ++i)
    {
        for (int j = 0; j < TN; ++j)
        {
            acc[i][j] = 0.0f;
        }
    }

    int numTiles = (K + BK - 1) / BK;

    for (int t = 0; t < numTiles; ++t)
    {
        int k0 = t * BK;

        int vecAElements = BM * BK / 4;

        for (int idx = tid; idx < vecAElements; idx += numThreads)
        {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;

            int globalRow = blockRow + r;
            int globalCol = k0 + c4;

            if (globalRow < M && globalCol + 3 < K && K % 4 == 0)
            {
                float4 v = *reinterpret_cast<const float4 *>(
                    &A[globalRow * K + globalCol]);

                *reinterpret_cast<float4 *>(&ATile[r][c4]) = v;
            }
            else
            {
#pragma unroll
                for (int p = 0; p < 4; ++p)
                {
                    if (globalRow < M && globalCol + p < K)
                    {
                        ATile[r][c4 + p] = A[globalRow * K + globalCol + p];
                    }
                    else
                    {
                        ATile[r][c4 + p] = 0.0f;
                    }
                }
            }
        }

        int vecBElements = BK * BN / 4;

        for (int idx = tid; idx < vecBElements; idx += numThreads)
        {
            int r = idx / (BN / 4);
            int c4 = (idx % (BN / 4)) * 4;

            int globalRow = k0 + r;
            int globalCol = blockCol + c4;

            if (globalRow < K && globalCol + 3 < N && N % 4 == 0)
            {
                float4 v = *reinterpret_cast<const float4 *>(
                    &B[globalRow * N + globalCol]);

                int smemCol = (c4 / B_GROUP) * B_STRIDE + (c4 % B_GROUP);

                *reinterpret_cast<float4 *>(&BTile[r][smemCol]) = v;
            }
            else
            {
#pragma unroll
                for (int p = 0; p < 4; ++p)
                {
                    int logicalCol = c4 + p;
                    int smemCol = (c4 / B_GROUP) * B_STRIDE + (c4 % B_GROUP);

                    if (globalRow < K && globalCol + p < N)
                    {
                        BTile[r][smemCol] = B[globalRow * N + globalCol + p];
                    }
                    else
                    {
                        BTile[r][smemCol] = 0.0f;
                    }
                }
            }
        }

        __syncthreads();

        for (int k = 0; k < BK; ++k)
        {
            float aReg[TM]; // 取出ATile中的一列
            float bReg[TN]; // 取出BTile中的一行
            // 把会重复使用的数据先读进寄存器，比直接从sm读要再快一点

            for (int i = 0; i < TM; ++i)
            {
                aReg[i] = ATile[threadRow + i][k];
            }

            int bBase = (threadCol / B_GROUP) * B_STRIDE;

            float4 b0 = *reinterpret_cast<float4 *>(&BTile[k][bBase]);
            float4 b1 = *reinterpret_cast<float4 *>(&BTile[k][bBase + 4]);

            bReg[0] = b0.x;
            bReg[1] = b0.y;
            bReg[2] = b0.z;
            bReg[3] = b0.w;

            bReg[4] = b1.x;
            bReg[5] = b1.y;
            bReg[6] = b1.z;
            bReg[7] = b1.w;

            for (int i = 0; i < TM; ++i)
            {
                for (int j = 0; j < TN; ++j)
                {
                    acc[i][j] += aReg[i] * bReg[j];
                    /*
                    A       BBBB        CCCC
                    A   x           ->  CCCC
                    A                   CCCC
                    A                   CCCC
                    A的列横着走，B的行竖着走，累积TileSize次即完成
                    */
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
    {
        int row = blockRow + threadRow + i;
        int col = blockCol + threadCol;

        if (row < M)
        {
            if (col + 7 < N && N % 4 == 0)
            {
                float4 v0 = make_float4(
                    acc[i][0],
                    acc[i][1],
                    acc[i][2],
                    acc[i][3]);

                float4 v1 = make_float4(
                    acc[i][4],
                    acc[i][5],
                    acc[i][6],
                    acc[i][7]);

                *reinterpret_cast<float4 *>(&C[row * N + col]) = v0;
                *reinterpret_cast<float4 *>(&C[row * N + col + 4]) = v1;
            }
            else
            {
#pragma unroll
                for (int j = 0; j < TN; ++j)
                {
                    int realCol = col + j;

                    if (realCol < N)
                    {
                        C[row * N + realCol] = acc[i][j];
                    }
                }
            }
        }
    }
}

void matMulCPU(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K)
{
    for (int row = 0; row < M; ++row)
    {
        for (int col = 0; col < N; ++col)
        {
            float sum = 0.0f;

            for (int k = 0; k < K; ++k)
            {
                sum += A[row * K + k] * B[k * N + col];
            }

            C[row * N + col] = sum;
        }
    }
}

bool checkResult(const float *ref, const float *gpu, int size)
{
    for (int i = 0; i < size; ++i)
    {
        float diff = fabs(ref[i] - gpu[i]);
        if (diff > 1e-3f)
        {
            std::cout << "Mismatch at " << i
                      << ", CPU = " << ref[i]
                      << ", GPU = " << gpu[i]
                      << std::endl;
            return false;
        }
    }

    return true;
}

double calcGFLOPS(int M, int N, int K, float ms)
{
    double flops = 2.0 * M * N * K;
    double seconds = ms / 1000.0;
    return flops / seconds / 1e9;
}

int main()
{
    float *hA, *hB, *hC, *dA, *dB, *dC, *hCcpu;
    int M = 4096;
    int K = 4096;
    int N = 4096;

    hA = new float[M * K];
    hB = new float[K * N];
    hC = new float[M * N];
    hCcpu = new float[M * N];

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(1.0f, 2.0f);

    std::generate(hA, hA + (M * K), [&]()
                  { return dis(gen); });
    std::generate(hB, hB + (K * N), [&]()
                  { return dis(gen); });

    // matMulCPU(hA, hB, hCcpu, M, N, K);

    cudaMalloc(&dA, M * K * sizeof(float));
    cudaMalloc(&dB, K * N * sizeof(float));
    cudaMalloc(&dC, M * N * sizeof(float));

    cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyDefault);

    int TileSize = 16;

    dim3 block(TileSize, TileSize);
    // dim3 grid(
    //     (N + block.x - 1) / block.x,
    //     (M + block.y - 1) / block.y);
    // int doubleTile = TileSize * 2;
    // int quadTile = TileSize * 4;
    dim3 grid(
        (N + 128 - 1) / 128,
        (M + 128 - 1) / 128);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // matMulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    matMul<128, 128, 16, 8, 8><<<grid, block>>>(dA, dB, dC, M, N, K);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    std::cout << "TileSize = " << TileSize << '\n';
    std::cout << "Time: " << ms << " ms\n";
    std::cout << "Performance: " << calcGFLOPS(M, N, K, ms) << " GFLOPS\n";

    cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDefault);

    // bool ok = checkResult(hCcpu, hC, M * N);
    // if (ok)
    //     std::cout << "ok\n";

    delete hA, hB, hC, hCcpu;
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);

    return 0;
}