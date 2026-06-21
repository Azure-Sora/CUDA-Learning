#include <iostream>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>

/*
A: M x K
B: K x N
C: M x N
*/

const int TileSize = 16;

__global__ void matMulTiled4x4(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K)
{
    const int quadTile = TileSize * 4;
    const int tSize = 4;

    __shared__ float ATile[quadTile][TileSize]; // 64 x 16
    __shared__ float BTile[TileSize][quadTile]; // 16 x 64

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int tid = ty * blockDim.x + tx;
    int numThreads = blockDim.x * blockDim.y;

    int blockRow = blockIdx.y * quadTile;
    int blockCol = blockIdx.x * quadTile;

    int threadRow = ty * tSize;
    int threadCol = tx * tSize;

    float acc[tSize][tSize];

    for (int i = 0; i < tSize; ++i)
    {
        for (int j = 0; j < tSize; ++j)
        {
            acc[i][j] = 0.0f;
        }
    }

    int numTiles = (K + TileSize - 1) / TileSize;

    for (int t = 0; t < numTiles; ++t)
    {
        // ATile：A里竖着排四个16*16，每个线程负责四次相同相对位置
        for (int idx = tid; idx < quadTile * TileSize; idx += numThreads)
        {
            int localRow = idx / TileSize;
            int localCol = idx % TileSize;

            int globalRow = blockRow + localRow;
            int globalCol = t * TileSize + localCol;

            if (globalRow < M && globalCol < K)
            {
                ATile[localRow][localCol] = A[globalRow * K + globalCol];
            }
            else
            {
                ATile[localRow][localCol] = 0.0f;
            }
        }

        // B同理横着排
        for (int idx = tid; idx < TileSize * quadTile; idx += numThreads)
        {
            int localRow = idx / quadTile;
            int localCol = idx % quadTile;

            int globalRow = t * TileSize + localRow;
            int globalCol = blockCol + localCol;

            if (globalRow < K && globalCol < N)
            {
                BTile[localRow][localCol] = B[globalRow * N + globalCol];
            }
            else
            {
                BTile[localRow][localCol] = 0.0f;
            }
        }

        __syncthreads();

        for (int k = 0; k < TileSize; ++k)
        {
            float aReg[tSize]; // 取出ATile中的一列
            float bReg[tSize]; // 取出BTile中的一行
            // 把会重复使用的数据先读进寄存器，比直接从sm读要再快一点

            for (int i = 0; i < tSize; ++i)
            {
                aReg[i] = ATile[threadRow + i][k];
            }

            for (int j = 0; j < tSize; ++j)
            {
                bReg[j] = BTile[k][threadCol + j];
            }

            for (int i = 0; i < tSize; ++i)
            {
                for (int j = 0; j < tSize; ++j)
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

    for (int i = 0; i < tSize; ++i)
    {
        int row = blockRow + threadRow + i;

        for (int j = 0; j < tSize; ++j)
        {
            int col = blockCol + threadCol + j;

            if (row < M && col < N)
            {
                C[row * N + col] = acc[i][j];
            }
        }
    }
}

__global__ void matMulTiled2x2(const float *A,
                               const float *B,
                               float *C,
                               int m,
                               int n,
                               int k)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int blockRow = blockIdx.y * TileSize * 2;
    int blockCol = blockIdx.x * TileSize * 2;

    int tRow0 = blockRow + ty * 2;
    int tRow1 = tRow0 + 1;
    int tCol0 = blockCol + tx * 2;
    int tCol1 = tCol0 + 1;

    const int cRow = TileSize * 2;
    const int cCol = TileSize * 2;

    __shared__ float aTile[cRow][TileSize];
    __shared__ float bTile[TileSize][cCol];

    float c00 = 0.0f;
    float c01 = 0.0f;
    float c10 = 0.0f;
    float c11 = 0.0f;

    int tileCnt = (k + TileSize - 1) / TileSize;

    for (int i = 0; i < tileCnt; ++i)
    {
        int offset = i * TileSize;

        // A：竖着的两个
        if (tRow0 < m and tx + offset < k)
        {
            aTile[ty * 2][tx] = A[tRow0 * k + tx + offset];
        }
        else
        {
            aTile[ty * 2][tx] = 0;
        }
        if (tRow1 < m and tx + offset < k)
        {
            aTile[ty * 2 + 1][tx] = A[tRow1 * k + tx + offset];
        }
        else
        {
            aTile[ty * 2 + 1][tx] = 0;
        }

        // B：横着的两个
        if (ty + offset < k and tCol0 < n)
        {
            bTile[ty][tx * 2] = B[(ty + offset) * n + tCol0];
        }
        else
        {
            bTile[ty][tx * 2] = 0;
        }
        if (ty + offset < k and tCol1 < n)
        {
            bTile[ty][tx * 2 + 1] = B[(ty + offset) * n + tCol1];
        }
        else
        {
            bTile[ty][tx * 2 + 1] = 0;
        }
        __syncthreads();

        for (int j = 0; j < TileSize; ++j)
        {
            c00 += aTile[ty * 2][j] * bTile[j][tx * 2];
            c01 += aTile[ty * 2][j] * bTile[j][tx * 2 + 1];
            c10 += aTile[ty * 2 + 1][j] * bTile[j][tx * 2];
            c11 += aTile[ty * 2 + 1][j] * bTile[j][tx * 2 + 1];
        }
        __syncthreads();
    }

    if (tRow0 < m and tCol0 < n)
    {
        C[tRow0 * n + tCol0] = c00;
    }
    if (tRow0 < m and tCol1 < n)
    {
        C[tRow0 * n + tCol1] = c01;
    }
    if (tRow1 < m and tCol0 < n)
    {
        C[tRow1 * n + tCol0] = c10;
    }
    if (tRow1 < m and tCol1 < n)
    {
        C[tRow1 * n + tCol1] = c11;
    }
}

__global__ void matMulTiled(const float *A,
                            const float *B,
                            float *C,
                            int m,
                            int n,
                            int k)
{
    int tRow = blockDim.y * blockIdx.y + threadIdx.y;
    int tCol = blockDim.x * blockIdx.x + threadIdx.x;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    __shared__ float aTile[TileSize][TileSize];
    __shared__ float bTile[TileSize][TileSize];
    float sum = 0.0f;

    int tileCnt = (k + TileSize - 1) / TileSize;
    for (int i = 0; i < tileCnt; ++i)
    {
        int offset = i * TileSize;
        if (tRow < m and tx + offset < k)
        {
            aTile[ty][tx] = A[tRow * k + tx + offset];
        }
        else
        {
            aTile[ty][tx] = 0;
        }
        if (ty + offset < k and tCol < n)
        {
            bTile[ty][tx] = B[(ty + offset) * n + tCol];
        }
        else
        {
            bTile[ty][tx] = 0;
        }
        __syncthreads();

        for (int j = 0; j < TileSize; ++j)
        {
            sum += aTile[ty][j] * bTile[j][tx];
        }
        __syncthreads();
    }

    if (tRow < m and tCol < n)
    {
        C[tRow * n + tCol] = sum;
    }
}

__global__ void matMulNaive(const float *A,
                            const float *B,
                            float *C,
                            int m,
                            int n,
                            int k)
{
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < m && col < n)
    {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            sum += A[row * k + i] * B[col + n * i];
        }

        C[row * n + col] = sum;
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
    int M = 4000;
    int K = 4000;
    int N = 4000;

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

    dim3 block(TileSize, TileSize);
    // dim3 grid(
    //     (N + block.x - 1) / block.x,
    //     (M + block.y - 1) / block.y);
    int doubleTile = TileSize * 2;
    int quadTile = TileSize * 4;
    dim3 grid(
        (N + quadTile - 1) / quadTile,
        (M + quadTile - 1) / quadTile);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // matMulTiled<<<grid, block>>>(dA, dB, dC, M, N, K);
    matMulTiled4x4<<<grid, block>>>(dA, dB, dC, M, N, K);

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