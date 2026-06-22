# CUDA入门

## 基础概念

### 1. CUDA 在做什么？

CUDA 的核心思想是：

**把大量相互独立、逻辑相同的小任务交给 GPU 上很多线程同时做。**

### 2. Host 和 Device

CUDA 里经常出现两个词：

| 名词   | 含义                                  |
| ------ | ------------------------------------- |
| Host   | CPU 端，也就是普通 C++ 程序运行的地方 |
| Device | GPU 端，也就是 CUDA kernel 运行的地方 |

### 3. Kernel 是什么？

CUDA 里的  **kernel** ，就是在 GPU 上运行的函数。

### 4. Thread、Block、Grid

这是 CUDA 入门最重要的概念。

CUDA 线程不是一个个单独启动的，而是按层级组织：

<pre class="overflow-visible! px-0!" data-start="1481" data-end="1655"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute end-1.5 top-1 z-2 md:end-2 md:top-1"></div><div class="relative"><div class="pe-11 pt-3"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span>Grid</span><br/><span> ├── Block 0</span><br/><span> │    ├── Thread 0</span><br/><span> │    ├── Thread 1</span><br/><span> │    ├── Thread 2</span><br/><span> │    └── ...</span><br/><span> ├── Block 1</span><br/><span> │    ├── Thread 0</span><br/><span> │    ├── Thread 1</span><br/><span> │    └── ...</span><br/><span> └── ...</span></code></pre></div></div></div></div></div></div></div></div></div></div></div></div></div></pre>

### 5. 每个线程怎么知道自己该算哪个元素？

这是 vector add 的核心。

在 kernel 里面，每个线程都能拿到自己的编号：

<pre class="overflow-visible! px-0!" data-start="2124" data-end="2168"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">threadIdx</span><span>.x</span><br/><span class="ͼm">blockIdx</span><span>.x</span><br/><span class="ͼm">blockDim</span><span>.x</span></code></pre></div></div></div></div></div></div></div></div></div></div></div></div></div></div></pre>

### 6. cudaMalloc：在 GPU 上分配内存

普通 C++ 里你可能写：

<pre class="overflow-visible! px-0!" data-start="3537" data-end="3572"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">float</span><span>* </span><span class="ͼm">a</span><span> = </span><span class="ͼg">new</span><span></span><span class="ͼm">float</span><span>[</span><span class="ͼm">n</span><span>];</span></code></pre></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></div></div></pre>

CUDA 里在 GPU 上分配内存，要用：

<pre class="overflow-visible! px-0!" data-start="3597" data-end="3631"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">cudaMalloc</span><span>(&</span><span class="ͼm">d_a</span><span>, </span><span class="ͼm">size</span><span>);</span></code></pre></div></div></div></div></div></div></div></div></div></div></div></div></div></div></pre>

### 7. cudaMemcpy：CPU 和 GPU 之间拷贝数据

数据从 CPU 拷贝到 GPU：

<pre class="overflow-visible! px-0!" data-start="3832" data-end="3894"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">cudaMemcpy</span><span>(</span><span class="ͼm">d_a</span><span>, </span><span class="ͼm">h_a</span><span>, </span><span class="ͼm">size</span><span>, </span><span class="ͼm">cudaMemcpyHostToDevice</span><span>);</span></code></pre></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></div></div></div></pre>

数据从 GPU 拷贝回 CPU：

<pre class="overflow-visible! px-0!" data-start="3914" data-end="3976"><div class="relative w-full mt-4 mb-1"><div class=""><div class="contents"><div class="border border-token-border-light border-radius-3xl corner-superellipse/1.1 rounded-3xl"><div class="relative h-full w-full border-radius-3xl bg-token-bg-elevated-secondary corner-superellipse/1.1 overflow-clip rounded-3xl lxnfua_clipPathFallback"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class=""><div class="relative"><div class=""><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><pre class="cm-content q9tKkq_readonly m-0"><code><span class="ͼm">cudaMemcpy</span><span>(</span><span class="ͼm">h_c</span><span>, </span><span class="ͼm">d_c</span><span>, </span><span class="ͼm">size</span><span>, </span><span class="ͼm">cudaMemcpyDeviceToHost</span><span>);</span></code></pre></div></div></div></div></div></div></div></div></div></div></div></div></div></div></pre>

### 8. 编译

```bash
nvcc src.cu -o src
./src
```

## vectorAdd

- <<<blocksPerGrid, threadsPerBlock>>>
- vectorAdd: memory-bound elementwise

### cuda计时

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start); //让事件在GPU里开始排队

vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);

cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms = 0.0f;
cudaEventElapsedTime(&ms, start, stop);
```

- cudaEvent->GPU时间戳
- cudaDeviceSynchronize->等待做完，cudaEventSynchronize->等待事件（stop事件在GPU里排队在核函数后）

### cuda错误

`cudaError_t` -> 错误码

`cudaGetErrorString(err)`

## grid-stride loop 与内存访问合并

### grid-stride loop复用线程

```cpp
__global__ void vectorAdd(float *l, float *r, float *result, int n)
{
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < n; i += stride)
    {
        result[i] = l[i] + r[i];
    }
}
```

### 内存访问合并

- GPU喜欢一个线程束warp全都访问相邻的内存，这时它可以把这些访存合并进行

### AoS与SoA

- **AoS** ，Array of Structures
  - 结构体的数组
  - 如果访问里面的连续结构体，实际上内存访问可能不是连续的
- SoA，Structure of Arrays
  - e.g.
  - ```cpp
    struct Particles
    {
        float *x;
        float *y;
        float *z;
    };
    ```
  - 如果所有线程读取 x[i]，访问就是连续的
  - 在 GPU 上，很多时候 SoA 比 AoS 更友好
  - 如果 kernel 经常只访问结构体里的某几个字段，SoA 往往更容易做到合并访问

## 归约求和 reduceSum

### memory分类

- **global memory**，也就是通过 `cudaMalloc` 分配的显存
  - 容量大，但是延迟高。
- shared memory 是另一种内存：`__shared__ float tile[256];`
  - 容量小，但是速度快，并且一个 block 内的线程可以共享。
  - shared memory 是 block 内共享，不是整个 grid 共享。

### __syncthreads()

- 等待同一个 block 内所有线程都执行到这里之后，再继续往下走：block 内屏障同步

- > [!caution]
  >
  > 不能让同一个 block 内有些线程执行 `__syncthreads()`，有些线程不执行
  >
  > `__syncthreads()` 本身必须对整个 block 内的线程路径一致。

### 基础归约Reduce 求和

```c++
__global__ void blockReduceSum(float *input, float *partialSums, int n)
{
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < n)
    {
        sdata[tid] = input[i];
    }
    else
    {
        sdata[tid] = 0.0f;
    }

    __syncthreads();//搬数据

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            sdata[tid] += sdata[tid + stride];//128-1：sdata[0] + sdata[64] -> sdata[0]
        }

        __syncthreads();
    }//把A~B范围内的数据两两相加压缩到A~B/2范围

    if (tid == 0)
    {
        partialSums[blockIdx.x] = sdata[0];//本Block的部分和
    }
}
```

### global memory、shared memory 和 register

- register
  - 线程私有，速度最快，数量有限
- shared memory
  - 速度快，block 内线程共享，需要 __syncthreads() 来协调，容量有限

- global memory
  - 容量最大，速度相对慢，跨 block 可见

### 动态 shared memory

```c++
extern __shared__ float sdata[];
```

启动时

```c++
func<<<gridDim, blockDim, dynamicSharedMemoryBytes>>>()
```

### 一些关键字

- \_\_device\_\_：函数运行在 GPU 上，并且只能被 GPU 代码调用。

```
__global__  // GPU kernel，CPU 调用，GPU 执行
__device__  // GPU 普通函数，GPU 调用，GPU 执行
__host__    // CPU 函数，CPU 调用，CPU 执行，默认
```

- \_\_inline\_\_：内联建议

- `warpSize`：32

### __shfl_down_sync函数

```c++
__shfl_down_sync(mask, val, offset)
```

- 在同一个 warp 内，让当前线程拿到后面某个线程的寄存器内变量值。
- mask：0xffffffff（每个bit表示warp中的那个线程参不参与offset）
- val：变量名
- warp内的一个线程通常命名为lane
- 一个block最多1024线程，也就是最多32个warp

### 优化的 ReduceSum

```c++
__inline__ __device__ float warpReduceSum(float val)
{
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    return val;
}

__global__ void reduceSumV3(const float *input, float *partialSums, int n)
{
    __shared__ float warpSums[32];

    int tid = threadIdx.x;
    int lane = tid % warpSize;
    int warpId = tid / warpSize;

    int gridSize = blockDim.x * gridDim.x * 2;

    float sum = 0.0f;

    for (int i = blockIdx.x * blockDim.x * 2 + tid; //grid-stride loop
         i < n;
         i += gridSize)
    {
        sum += input[i];

        if (i + blockDim.x < n)
        {
            sum += input[i + blockDim.x];
        }
    }
    
    //一个warp里的每个lane拿到了i，i+blockDim.x，以及之后grid同样相对位置的所有值的部分和

    sum = warpReduceSum(sum);//warp内的线程reduce求和

    if (lane == 0)
    {
        warpSums[warpId] = sum;
    }

    __syncthreads();

    sum = 0.0f;

    if (warpId == 0)//复用0号warp来求和warp部分和
    {
        int numWarps = (blockDim.x + warpSize - 1) / warpSize; //向上取整

        if (lane < numWarps)
        {
            sum = warpSums[lane];
        }

        sum = warpReduceSum(sum);

        if (lane == 0)
        {
            partialSums[blockIdx.x] = sum;
            /**
            一个block内：
            每个线程先拿双份的值，把物理相邻的下一个block的活也干了
            再把下N个grid对应位置的值也拿了，直到超出范围；
            每个warp内归约，用shuffle效率很高
            32*32=1024，刚好借用第0个warp来归约部分和
            得到这个block（实际上为两个相邻block）的部分和
            */
        }
    }
}
```

- block 内用 shared memory 协作
  - 一个 block 内的线程可以通过 shared memory 合并结果。
- warp 内用 shuffle 协作
  - 直接交换寄存器数据，减少 shared memory 和同步开销。

## 矩阵转置 transpose

### Tiled transpose

- 直接转置：读连续，写不连续
- 分块：把不连续的操作转移到shared memory里，让global里写连续
- 分块：32x32？让一个warp的线程读取横着的连续32个元素写入缓存里

### Bank conflict

- 一个SM里的shared memory是一个32路低位交叉编址的存储器，每个区块为一个Bank，宽度为1字=4B
- 一个float32正好是一个bank的宽度，如果tile设为32x32，一列中的所有元素将正好落入一个bank中
- 一个bank只能串行读写不同地址的内存（如果是同地址的则可以转发），导致转置读取时读效率低
- 将tile一行设为33宽，正好一列中的每个元素将落入不同的bank

### 代码

```c++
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
```

## 矩阵乘法 MatMul

### NaiveMatMul

```c++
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
            sum += A[row * k + i] * B[col + n * i]; //一个线程负责把一行*一列加起来
        }

        C[row * n + col] = sum;
    }
}
```

> [!tip]
>
> ！？慢慢？！：global memory 中的 A/B 数据被大量重复读取

### tiled MatMul

- 每个线程只单独负责一个元素，导致很多线程会重复读取同一批数据（同一行的线程会反复读取同一行，同一列的线程会反复读取同一列）
- 分块读入shared memory，分块累加

```c++
const int TileSize = 16;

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
    for (int i = 0; i < tileCnt; ++i) // Tile分别在A上沿行滑动，在B上沿列滑动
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

        for (int j = 0; j < 16; ++j) // 累积部分和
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
```

- ATile和BTile在A和B上分别沿行、列滑动
- 线程内部累积部分和，最后填入C
- 对于一个Block内来说，除了BlockTile所在的16*16之外，其他元素都只读了一次，减少了重复读取

> [!important]
>
> 此处TILE=16 比 TILE=32和TILE=8都快
>
> TILE=8 的问题是：block 太小，数据复用不够，计算密度低
>
> TILE=32 的问题是：单个 block 太大，SM 上可同时驻留的 block 数可能减少，调度灵活性变差，同步成本变高
>
> 而 TILE=16刚好是一个比较好的折中点。

> [!tip]
>
> 有点弱！？：每个线程只算一个 C 元素，计算粒度太小

### 和tiledTranspose的区别

- tiledTranspose是为了改善访存合并
- tiledMatMul是为了提高数据复用率，减少重复读取

### register tiling / thread tile：2x2内分块

- 一个线程一个计算密度太低，线程的生命周期开销远超计算开销
- 一个线程内完成2x2的区域计算
- 读2x1 1x2 -> 算2x2

```c++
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
```

- 注意这种方式启动时grid的x/y方向都要减半
  - `dim3 grid((N + doubleTile - 1) / doubleTile,(M + doubleTile - 1) / doubleTile);`


> [!note]
>
> shared memory tiled 是 block 级复用，register tiling 是线程级复用。

> [!tip]
>
> 这么强！？：一个线程计算多个 C 元素，多个累加器放在寄存器里，大幅提高每个线程的计算量和数据复用率

### 4x4内分块

- 更通用的代码 $\downarrow$

```c++
__global__ void matMulTiled4x4(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K)
{
    int quadTile = TileSize * 4;
    int tSize = 4;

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
```

- 比2x2更快
- 提高了 arithmetic intensity 计算密度，也就是计算量 / 访存量

> [!note]
>
> 如果继续无限加大register tile，每个线程需要的寄存器增多，会导致每个 SM 能同时运行的线程变少，甚至可能发生 register spill，把寄存器溢出到 local memory（和global memory位于同一个区域，速度相近）

> A、B、C：4000x4000
>
> Naive：2500GFLOPS
> TILE=8：3200 GFLOPS
> TILE=16：4100 GFLOPS
> TILE=32：3500 GFLOPS
> 2x2 register tile：11000 GFLOPS
> 4x4 register tile：17000 GFLOPS

### 进一步优化

**向量化存取**

```c++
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
```

- 通过强转的方式用float4来加载并排且不会溢出的四个float，减少load指令

**增大BK：减少Tile数**

- 减少同步开销，提高单次shared memory利用率

**shared memory 访问方式**

```c++
for (int i = 0; i < TM; ++i)
{
    aReg[i] = ATile[threadRow + i][k];
}

for (int j = 0; j < TN; ++j)
{
    bReg[j] = BTile[k][threadCol + j]; // <-- 这里会存在 bank conflict
}
// 对一个线程来说，连着读BTile的8个float很舒服
// 但对于一个warp来说，它们的读取起始点间隔32B，那每4个线程就会和下4个线程起冲突
```

**连续访问会更快？**

- 尝试将A矩阵转置存储，这样累加计算时一个线程内读取是连续的
  - 结果：速度变慢
- `aReg[i] = ATile[threadRow + i][k];`而`int threadRow = ty * TM;`
  - ATile的读取位置只和ty有关
  - block(16,16)->一个warp内是ty=x与ty=x+1的32个线程
  - 这32个线程只有两种ty，它们很有可能会在同时读同一个数据，触发广播

> [!note]
>
> shared memory 里，“连续访问”不一定总比“多个线程读同一个地址”更快

**减少BTile的Bank Conflict**

```c++
constexpr int B_GROUP = 8;
constexpr int B_STRIDE = 12;
constexpr int B_SMEM_COLS = (BN / B_GROUP) * B_STRIDE;
__shared__ float ATile[BM][BK];
__shared__ float BTile[BK][B_SMEM_COLS]; // 让每8列占12个float的位置
// 0,8,16,24,32...(每4线程冲突) -> 0,12,24,36,48,60,72,84,96...(每8线程冲突)

int smemBCol(int logicalCol)
{
    return (logicalCol / B_GROUP) * B_STRIDE + (logicalCol % B_GROUP);
}
```

> 16500GFLOPS -> 18500GFLOPS
