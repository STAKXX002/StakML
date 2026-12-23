# Matrix Multiply

Matrix multiply is the single most important operation in a neural network. Every `Linear` layer is one matmul. The speed of matmul determines the speed of training. Understanding *why* the naive version is slow — and how tiling fixes it — is the foundation of CPU and GPU linear algebra.

## The naive algorithm

$$C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} B_{k,j}$$

Three nested loops, $O(M \cdot K \cdot N)$ multiply-adds. For a $1024 \times 1024$ square multiply: ~1 billion multiply-adds. This is trivially correct but slow on modern CPUs because of memory access patterns.

## Why the naive version is slow: memory hierarchy

Modern CPUs have three levels of cache:

![Typical CPU memory hierarchy comparing L1, L2, L3 caches and DRAM](images/cpu_memory_hierarchy.svg)

The naive algorithm's inner loop iterates over column `j` of `B`:

```cpp
for (j = 0; j < N; ++j)
    C[i][j] += A[i][k] * B[k][j];   // B[k][j], B[k][j+1], B[k][j+2]...
```

`B[k][j]` and `B[k][j+1]` are adjacent in memory (row-major). But when we move to the next `k`, we jump a full row — `N` floats — forward in memory. For large `N`, that row doesn't fit in L1, causing cache misses on every `k` iteration.

## The fix: blocking (tiling)

The idea: instead of accessing one element of `B` per inner iteration, load a *tile* (a small submatrix) of `B` into cache and reuse it as many times as possible before it gets evicted.

![Tiled matrix multiply diagram showing A tile, B tile, and partial C tile](images/matmul_tiling.svg)

In `include/stakml/tensor.hpp`, the CPU implementation lives in three private static helpers (`matmul_2d_cpu`, `matmul_A_BT_2d_cpu`, `matmul_AT_B_2d_cpu`) taking `bool parallel`:

```cpp
const size_t BLOCK = 64;
#pragma omp parallel for schedule(static) collapse(2) if(parallel)
for (size_t i = 0; i < M; i += BLOCK) {
    for (size_t j = 0; j < N; j += BLOCK) {
        for (size_t k = 0; k < K; k += BLOCK) {
            size_t i_end = std::min(i + BLOCK, M);
            size_t j_end = std::min(j + BLOCK, N);
            size_t k_end = std::min(k + BLOCK, K);
            for (size_t ii = i; ii < i_end; ++ii) {
                for (size_t kk = k; kk < k_end; ++kk) {
                    float a_ik = A[ii*K + kk];   // scalar - stays in register
                    #pragma omp simd
                    for (size_t jj = j; jj < j_end; ++jj) {
                        C[ii*N + jj] += a_ik * B[kk*N + jj];
                    }
                }
            }
        }
    }
}
```

Key details:

- **`BLOCK = 64`**: one $64 \times 64$ float tile is 16 KB (fits in a typical 32 KB L1d cache); all three tiles (`A`, `B`, `C`) total 48 KB and spill into L2 (256 KB–1 MB typical; this machine's Ryzen 7 8840HS has 32 KiB L1d and 1 MiB L2 per core, 16 MiB shared L3).
- **`a_ik` hoisted**: kept in a register across the inner `jj` loop — zero memory reads for `A` in the inner loop.
- **`#pragma omp simd`**: enables SIMD vectorization (e.g. AVX2) along the contiguous `jj` loop.
- **`collapse(2)` + `if(parallel)`**: OpenMP parallelizes both `i` and `j` tile loops together for 2-D and small-batch 3-D calls, and skips the inner team when an outer batch loop is already parallelized.

## The three matmul variants

The backward pass needs not just $C = A B$ but also $dA = dC \, B^{\mathsf{T}}$ and $dB = A^{\mathsf{T}} dC$. Rather than calling `.transpose()` (which makes a tensor non-contiguous), StakML provides three blocked kernels that handle the transposed access patterns directly:

| Function | Computes | 2-D shapes | 3-D shapes | Used for |
|---|---|---|---|---|
| `matmul(A, B)` | $A B$ | $(M,K) \times (K,N) \to (M,N)$ | $(B,M,K) \times (B,K,N) \to (B,M,N)$ | forward pass |
| `matmul_A_BT(A, B)` | $A B^{\mathsf{T}}$ | $(M,K) \times (N,K) \to (M,N)$ | $(B,M,K) \times (B,N,K) \to (B,M,N)$ | backward: $dA = dC \, B^{\mathsf{T}}$ |
| `matmul_AT_B(A, B)` | $A^{\mathsf{T}} B$ | $(M,K) \times (M,N) \to (K,N)$ | $(B,M,K) \times (B,M,N) \to (B,K,N)$ | backward: $dB = A^{\mathsf{T}} dC$ |

## Batched 3-D matmul with autograd

`Tensor::matmul`, `Tensor::matmul_A_BT`, `Tensor::matmul_AT_B`, and `ops::matmul` support both 2-D and batched 3-D tensors with matching batch dimension $B$ (no batch broadcasting).

![Batched 3-D matmul diagram showing per-batch slices, gradient shapes, and OpenMP dispatch](images/batched_matmul.svg)

### Equations and shapes

- **Forward** with $A : (B, M, K)$, $W : (B, K, N)$, $C : (B, M, N)$:
  $$C_{b,i,j} = \sum_{k=0}^{K-1} A_{b,i,k} W_{b,k,j} \qquad \text{for } b \in \{0, \dots, B-1\}$$
- **Backward** with upstream gradient $g_C : (B, M, N)$ (computed in `ops::matmul` via `dC.matmul_A_BT(*b)` and `a->matmul_AT_B(dC)`, then accumulated flat via `accumulate`):
  $$g_A \mathrel{+}= dA, \quad dA_{b} = g_{C,b} W_{b}^{\mathsf{T}} \qquad \bigl(g_C : (B,M,N),\; W : (B,K,N) \implies dA, g_A : (B,M,K)\bigr)$$
  $$g_W \mathrel{+}= dW, \quad dW_{b} = A_{b}^{\mathsf{T}} g_{C,b} \qquad \bigl(A : (B,M,K),\; g_C : (B,M,N) \implies dW, g_W : (B,K,N)\bigr)$$

### Worked numeric example

Take $B = 2, M = 2, K = 2, N = 2$:

- $A_0 = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix},\; W_0 = \begin{bmatrix} 1 & 0 \\ 2 & 1 \end{bmatrix}$ → $C_0 = A_0 W_0 = \begin{bmatrix} 5 & 2 \\ 11 & 4 \end{bmatrix}$
- $A_1 = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix},\; W_1 = \begin{bmatrix} 3 & 1 \\ -1 & 2 \end{bmatrix}$ → $C_1 = A_1 W_1 = \begin{bmatrix} 7 & 0 \\ -3 & 6 \end{bmatrix}$

Suppose the upstream gradients are:

- $g_{C,0} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}$, $g_{C,1} = \begin{bmatrix} 0 & 1 \\ -1 & 1 \end{bmatrix}$

Then each batch slice differentiates independently:

- $dA_0 = g_{C,0} W_0^{\mathsf{T}} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 0 & 2 \end{bmatrix}$,
  $dW_0 = A_0^{\mathsf{T}} g_{C,0} = \begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 6 \\ 2 & 8 \end{bmatrix}$
- $dA_1 = g_{C,1} W_1^{\mathsf{T}} = \begin{bmatrix} 0 & 1 \\ -1 & 1 \end{bmatrix}\begin{bmatrix} 3 & -1 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ -2 & 3 \end{bmatrix}$,
  $dW_1 = A_1^{\mathsf{T}} g_{C,1} = \begin{bmatrix} 2 & 0 \\ -1 & 3 \end{bmatrix}\begin{bmatrix} 0 & 1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 0 & 2 \\ -3 & 2 \end{bmatrix}$

So $dA$ has shape $(2, 2, 2)$ and $dW$ has shape $(2, 2, 2)$, accumulated into `a->grad()` and `b->grad()`.

### Why it works

Each batch index $b$ is a completely independent 2-D matrix multiply with no cross-batch coupling in either forward or backward. Because inputs are required to be contiguous, slice $b$ sits at fixed flat offsets `b * M * K`, `b * K * N`, and `b * M * N`, so the 3-D path reuses the exact same 2-D blocked kernels with zero extra allocations and disjoint output slices.

### Validation and threading (matching `tensor.hpp`)

- **Contiguity:** Non-contiguous 3-D inputs throw `std::runtime_error` (call `.contiguous()` first).
- **Shapes & ranks:** Mixed 2-D/3-D ranks, ranks other than 2 or 3, batch mismatches, and inner/outer dimension mismatches all throw `std::runtime_error`.
- **OpenMP dispatch:**
  - If `B >= omp_get_max_threads()`, the outer batch loop runs with `#pragma omp parallel for schedule(static)` and each slice calls the 2-D kernel with `parallel = false` (no nested OpenMP teams).
  - If `B < omp_get_max_threads()`, the batch loop runs serially and each slice calls the 2-D kernel with `parallel = true`, so small batches still parallelize across the `(i, j)` (or `(k, n)`) blocks inside each matmul.
- **Backends:** The 2-D path keeps the existing `STAKML_CUDA` (cuBLAS) and `STAKML_VULKAN` guards unchanged; batched 3-D runs on the OpenMP CPU path.

## GPU backends

On a typical discrete NVIDIA GPU, the same tiling principle applies with different memory latency/bandwidth numbers:

![Typical GPU memory hierarchy comparing registers, shared memory, and global memory](images/gpu_memory_hierarchy.svg)

The naive GPU kernel (`src/backend/cuda/matmul_naive.cu`, one thread per output element) reads `A` and `B` directly from global memory. The shared-memory tiled kernel (`src/backend/cuda/matmul_tiled.cu`, `TILE = 16`) stages `TILE × TILE` submatrices into on-chip shared memory with two `__syncthreads()` barriers per tile step:

```cpp
__shared__ float As[TILE][TILE];   // tile of A in shared mem
__shared__ float Bs[TILE][TILE];   // tile of B in shared mem

// All threads in a block cooperatively load one tile from global mem
As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
__syncthreads();

// Each thread computes its partial dot product from the tile
for (int k = 0; k < TILE; ++k)
    acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
__syncthreads();
```

Each global memory byte is loaded once per tile and reused `TILE` times (16× fewer global reads for `TILE = 16`).

Current backend status in this repo:

- **Phase 1 (shipped, wired into `tensor.hpp`):** `include/stakml/cuda/matmul.cuh` wraps cuBLAS SGEMM for the three 2-D matmul variants — used as the default 2-D path only when built with `-DSTAKML_CUDA=ON` (otherwise `tensor.hpp` uses the OpenMP CPU path).
- **Phase 2 (shipped as `stakml_cuda_kernels`):** `src/backend/cuda/matmul_naive.cu` and `src/backend/cuda/matmul_tiled.cu` are built when `-DSTAKML_CUDA=ON`, though `tensor.hpp` still routes 2-D GPU matmuls through cuBLAS.
- **Vulkan (opt-in, `-DSTAKML_VULKAN=ON`):** `tensor.hpp` also dispatches 2-D `matmul` to `VulkanMatmul`.
