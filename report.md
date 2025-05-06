# CUDA Matrix Multiplication: Implementation and Optimization Report

## Introduction
This project implements high-performance matrix multiplication using CUDA, with the main logic in `main.cu`. The goal is to leverage GPU parallelism and memory hierarchy to accelerate large matrix multiplications, and to compare these GPU-specific optimizations with those typically used for CPU implementations.

## Implementation Overview (`main.cu`)
The CUDA matrix multiplication kernel in `main.cu` multiplies two matrices A (n x k) and B (k x m) to produce C (n x m). The implementation focuses on three main optimizations:

### 1. Memory Mapping (mmap)
- **What:** Input matrices are memory-mapped from files using `mmap`, allowing efficient, zero-copy access to large datasets.
- **Why:** This reduces memory overhead and speeds up data loading, especially for large matrices that do not fit in RAM.
- **How:** The code opens the matrix files, maps them into memory, and directly accesses the data as float arrays, minimizing I/O bottlenecks.

### 2. Shared Tiled Memory
- **What:** The CUDA kernel uses shared memory tiles (`__shared__ float As[32][32], Bs[32][32]`) to load sub-blocks of A and B for each thread block.
- **Why:** Shared memory is much faster than global memory. By tiling, each element is loaded from global memory only once per tile, and reused by all threads in the block, reducing redundant memory accesses.
- **How:** Each thread block cooperatively loads a tile of A and B into shared memory, synchronizes, and computes partial sums for its output tile. This is repeated for all tiles covering the k dimension.

### 3. Read Coalescing
- **What:** The kernel arranges memory accesses so that consecutive threads read consecutive memory locations from global memory.
- **Why:** Coalesced reads maximize memory bandwidth utilization on the GPU, reducing memory latency and improving throughput.
- **How:** The tiling and indexing scheme ensures that threads in a warp access contiguous memory regions when loading tiles, both for A (row-major) and B (column-major access via transposed tile loading).

## Comparison with CPU Optimizations
On CPUs, high-performance matrix multiplication uses different (but related) optimization strategies:

- **Multi-level Tiling (Blocking):** CPUs use cache blocking to maximize data reuse in L1/L2/L3 caches, similar in spirit to GPU shared memory tiling, but adapted to the CPU cache hierarchy.
- **Vectorization:** Modern CPUs use SIMD instructions (e.g., AVX2/AVX-512) to process multiple elements in parallel within a core. This is often achieved via compiler auto-vectorization or explicit intrinsics.
- **OpenMP Parallelization:** CPUs use thread-level parallelism (OpenMP, TBB, etc.) to distribute work across multiple cores, whereas GPUs use thousands of lightweight threads.
- **NUMA Awareness:** On multi-socket systems, memory placement and access patterns are tuned to minimize cross-socket traffic.

## Performance Results
For a large matrix multiplication of size 4096 x 4096 x 4096, the total execution time on the grading server is **272 ms**, while the CUDA kernel itself takes only **40 ms**.

### GFLOPS Calculation
The number of floating-point operations for matrix multiplication (n x k) * (k x m) is:

    2 * n * k * m

For n = k = m = 4096:

    Operations = 2 * 4096 * 4096 * 4096 = 137,438,953,472 FLOPs

- **Total GFLOPS (overall):**

      137,438,953,472 FLOPs / 0.272 s ≈ 505.5 GFLOPS

- **Kernel GFLOPS (CUDA kernel only):**

      137,438,953,472 FLOPs / 0.040 s ≈ 3,435.97 GFLOPS

This demonstrates that the CUDA kernel achieves high computational throughput, but total runtime is affected by data movement and other overheads.

## Discussion
- **GPU vs CPU:**
    - GPUs excel at fine-grained parallelism and have much higher memory bandwidth, but require careful management of memory hierarchy (global, shared, registers) and coalesced access.
    - CPUs rely more on deep cache hierarchies, wide SIMD units, and thread-level parallelism.
- **Implementation in `main.cu`:**
    - The use of shared memory tiling and coalesced reads is analogous to cache blocking and vectorization on CPUs, but mapped to the GPU's architecture.
    - Memory mapping is less common on GPUs, but here it is used on the host side to efficiently load large matrices from disk.
    - The kernel is designed to maximize occupancy and minimize global memory traffic, which are key to GPU performance.

## Conclusion
This project demonstrates how classic matrix multiplication optimizations are adapted for CUDA. Shared memory tiling and coalesced access are critical for GPU performance, while memory mapping accelerates host-side data handling. Compared to CPU approaches (multi-level tiling, vectorization, OpenMP), the GPU implementation exploits massive parallelism and fast on-chip memory to achieve high throughput for large matrix multiplications.
