#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>
#include <chrono>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>  // For std::memcpy

// Timing macros
#define ENABLE_TIMING 1  // Master switch: set to 0 to disable all timing prints

#if ENABLE_TIMING
#define TIMER_START(name) auto start_##name = std::chrono::high_resolution_clock::now()
#define TIMER_END(name) \
    auto end_##name = std::chrono::high_resolution_clock::now(); \
    std::cout << "TIME[" #name "]: " << \
    std::chrono::duration_cast<std::chrono::microseconds>(end_##name - start_##name).count() / 1000.0 << " ms" << std::endl
#else
#define TIMER_START(name)
#define TIMER_END(name)
#endif

__global__ void computeHistogramKernel(const int* input, int* histogram, int N, int B) {
    // Allocate shared memory for per-block partial histogram
    extern __shared__ int partial_histogram[];
    
    // Initialize shared memory
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        partial_histogram[i] = 0;
    }
    __syncthreads();
    
    // Process input data with each thread handling its assigned element
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    
    // Each thread processes elements at tid, tid+stride, tid+2*stride, etc.
    for (int i = tid; i < N; i += stride) {
        int value = input[i];
        if (value >= 0 && value < B) {
            atomicAdd(&partial_histogram[value], 1);
        }
    }
    
    // Wait for all threads in the block to finish
    __syncthreads();
    
    // Merge partial histogram into global histogram
    for (int i = threadIdx.x; i < B; i += blockDim.x) {
        if (partial_histogram[i] > 0) {
            atomicAdd(&histogram[i], partial_histogram[i]);
        }
    }
}

namespace solution {
    std::string compute(const std::string &input_path, int N, int B) {
        TIMER_START(total);
        
        std::string sol_path = std::filesystem::temp_directory_path() / "student_histogram.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        
        TIMER_START(cuda_init);
        cudaFree(0);  // Initialize CUDA
        TIMER_END(cuda_init);
        
        // Memory map the input file - we'll copy from here to page-locked memory
        TIMER_START(mmap_input);
        int fd = open(input_path.c_str(), O_RDONLY);
        if (fd == -1) {
            std::cerr << "Error opening input file" << std::endl;
            return "";
        }
        
        // Get file size to verify it matches expected size
        struct stat sb;
        if (fstat(fd, &sb) == -1) {
            std::cerr << "Error getting file stats" << std::endl;
            close(fd);
            return "";
        }
        
        // Verify file size
        size_t expected_size = N * sizeof(int);
        if (sb.st_size != expected_size) {
            std::cerr << "File size mismatch: expected " << expected_size 
                      << " bytes, got " << sb.st_size << " bytes" << std::endl;
            close(fd);
            return "";
        }
        
        // Memory map the file
        const int* mmapped_input = static_cast<const int*>(mmap(nullptr, sb.st_size, 
                                                           PROT_READ, MAP_PRIVATE, fd, 0));
        if (mmapped_input == MAP_FAILED) {
            std::cerr << "Error memory mapping input file" << std::endl;
            close(fd);
            return "";
        }
        TIMER_END(mmap_input);
        
        // Allocate page-locked host memory for input and histogram
        TIMER_START(pinned_alloc);
        int *h_input, *h_histogram;
        cudaHostAlloc(&h_input, N * sizeof(int), cudaHostAllocMapped);
        cudaHostAlloc(&h_histogram, B * sizeof(int), cudaHostAllocMapped);
        
        // Copy from memory mapped file to pinned memory
        std::memcpy(h_input, mmapped_input, N * sizeof(int));
        
        // Initialize histogram
        for (int i = 0; i < B; i++) {
            h_histogram[i] = 0;
        }
        TIMER_END(pinned_alloc);
        
        // Get device pointers to the pinned memory
        TIMER_START(get_device_ptrs);
        int *d_input, *d_histogram;
        cudaHostGetDevicePointer(&d_input, h_input, 0);
        cudaHostGetDevicePointer(&d_histogram, h_histogram, 0);
        TIMER_END(get_device_ptrs);
        
        // Launch kernel
        int threadsPerBlock = 256;
        int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
        // Limit blocks if needed for hardware constraints
        if (blocksPerGrid > 1024) blocksPerGrid = 1024;
        
        // Allocate shared memory for each block's partial histogram
        size_t sharedMemSize = B * sizeof(int);
        
        TIMER_START(kernel);
        computeHistogramKernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(d_input, d_histogram, N, B);
        
        // Check for kernel errors
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "Kernel error: " << cudaGetErrorString(err) << std::endl;
        }
        
        cudaDeviceSynchronize();  // Make sure kernel execution is done before timing
        TIMER_END(kernel);
        
        // No need to copy results back since we're using zero-copy memory
        // The results are already in h_histogram
        
        // Cleanup
        TIMER_START(cleanup);
        cudaFreeHost(h_input);
        cudaFreeHost(h_histogram);
        munmap((void*)mmapped_input, sb.st_size);
        close(fd);
        TIMER_END(cleanup);
        
        // Write output
        TIMER_START(host_write);
        sol_fs.write(reinterpret_cast<const char*>(h_histogram), sizeof(int) * B);
        sol_fs.close();
        TIMER_END(host_write);
        
        TIMER_END(total);
        return sol_path;
    }
}