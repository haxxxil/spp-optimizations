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
#include <cassert>
#include <cstring>

#define HANDLE_ERROR(x) assert(x == cudaSuccess);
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
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, 0);
        if (!deviceProp.canMapHostMemory)
            exit(1);
        cudaSetDeviceFlags(cudaDeviceMapHost);
        TIMER_END(cuda_init);
        
        // Memory map the input file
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
        
        // First allocate device-accessible pinned memory on host
        int* pinned_input_data = nullptr;
        HANDLE_ERROR(cudaHostAlloc((void**)&pinned_input_data, expected_size, cudaHostAllocMapped));
        
        // Memory map the file
        const int* file_data = static_cast<const int*>(mmap(nullptr, sb.st_size, 
                                                           PROT_READ, MAP_PRIVATE, fd, 0));
        if (file_data == MAP_FAILED) {
            std::cerr << "Error memory mapping input file" << std::endl;
            cudaFreeHost(pinned_input_data);
            close(fd);
            return "";
        }
        
        // Copy data from file mapping to pinned memory
        std::memcpy(pinned_input_data, file_data, expected_size);
        
        // Unmap the file data since we've copied it to pinned memory
        munmap((void*)file_data, sb.st_size);
        close(fd);
        TIMER_END(mmap_input);
        
        // Allocate and initialize histogram on host
        TIMER_START(host_init);
        auto histogram = std::make_unique<int[]>(B);
        for (int i = 0; i < B; i++) histogram[i] = 0;
        TIMER_END(host_init);
        
        // Allocate device memory for histogram only and register host memory for input
        TIMER_START(device_alloc);
        int *d_histogram;
        
        // Get device pointer to the pinned memory - no need to register it again
        // since we allocated it with cudaHostAllocMapped flag
        const int* d_input;
        HANDLE_ERROR(cudaHostGetDevicePointer((void**)&d_input, (void*)pinned_input_data, 0));
        
        // Allocate histogram on device (small enough to keep on device)
        cudaMalloc((void**)&d_histogram, sizeof(int) * B);
        cudaMemset(d_histogram, 0, sizeof(int) * B);
        TIMER_END(device_alloc);
        
        // Launch kernel
        int threadsPerBlock = 256;
        int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
        // Limit blocks if needed for hardware constraints
        if (blocksPerGrid > 1024) blocksPerGrid = 1024;
        
        // Allocate shared memory for each block's partial histogram
        size_t sharedMemSize = B * sizeof(int);
        
        TIMER_START(kernel);
        cudaDeviceSynchronize();  // Ensure previous kernel execution is done
        computeHistogramKernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(d_input, d_histogram, N, B);
        cudaDeviceSynchronize();  // Make sure kernel execution is done before timing
        TIMER_END(kernel);
        
        // Copy result back to host
        TIMER_START(d2h_copy);
        cudaMemcpy(histogram.get(), d_histogram, sizeof(int) * B, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();  // Ensure copy is done before timing
        TIMER_END(d2h_copy);
        
        // Cleanup
        TIMER_START(cleanup);
        cudaFree(d_histogram);
        HANDLE_ERROR(cudaHostUnregister((void*)pinned_input_data));
        cudaFreeHost(pinned_input_data);
        TIMER_END(cleanup);
        
        // Write output
        TIMER_START(host_write);
        sol_fs.write(reinterpret_cast<const char*>(histogram.get()), sizeof(int) * B);
        sol_fs.close();
        TIMER_END(host_write);
        
        TIMER_END(total);
        return sol_path;
    }
}