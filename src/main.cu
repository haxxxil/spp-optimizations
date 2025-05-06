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

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(error) << std::endl; \
            exit(1); \
        } \
    } while(0)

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

// Process data in chunks to handle very large inputs
void processDataInChunks(const int* h_input, int* d_histogram, int N, int B) {
    const size_t MAX_CHUNK_SIZE = 256 * 1024 * 1024; // 256M elements per chunk
    const int elementsPerChunk = static_cast<int>(MAX_CHUNK_SIZE);
    const int numChunks = (N + elementsPerChunk - 1) / elementsPerChunk;
    
    for (int chunk = 0; chunk < numChunks; chunk++) {
        int startIdx = chunk * elementsPerChunk;
        int chunkSize = std::min(elementsPerChunk, N - startIdx);
        
        // Skip empty chunks
        if (chunkSize <= 0) continue;
        
        // Set up kernel launch parameters
        int threadsPerBlock = 256;
        int blocksPerGrid = std::min(2048, (chunkSize + threadsPerBlock - 1) / threadsPerBlock);
        size_t sharedMemSize = B * sizeof(int);
        
        // Launch kernel for this chunk
        computeHistogramKernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(
            h_input + startIdx, d_histogram, chunkSize, B);
        
        // Check for kernel errors
        CUDA_CHECK(cudaGetLastError());
    }
    
    // Synchronize after all chunks are processed
    CUDA_CHECK(cudaDeviceSynchronize());
}

namespace solution {
    std::string compute(const std::string &input_path, int N, int B) {
        TIMER_START(total);
        
        std::string sol_path = std::filesystem::temp_directory_path() / "student_histogram.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        
        TIMER_START(cuda_init);
        CUDA_CHECK(cudaFree(0));  // Initialize CUDA context
        TIMER_END(cuda_init);
        
        // Memory map the input file
        TIMER_START(mmap_input);
        int fd = open(input_path.c_str(), O_RDONLY);
        if (fd == -1) {
            std::cerr << "Error opening input file: " << input_path << std::endl;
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
        
        // Allocate pinned memory on host (device-accessible)
        int* host_pinned_data = nullptr;
        CUDA_CHECK(cudaHostAlloc((void**)&host_pinned_data, expected_size, cudaHostAllocMapped));
        
        // Memory map the file for reading
        const int* file_data = static_cast<const int*>(mmap(nullptr, sb.st_size, 
                                                           PROT_READ, MAP_PRIVATE, fd, 0));
        if (file_data == MAP_FAILED) {
            std::cerr << "Error memory mapping input file" << std::endl;
            cudaFreeHost(host_pinned_data);
            close(fd);
            return "";
        }
        
        // Copy data from file mapping to pinned memory
        std::memcpy(host_pinned_data, file_data, expected_size);
        
        // Unmap the file data since we've copied it to pinned memory
        munmap((void*)file_data, sb.st_size);
        close(fd);
        TIMER_END(mmap_input);
        
        // Allocate and initialize histogram on host
        TIMER_START(host_init);
        auto histogram = std::make_unique<int[]>(B);
        for (int i = 0; i < B; i++) histogram[i] = 0;
        TIMER_END(host_init);
        
        // Get device pointer to pinned memory and allocate device memory for histogram
        TIMER_START(device_alloc);
        int *d_histogram;
        const int* d_input = nullptr;
        
        // Get device pointer to pinned memory
        CUDA_CHECK(cudaHostGetDevicePointer((void**)&d_input, (void*)host_pinned_data, 0));
        
        // Allocate histogram on device
        CUDA_CHECK(cudaMalloc((void**)&d_histogram, sizeof(int) * B));
        CUDA_CHECK(cudaMemset(d_histogram, 0, sizeof(int) * B));
        TIMER_END(device_alloc);
        
        // Process the data in chunks to handle large inputs
        TIMER_START(kernel);
        processDataInChunks(d_input, d_histogram, N, B);
        TIMER_END(kernel);
        
        // Copy result back to host
        TIMER_START(d2h_copy);
        CUDA_CHECK(cudaMemcpy(histogram.get(), d_histogram, sizeof(int) * B, cudaMemcpyDeviceToHost));
        TIMER_END(d2h_copy);
        
        // Cleanup
        TIMER_START(cleanup);
        CUDA_CHECK(cudaFree(d_histogram));
        CUDA_CHECK(cudaFreeHost(host_pinned_data));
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