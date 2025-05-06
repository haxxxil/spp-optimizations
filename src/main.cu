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
        
        // Memory map the file
        const int* input_data = static_cast<const int*>(mmap(nullptr, sb.st_size, 
                                                           PROT_READ, MAP_PRIVATE, fd, 0));
        if (input_data == MAP_FAILED) {
            std::cerr << "Error memory mapping input file" << std::endl;
            close(fd);
            return "";
        }
        TIMER_END(mmap_input);
        
        // Allocate and initialize histogram on host
        TIMER_START(host_init);
        auto histogram = std::make_unique<int[]>(B);
        for (int i = 0; i < B; i++) histogram[i] = 0;
        TIMER_END(host_init);
        
        // Allocate device memory
        TIMER_START(device_alloc);
        int *d_histogram;
        cudaMalloc((void**)&d_histogram, sizeof(int) * B);
        cudaMemset(d_histogram, 0, sizeof(int) * B);
        
        // Enhanced double buffering setup
        const int numBuffers = 2;  // Using 2 buffers for double buffering
        const int numChunks = 8;   // Process data in 8 chunks for better overlap
        cudaStream_t stream[numBuffers];
        int *d_input[numBuffers];
        
        for (int i = 0; i < numBuffers; i++) {
            cudaStreamCreate(&stream[i]);
            cudaMalloc((void**)&d_input[i], sizeof(int) * N / numChunks);  // Each buffer holds a fraction of the data
        }
        TIMER_END(device_alloc);
        
        // Double buffering implementation with multiple chunks
        TIMER_START(double_buffer);
        
        int threadsPerBlock = 256;
        int dataChunkSize = N / numChunks;
        int blocksPerGrid = (dataChunkSize + threadsPerBlock - 1) / threadsPerBlock;
        if (blocksPerGrid > 1024) blocksPerGrid = 1024;
        size_t sharedMemSize = B * sizeof(int);
        
        // Start by copying the first chunk to the first buffer
        cudaMemcpyAsync(d_input[0], input_data, sizeof(int) * dataChunkSize, 
                       cudaMemcpyHostToDevice, stream[0]);
        
        for (int i = 0; i < numChunks; i++) {
            int currentBuffer = i % numBuffers;
            int nextBuffer = (i + 1) % numBuffers;
            
            // For all chunks except the last one, start copying the next chunk
            if (i + 1 < numChunks) {
                const int* nextChunkPtr = input_data + (i + 1) * dataChunkSize;
                cudaMemcpyAsync(d_input[nextBuffer], nextChunkPtr, 
                               sizeof(int) * dataChunkSize, 
                               cudaMemcpyHostToDevice, stream[nextBuffer]);
            }
            
            // Process current chunk
            cudaStreamSynchronize(stream[currentBuffer]); // Ensure current chunk copy is complete
            computeHistogramKernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize, stream[currentBuffer]>>>
                (d_input[currentBuffer], d_histogram, dataChunkSize, B);
        }
        
        // Wait for all operations to complete
        cudaDeviceSynchronize();
        TIMER_END(double_buffer);
        
        // Copy result back to host
        TIMER_START(d2h_copy);
        cudaMemcpy(histogram.get(), d_histogram, sizeof(int) * B, cudaMemcpyDeviceToHost);
        TIMER_END(d2h_copy);
        
        // Cleanup
        TIMER_START(cleanup);
        for (int i = 0; i < numBuffers; i++) {
            cudaFree(d_input[i]);
            cudaStreamDestroy(stream[i]);
        }
        cudaFree(d_histogram);
        munmap((void*)input_data, sb.st_size);
        close(fd);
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