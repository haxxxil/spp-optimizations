#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>
#include <chrono>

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
    // Calculate global thread index
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Stride pattern to handle cases where N > total number of threads
    for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
        // Ensure value is within bounds before incrementing
        int value = input[i];
        if (value >= 0 && value < B) {
            atomicAdd(&histogram[value], 1);
        }
    }
}

namespace solution {
    std::string compute(const std::string &input_path, int N, int B) {
        TIMER_START(total);
        
        std::string sol_path = std::filesystem::temp_directory_path() / "student_histogram.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream input_fs(input_path, std::ios::binary);
        
        // Read input data on host
        TIMER_START(host_read);
        const auto input_data = std::make_unique<int[]>(N);
        input_fs.read(reinterpret_cast<char*>(input_data.get()), sizeof(int) * N);
        input_fs.close();
        TIMER_END(host_read);
        
        // Allocate and initialize histogram on host
        TIMER_START(host_init);
        auto histogram = std::make_unique<int[]>(B);
        for (int i = 0; i < B; i++) histogram[i] = 0;
        TIMER_END(host_init);
        
        // Allocate device memory
        TIMER_START(device_alloc);
        int *d_input, *d_histogram;
        cudaMalloc((void**)&d_input, sizeof(int) * N);
        cudaMalloc((void**)&d_histogram, sizeof(int) * B);
        TIMER_END(device_alloc);
        
        // Copy data to device
        TIMER_START(h2d_copy);
        cudaMemcpy(d_input, input_data.get(), sizeof(int) * N, cudaMemcpyHostToDevice);
        cudaMemset(d_histogram, 0, sizeof(int) * B);
        TIMER_END(h2d_copy);
        
        // Launch kernel
        // Choose appropriate grid and block dimensions
        int threadsPerBlock = 256;
        int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
        // Limit the number of blocks if needed
        if (blocksPerGrid > 65535) blocksPerGrid = 65535;
        
        TIMER_START(kernel);
        computeHistogramKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_histogram, N, B);
        cudaDeviceSynchronize();  // Make sure kernel execution is done before timing
        TIMER_END(kernel);
        
        // Copy result back to host
        TIMER_START(d2h_copy);
        cudaMemcpy(histogram.get(), d_histogram, sizeof(int) * B, cudaMemcpyDeviceToHost);
        TIMER_END(d2h_copy);
        
        // Cleanup
        TIMER_START(cleanup);
        cudaFree(d_input);
        cudaFree(d_histogram);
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