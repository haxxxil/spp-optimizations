#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>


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
        std::string sol_path = std::filesystem::temp_directory_path() / "student_histogram.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream input_fs(input_path, std::ios::binary);
        
        // Read input data on host
        const auto input_data = std::make_unique<int[]>(N);
        input_fs.read(reinterpret_cast<char*>(input_data.get()), sizeof(int) * N);
        input_fs.close();
        
        // Allocate and initialize histogram on host
        auto histogram = std::make_unique<int[]>(B);
        for (int i = 0; i < B; i++) histogram[i] = 0;
        
        // Allocate device memory
        int *d_input, *d_histogram;
        cudaMalloc((void**)&d_input, sizeof(int) * N);
        cudaMalloc((void**)&d_histogram, sizeof(int) * B);
        
        // Copy data to device
        cudaMemcpy(d_input, input_data.get(), sizeof(int) * N, cudaMemcpyHostToDevice);
        cudaMemset(d_histogram, 0, sizeof(int) * B);
        
        // Launch kernel
        // Choose appropriate grid and block dimensions
        int threadsPerBlock = 256;
        int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
        // Limit the number of blocks if needed
        if (blocksPerGrid > 65535) blocksPerGrid = 65535;
        
        computeHistogramKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_histogram, N, B);
        
        // Copy result back to host
        cudaMemcpy(histogram.get(), d_histogram, sizeof(int) * B, cudaMemcpyDeviceToHost);
        
        // Cleanup
        cudaFree(d_input);
        cudaFree(d_histogram);
        
        // Write output
        sol_fs.write(reinterpret_cast<const char*>(histogram.get()), sizeof(int) * B);
        sol_fs.close();
        
        return sol_path;
    }
}