#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>
#include <sys/mman.h>  // For mmap
#include <sys/stat.h>  // For file stats
#include <fcntl.h>     // For file opening
#include <unistd.h>    // For close


// Simple matrix multiplication kernel
__global__ void matmulKernel(const float* A, const float* B, float* C, 
                            int n, int k, int m) {
    // Calculate global thread indices
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check if within bounds
    if (row < n && col < m) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            sum += A[row * k + i] * B[i * m + col];
        }
        C[row * m + col] = sum;
    }
}

namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, 
                       int n, int k, int m) {
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // Output matrix memory allocation
        auto h_C = std::make_unique<float[]>(n*m);
        
        // Memory map input matrices
        // Open the first matrix file
        int fd_A = open(m1_path.c_str(), O_RDONLY);
        if (fd_A == -1) {
            std::cerr << "Error opening first matrix file" << std::endl;
            return "";
        }
        
        // Get file size for A
        struct stat statbuf_A;
        fstat(fd_A, &statbuf_A);
        size_t filesize_A = statbuf_A.st_size;
        
        // Map file A into memory
        float* h_A = (float*)mmap(NULL, filesize_A, PROT_READ, MAP_PRIVATE, fd_A, 0);
        if (h_A == MAP_FAILED) {
            std::cerr << "Error mapping first matrix file" << std::endl;
            close(fd_A);
            return "";
        }
        
        // Open the second matrix file
        int fd_B = open(m2_path.c_str(), O_RDONLY);
        if (fd_B == -1) {
            std::cerr << "Error opening second matrix file" << std::endl;
            munmap(h_A, filesize_A);
            close(fd_A);
            return "";
        }
        
        // Get file size for B
        struct stat statbuf_B;
        fstat(fd_B, &statbuf_B);
        size_t filesize_B = statbuf_B.st_size;
        
        // Map file B into memory
        float* h_B = (float*)mmap(NULL, filesize_B, PROT_READ, MAP_PRIVATE, fd_B, 0);
        if (h_B == MAP_FAILED) {
            std::cerr << "Error mapping second matrix file" << std::endl;
            munmap(h_A, filesize_A);
            close(fd_A);
            close(fd_B);
            return "";
        }
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float) * n * k);
        cudaMalloc(&d_B, sizeof(float) * k * m);
        cudaMalloc(&d_C, sizeof(float) * n * m);
        
        // Copy data to GPU
        cudaMemcpy(d_A, h_A, sizeof(float) * n * k, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, sizeof(float) * k * m, cudaMemcpyHostToDevice);
        
        // Launch kernel (basic configuration)
        const int BLOCK_SIZE = 16; // Typical block size for matrix operations
        dim3 Db(BLOCK_SIZE, BLOCK_SIZE);  // Thread block dimensions
        dim3 Dg((m + BLOCK_SIZE - 1) / BLOCK_SIZE, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);  // Grid dimensions
        size_t Ns = 0;  // No shared memory
        cudaStream_t S = 0;  // Default stream
        
        matmulKernel<<< Dg, Db, Ns, S >>>(d_A, d_B, d_C, n, k, m);
        
        // Copy result back
        cudaMemcpy(h_C.get(), d_C, sizeof(float) * n * m, cudaMemcpyDeviceToHost);
        
        // GPU Cleanup
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        
        // Unmap files and close file descriptors
        munmap(h_A, filesize_A);
        munmap(h_B, filesize_B);
        close(fd_A);
        close(fd_B);
        
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C.get()), sizeof(float)*n*m);
        
        return sol_path;
    }
}
