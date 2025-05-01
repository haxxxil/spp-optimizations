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

// Master macro to control timing output
#define ENABLE_TIMING 1

// Timing macros
#if ENABLE_TIMING
    #define DECLARE_TIMING_EVENTS(name) \
        cudaEvent_t start_##name, end_##name; \
        cudaEventCreate(&start_##name); \
        cudaEventCreate(&end_##name);

    #define START_TIMING(name) \
        cudaEventRecord(start_##name);

    #define END_TIMING(name) \
        cudaEventRecord(end_##name); \
        cudaEventSynchronize(end_##name);

    #define GET_TIMING(name, var) \
        float var = 0.0f; \
        cudaEventElapsedTime(&var, start_##name, end_##name);

    #define PRINT_TIMING_RESULT(msg, time) \
        std::cout << msg << time << " ms" << std::endl;
        
    #define DESTROY_TIMING_EVENTS(name) \
        cudaEventDestroy(start_##name); \
        cudaEventDestroy(end_##name);
#else
    #define DECLARE_TIMING_EVENTS(name)
    #define START_TIMING(name)
    #define END_TIMING(name)
    #define GET_TIMING(name, var) float var = 0.0f;
    #define PRINT_TIMING_RESULT(msg, time)
    #define DESTROY_TIMING_EVENTS(name)
#endif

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
        // Create CUDA events for timing
        DECLARE_TIMING_EVENTS(total);
        DECLARE_TIMING_EVENTS(mmap);
        DECLARE_TIMING_EVENTS(malloc);
        DECLARE_TIMING_EVENTS(htod);
        DECLARE_TIMING_EVENTS(kernel);
        DECLARE_TIMING_EVENTS(dtoh);
        DECLARE_TIMING_EVENTS(cleanup);
        
        // Start timing total execution
        START_TIMING(total);
        
        // Create output file path
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        size_t output_size = sizeof(float) * n * m;
        
        // Create and resize output file
        int fd_C = open(sol_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, (mode_t)0666);
        if (fd_C == -1) {
            std::cerr << "Error opening output file" << std::endl;
            return "";
        }
        
        // Resize the file to fit the output matrix
        if (lseek(fd_C, output_size - 1, SEEK_SET) == -1) {
            std::cerr << "Error setting output file size" << std::endl;
            close(fd_C);
            return "";
        }
        
        // Write a single byte at the end to actually resize the file
        if (write(fd_C, "", 1) != 1) {
            std::cerr << "Error writing to output file" << std::endl;
            close(fd_C);
            return "";
        }
        
        // Memory map the output file
        float* h_C = (float*)mmap(NULL, output_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_C, 0);
        if (h_C == MAP_FAILED) {
            std::cerr << "Error mapping output file" << std::endl;
            close(fd_C);
            return "";
        }
        
        // Start timing memory mapping
        START_TIMING(mmap);
        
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
        
        // End timing memory mapping
        END_TIMING(mmap);
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Start timing GPU memory allocation
        START_TIMING(malloc);
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float) * n * k);
        cudaMalloc(&d_B, sizeof(float) * k * m);
        cudaMalloc(&d_C, sizeof(float) * n * m);
        
        // End timing GPU memory allocation
        END_TIMING(malloc);
        
        // Start timing host to device transfer
        START_TIMING(htod);
        
        // Copy data to GPU
        cudaMemcpy(d_A, h_A, sizeof(float) * n * k, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, sizeof(float) * k * m, cudaMemcpyHostToDevice);
        
        // End timing host to device transfer
        END_TIMING(htod);
        
        // Launch kernel configuration
        const int BLOCK_SIZE = 16; // Typical block size for matrix operations
        dim3 Db(BLOCK_SIZE, BLOCK_SIZE);  // Thread block dimensions
        dim3 Dg((m + BLOCK_SIZE - 1) / BLOCK_SIZE, (n + BLOCK_SIZE - 1) / BLOCK_SIZE);  // Grid dimensions
        size_t Ns = 0;  // No shared memory
        cudaStream_t S = 0;  // Default stream
        
        // Start timing kernel execution
        START_TIMING(kernel);
        
        // Launch kernel
        matmulKernel<<< Dg, Db, Ns, S >>>(d_A, d_B, d_C, n, k, m);
        
        // End timing kernel execution
        END_TIMING(kernel);
        
        // Start timing device to host transfer
        START_TIMING(dtoh);
        
        // Copy result back
        cudaMemcpy(h_C, d_C, sizeof(float) * n * m, cudaMemcpyDeviceToHost);
        
        // End timing device to host transfer
        END_TIMING(dtoh);
        
        // Start timing cleanup
        START_TIMING(cleanup);
        
        // GPU Cleanup
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        
        // Unmap files and close file descriptors
        munmap(h_A, filesize_A);
        munmap(h_B, filesize_B);
        close(fd_A);
        close(fd_B);
        
        // End timing cleanup
        END_TIMING(cleanup);
        
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C.get()), sizeof(float)*n*m);
        sol_file.close(); // Explicitly close the file to ensure writing is complete
        
        // End timing file write operation
        END_WALL_TIMER(filewrite);
        
        // End timing total execution
        END_TIMING(total);
        
        // Calculate elapsed times
        GET_TIMING(total, total_time);
        GET_TIMING(mmap, mmap_time);
        GET_TIMING(malloc, malloc_time);
        GET_TIMING(htod, htod_time);
        GET_TIMING(kernel, kernel_time);
        GET_TIMING(dtoh, dtoh_time);
        GET_TIMING(cleanup, cleanup_time);
        
        // Print timing information if enabled
        PRINT_TIMING_RESULT("Total execution time: ", total_time);
        PRINT_TIMING_RESULT("Memory mapping time: ", mmap_time);
        PRINT_TIMING_RESULT("GPU memory allocation time: ", malloc_time);
        PRINT_TIMING_RESULT("Host to device transfer time: ", htod_time);
        PRINT_TIMING_RESULT("Kernel execution time: ", kernel_time);
        PRINT_TIMING_RESULT("Device to host transfer time: ", dtoh_time);
        PRINT_TIMING_RESULT("Cleanup time: ", cleanup_time);
        
        // Destroy all events
        DESTROY_TIMING_EVENTS(total);
        DESTROY_TIMING_EVENTS(mmap);
        DESTROY_TIMING_EVENTS(malloc);
        DESTROY_TIMING_EVENTS(htod);
        DESTROY_TIMING_EVENTS(kernel);
        DESTROY_TIMING_EVENTS(dtoh);
        DESTROY_TIMING_EVENTS(cleanup);
        
        return sol_path;
    }
}
