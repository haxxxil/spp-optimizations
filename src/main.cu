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
#include <chrono>      // For wall-clock timing

// Master macro to control timing output
#define ENABLE_TIMING 1

// Timing macros
#if ENABLE_TIMING
    // Wall-clock timing macros
    #define DECLARE_WALL_TIMER(name) \
        std::chrono::high_resolution_clock::time_point wall_start_##name, wall_end_##name;
        
    #define START_WALL_TIMER(name) \
        wall_start_##name = std::chrono::high_resolution_clock::now();
        
    #define END_WALL_TIMER(name) \
        wall_end_##name = std::chrono::high_resolution_clock::now();
        
    #define GET_WALL_TIMING(name, var) \
        auto var = std::chrono::duration_cast<std::chrono::milliseconds>(wall_end_##name - wall_start_##name).count();
            
    #define PRINT_WALL_TIMING(msg, time) \
        std::cout << msg << time << " ms" << std::endl;
#else
    // Empty wall-clock timing macros
    #define DECLARE_WALL_TIMER(name)
    #define START_WALL_TIMER(name)
    #define END_WALL_TIMER(name)
    #define GET_WALL_TIMING(name, var) float var = 0.0f;
    #define PRINT_WALL_TIMING(msg, time)
#endif

// Simple matrix multiplication kernel for partial computations
__global__ void matmulKernel(const float* A, const float* B, float* C, 
                            int n, int k, int m, int kStart, int kEnd) {
    // Calculate global thread indices
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check if within bounds
    if (row < n && col < m) {
        float sum = 0.0f;
        // Only process the assigned portion of k dimension
        for (int i = kStart; i < kEnd; ++i) {
            sum += A[row * k + i] * B[i * m + col];
        }
        
        // Always use atomic add since stream execution order isn't guaranteed
        atomicAdd(&C[row * m + col], sum);
    }
}

// Kernel to initialize the output matrix to zeros
__global__ void initializeMatrixKernel(float* C, int n, int m) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n && col < m) {
        C[row * m + col] = 0.0f;
    }
}

namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, 
                       int n, int k, int m) {
        // Declare all wall timers
        DECLARE_WALL_TIMER(total);
        DECLARE_WALL_TIMER(mmap);
        DECLARE_WALL_TIMER(malloc);
        DECLARE_WALL_TIMER(htod);
        DECLARE_WALL_TIMER(kernel);
        DECLARE_WALL_TIMER(dtoh);
        DECLARE_WALL_TIMER(cleanup);
        DECLARE_WALL_TIMER(filewrite);
        DECLARE_WALL_TIMER(streamCreation);
        
        // Start timing the total execution
        START_WALL_TIMER(total);

        DECLARE_WALL_TIMER(cudaInit);
        START_WALL_TIMER(cudaInit);
        cudaFree(0); // Reset GPU memory allocator to avoid fragmentation
        cudaDeviceSynchronize(); // Ensure all previous operations are complete
        END_WALL_TIMER(cudaInit);
        
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // Output matrix memory allocation using aligned malloc
        float* h_C = nullptr;
        const size_t alignment = 64; // 64-byte alignment (suitable for AVX-512)
        
        // Start the memory mapping timer
        START_WALL_TIMER(mmap);
        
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
        
        // End the memory mapping timer
        END_WALL_TIMER(mmap);
        
        // Start the malloc timer
        START_WALL_TIMER(malloc);
        
        // Configure number of streams (can be changed to 4 or 8 later)
        const int numStreams = 4;

        // Create CUDA streams
        START_WALL_TIMER(streamCreation);
        cudaStream_t streams[numStreams];
        for (int i = 0; i < numStreams; ++i) {
            cudaStreamCreate(&streams[i]);
        }
        END_WALL_TIMER(streamCreation);
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float) * n * k);
        cudaMalloc(&d_B, sizeof(float) * k * m);
        cudaMalloc(&d_C, sizeof(float) * n * m);
        
        // CPU result buffer allocation
        #ifdef _WIN32
            h_C = (float*)_aligned_malloc(sizeof(float) * n * m, alignment);
        #else
            if (posix_memalign((void**)&h_C, alignment, sizeof(float) * n * m) != 0) {
                std::cerr << "Error allocating aligned memory" << std::endl;
                return "";
            }
        #endif
        
        // End the malloc timer
        END_WALL_TIMER(malloc);
        
        // Start the host to device transfer timer
        START_WALL_TIMER(htod);
        
        // Copy data to GPU (using stream 0 for transfers)
        cudaMemcpyAsync(d_A, h_A, sizeof(float) * n * k, cudaMemcpyHostToDevice, streams[0]);
        cudaMemcpyAsync(d_B, h_B, sizeof(float) * k * m, cudaMemcpyHostToDevice, streams[0]);
        
        // Wait for transfers to complete before kernel execution
        cudaStreamSynchronize(streams[0]);
        
        // End the host to device transfer timer
        END_WALL_TIMER(htod);
        
        // Start the kernel execution timer
        START_WALL_TIMER(kernel);
        
        // Launch kernel configuration
        const int bx = 16;
        const int by = 16; // Typical block size for matrix operations
        
        // Calculate the portion of k dimension each stream will process
        int kPerStream = k / numStreams;
        
        // Initialize the output matrix to zeros
        dim3 Db(bx, by);  // Thread block dimensions
        dim3 Dg((m + bx - 1) / bx, (n + by - 1) / by);  // Grid dimensions
        
        // Zero out the result matrix before computing
        cudaMemset(d_C, 0, sizeof(float) * n * m);
        cudaDeviceSynchronize();
        
        // Launch kernels across streams
        for (int i = 0; i < numStreams; ++i) {
            int kStart = i * kPerStream;
            int kEnd = (i == numStreams - 1) ? k : (i + 1) * kPerStream; // Ensure last stream handles any remainder
            
            // Launch kernel on this stream
            matmulKernel<<<Dg, Db, 0, streams[i]>>>(d_A, d_B, d_C, n, k, m, kStart, kEnd);
        }
        
        // Synchronize all streams to ensure kernels are completed
        for (int i = 0; i < numStreams; ++i) {
            cudaStreamSynchronize(streams[i]);
        }
        
        // End the kernel execution timer
        END_WALL_TIMER(kernel);
        
        // Start the device to host transfer timer
        START_WALL_TIMER(dtoh);
        
        // Copy result back (using stream 0)
        cudaMemcpyAsync(h_C, d_C, sizeof(float) * n * m, cudaMemcpyDeviceToHost, streams[0]);
        cudaStreamSynchronize(streams[0]);
        
        // End the device to host transfer timer
        END_WALL_TIMER(dtoh);
        
        // Start the cleanup timer
        START_WALL_TIMER(cleanup);
        
        // Destroy streams
        for (int i = 0; i < numStreams; ++i) {
            cudaStreamDestroy(streams[i]);
        }
        
        // GPU Cleanup
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        
        // Unmap files and close file descriptors
        munmap(h_A, filesize_A);
        munmap(h_B, filesize_B);
        close(fd_A);
        close(fd_B);

        cudaDeviceSynchronize(); // Ensure all operations are complete before cleanup
        
        // End the cleanup timer
        END_WALL_TIMER(cleanup);
        
        // Start the file write timer
        START_WALL_TIMER(filewrite);
        
        // Use buffered write for better performance
        const size_t BUFFER_SIZE = 16 * 1024 * 1024; // 16MB buffer
        char* buffer = new char[BUFFER_SIZE];
        sol_file.rdbuf()->pubsetbuf(buffer, BUFFER_SIZE);
        
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C), sizeof(float)*n*m);
        sol_file.close(); // Explicitly close the file to ensure writing is complete
        
        delete[] buffer;
        
        // Free the aligned memory
        #ifdef _WIN32
            _aligned_free(h_C);
        #else
            free(h_C);
        #endif
        
        // End the file write timer
        END_WALL_TIMER(filewrite);
        
        // End timing the total execution
        END_WALL_TIMER(total);
        
        // Get and print all timing results
        GET_WALL_TIMING(cudaInit, cudaInit_time);
        GET_WALL_TIMING(total, total_time);
        GET_WALL_TIMING(mmap, mmap_time);
        GET_WALL_TIMING(malloc, malloc_time);
        GET_WALL_TIMING(htod, htod_time);
        GET_WALL_TIMING(kernel, kernel_time);
        GET_WALL_TIMING(dtoh, dtoh_time);
        GET_WALL_TIMING(cleanup, cleanup_time);
        GET_WALL_TIMING(filewrite, filewrite_time);
        GET_WALL_TIMING(streamCreation, streamCreation_time);
        
        // Print all timing results
        std::cout << "=== Performance Timings ===" << std::endl;
        std::cout << "Using " << numStreams << " CUDA streams" << std::endl;
        PRINT_WALL_TIMING("Total execution time:     ", total_time);
        PRINT_WALL_TIMING("CUDA initialization time: ", cudaInit_time);
        PRINT_WALL_TIMING("Stream creation time:     ", streamCreation_time);
        PRINT_WALL_TIMING("Memory mapping time:      ", mmap_time);
        PRINT_WALL_TIMING("Memory allocation time:   ", malloc_time);
        PRINT_WALL_TIMING("Host to device copy time: ", htod_time);
        PRINT_WALL_TIMING("Kernel execution time:    ", kernel_time);
        PRINT_WALL_TIMING("Device to host copy time: ", dtoh_time);
        PRINT_WALL_TIMING("Cleanup time:             ", cleanup_time);
        PRINT_WALL_TIMING("File write time:          ", filewrite_time);
        
        return sol_path;
    }
}
