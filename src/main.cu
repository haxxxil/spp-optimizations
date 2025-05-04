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
    // CUDA event timing macros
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
        
    // Wall-clock timing macros
    #define DECLARE_WALL_TIMER(name) 
        // std::chrono::high_resolution_clock::time_point wall_start_##name, wall_end_##name;
        
    #define START_WALL_TIMER(name) \
        auto wall_start_##name = std::chrono::high_resolution_clock::now();
        
    #define END_WALL_TIMER(name) \
        auto wall_end_##name = std::chrono::high_resolution_clock::now();
        
    #define GET_WALL_TIMING(name, var) \
        auto var = std::chrono::duration_cast<std::chrono::milliseconds>(wall_end_##name - wall_start_##name).count();
            
    #define PRINT_WALL_TIMING(msg, time) \
        std::cout << msg << time << " ms" << std::endl;
#else
    // Empty CUDA event timing macros
    #define DECLARE_TIMING_EVENTS(name)
    #define START_TIMING(name)
    #define END_TIMING(name)
    #define GET_TIMING(name, var) float var = 0.0f;
    #define PRINT_TIMING_RESULT(msg, time)
    #define DESTROY_TIMING_EVENTS(name)
    
    // Empty wall-clock timing macros
    #define DECLARE_WALL_TIMER(name)
    #define START_WALL_TIMER(name)
    #define END_WALL_TIMER(name)
    #define GET_WALL_TIMING(name, var) float var = 0.0f;
    #define PRINT_WALL_TIMING(msg, time)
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
        auto start = std::chrono::high_resolution_clock::now();
        // Create CUDA events for timing
        DECLARE_TIMING_EVENTS(total);
        DECLARE_TIMING_EVENTS(mmap);
        DECLARE_TIMING_EVENTS(malloc);
        DECLARE_TIMING_EVENTS(htod);
        DECLARE_TIMING_EVENTS(kernel);
        DECLARE_TIMING_EVENTS(dtoh);
        DECLARE_TIMING_EVENTS(cleanup);
        
        // Create wall-clock timers for timing
        DECLARE_WALL_TIMER(total);
        DECLARE_WALL_TIMER(mmap);
        DECLARE_WALL_TIMER(malloc);
        DECLARE_WALL_TIMER(htod);
        DECLARE_WALL_TIMER(kernel);
        DECLARE_WALL_TIMER(dtoh);
        DECLARE_WALL_TIMER(cleanup);
        DECLARE_WALL_TIMER(filewrite);
        
        // Start timing total execution
        START_TIMING(total);
        START_WALL_TIMER(total);
        
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // Output matrix memory allocation using aligned malloc
        float* h_C = nullptr;
        const size_t alignment = 64; // 64-byte alignment (suitable for AVX-512)
        #ifdef _WIN32
            h_C = (float*)_aligned_malloc(sizeof(float) * n * m, alignment);
        #else
            if (posix_memalign((void**)&h_C, alignment, sizeof(float) * n * m) != 0) {
                std::cerr << "Error allocating aligned memory" << std::endl;
                return "";
            }
        #endif
        
        // Start timing memory mapping
        START_TIMING(mmap);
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
        
        // End timing memory mapping
        END_TIMING(mmap);
        END_WALL_TIMER(mmap);
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Start timing GPU memory allocation
        START_TIMING(malloc);
        START_WALL_TIMER(malloc);
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float) * n * k);
        cudaMalloc(&d_B, sizeof(float) * k * m);
        cudaMalloc(&d_C, sizeof(float) * n * m);
        
        // End timing GPU memory allocation
        END_TIMING(malloc);
        END_WALL_TIMER(malloc);
        
        // Start timing host to device transfer
        START_TIMING(htod);
        START_WALL_TIMER(htod);
        
        // Copy data to GPU
        cudaMemcpy(d_A, h_A, sizeof(float) * n * k, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B, sizeof(float) * k * m, cudaMemcpyHostToDevice);
        
        // End timing host to device transfer
        END_TIMING(htod);
        END_WALL_TIMER(htod);
        
        // Launch kernel configuration
        const int bx = 16;
        const int by = 16; // Typical block size for matrix operations
        dim3 Db(bx, by);  // Thread block dimensions
        dim3 Dg((m + bx - 1) / bx, (n + by - 1) / by);  // Grid dimensions
        size_t Ns = 0;  // No shared memory
        cudaStream_t S = 0;  // Default stream
        
        // Start timing kernel execution
        START_TIMING(kernel);
        START_WALL_TIMER(kernel);
        
        // Launch kernel
        matmulKernel<<< Dg, Db, Ns, S >>>(d_A, d_B, d_C, n, k, m);
        
        // End timing kernel execution
        END_TIMING(kernel);
        END_WALL_TIMER(kernel);
        
        // Start timing device to host transfer
        START_TIMING(dtoh);
        START_WALL_TIMER(dtoh);
        
        // Copy result back
        cudaMemcpy(h_C, d_C, sizeof(float) * n * m, cudaMemcpyDeviceToHost);
        
        // End timing device to host transfer
        END_TIMING(dtoh);
        END_WALL_TIMER(dtoh);
        
        // Start timing cleanup
        START_TIMING(cleanup);
        START_WALL_TIMER(cleanup);
        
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
        END_WALL_TIMER(cleanup);
        
        // Start timing file write operation
        START_WALL_TIMER(filewrite);
        
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C), sizeof(float)*n*m);
        sol_file.close(); // Explicitly close the file to ensure writing is complete

        // Free the aligned memory
        #ifdef _WIN32
            _aligned_free(h_C);
        #else
            free(h_C);
        #endif
        // End timing file write operation
        END_WALL_TIMER(filewrite);
        
        // End timing total execution
        END_TIMING(total);
        END_WALL_TIMER(total);
        
        // Calculate elapsed times
        GET_TIMING(total, total_time);
        GET_TIMING(mmap, mmap_time);
        GET_TIMING(malloc, malloc_time);
        GET_TIMING(htod, htod_time);
        GET_TIMING(kernel, kernel_time);
        GET_TIMING(dtoh, dtoh_time);
        GET_TIMING(cleanup, cleanup_time);
        
        GET_WALL_TIMING(total, wall_total_time);
        GET_WALL_TIMING(mmap, wall_mmap_time);
        GET_WALL_TIMING(malloc, wall_malloc_time);
        GET_WALL_TIMING(htod, wall_htod_time);
        GET_WALL_TIMING(kernel, wall_kernel_time);
        GET_WALL_TIMING(dtoh, wall_dtoh_time);
        GET_WALL_TIMING(cleanup, wall_cleanup_time);
        GET_WALL_TIMING(filewrite, wall_filewrite_time);
        
        // Print timing information if enabled
        PRINT_TIMING_RESULT("CUDA Total time: ", total_time);
        PRINT_TIMING_RESULT("Memory mapping time: ", mmap_time);
        PRINT_TIMING_RESULT("GPU memory allocation time: ", malloc_time);
        PRINT_TIMING_RESULT("Host to device transfer time: ", htod_time);
        PRINT_TIMING_RESULT("Kernel time: ", kernel_time);
        PRINT_TIMING_RESULT("Device to host transfer time: ", dtoh_time);
        PRINT_TIMING_RESULT("Cleanup time: ", cleanup_time);
        
        PRINT_WALL_TIMING("Wall-clock total time: ", wall_total_time);
        PRINT_WALL_TIMING("Wall-clock memory mapping time: ", wall_mmap_time);
        PRINT_WALL_TIMING("Wall-clock GPU memory allocation time: ", wall_malloc_time);
        PRINT_WALL_TIMING("Wall-clock host to device transfer time: ", wall_htod_time);
        PRINT_WALL_TIMING("Wall-clock kernel time: ", wall_kernel_time);
        PRINT_WALL_TIMING("Wall-clock device to host transfer time: ", wall_dtoh_time);
        PRINT_WALL_TIMING("Wall-clock cleanup time: ", wall_cleanup_time);
        PRINT_WALL_TIMING("Wall-clock file writing time: ", wall_filewrite_time);
        
        
        
        // Destroy all events
        DESTROY_TIMING_EVENTS(total);
        DESTROY_TIMING_EVENTS(mmap);
        DESTROY_TIMING_EVENTS(malloc);
        DESTROY_TIMING_EVENTS(htod);
        DESTROY_TIMING_EVENTS(kernel);
        DESTROY_TIMING_EVENTS(dtoh);
        DESTROY_TIMING_EVENTS(cleanup);

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        std::cout << "Total time taken: " << duration << " ms" << std::endl;
        
        return sol_path;
    }
}
