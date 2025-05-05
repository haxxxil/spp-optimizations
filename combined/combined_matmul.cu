#include <iostream>
#include <functional>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <filesystem>
#include <exception>
#include <memory>
#include <fstream>
#include <immintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cuda_runtime.h>

// Timing macros for performance measurement
#define ENABLE_TIMING 1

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

// Solution namespace with the compute function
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
        
        // Calculate file sizes manually (don't use fstat)
        size_t filesize_A = sizeof(float) * n * k;
        size_t filesize_B = sizeof(float) * k * m;
        
        // Memory map input matrices
        // Open the first matrix file
        int fd_A = open(m1_path.c_str(), O_RDONLY);
        if (fd_A == -1) {
            std::cerr << "Error opening first matrix file" << std::endl;
            return "";
        }
        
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
        
        // Configure number of streams (can be changed to 2, 4 or 8)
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

// Utility function for graceful termination
void __terminate_gracefully(const std::string &msg) noexcept {
    std::cout << -1 << std::endl;
    std::cerr << msg << std::endl;
    exit(EXIT_SUCCESS);
}

// Main function that runs the tester
int main(int argc, char *argv[]) {
    #if defined(__cpp_lib_filesystem)
        // Header available
    #else
        __terminate_gracefully("<filesystem> header is not supported by this compiler");
    #endif
    
    try {
        // Parse arguments
        if(argc < 3) __terminate_gracefully("Usage: ./combined_matmul.out <n> <k> <m> <optional:seed>");    
        std::random_device rd;
        std::mt19937 rng(argc > 4 ? std::atoi(argv[4]) : rd());
        std::int32_t n = std::atoi(argv[1]), k = std::atoi(argv[2]), m = std::atoi(argv[3]);
        
        // Utility function for generating random floats
        std::function<float(void)> generateRandomfloat = [&](){
            static std::uniform_real_distribution<float> distribution(0, 100.0);
            return distribution(rng);
        };
        
        // Create test matrices
        std::string m1_path = std::filesystem::temp_directory_path() / ("1-" + std::to_string(n) + "x" + std::to_string(k) + ".dat");
        std::string m2_path = std::filesystem::temp_directory_path() / ("2-" + std::to_string(k) + "x" + std::to_string(m) + ".dat");
        std::cout << "[1/5] Looking for input file(s)" << std::endl;
        
        // Matrix generation or loading function
        auto gen_mat = [&](std::string &file_path, int num_rows, int num_cols){
            auto mat = std::make_unique<float[]>(num_rows * num_cols);
            if(std::filesystem::exists(file_path)) {
                std::cout << "\t- Input file: " << file_path << " found, using existing input file" << std::endl;
                std::ifstream in_fs(file_path, std::ios::binary);
                in_fs.read(reinterpret_cast<char*>(mat.get()), sizeof(float) * num_rows * num_cols);
            }
            else{
                std::cout << "\t- Input file not found. Creating new test data: " << file_path << std::endl;
                std::ofstream out_fs(file_path, std::ios::binary);
                for(std::int32_t i=0; i < num_rows * num_cols; i++) mat[i] = generateRandomfloat();
                out_fs.write(reinterpret_cast<char*>(mat.get()), sizeof(float) * num_rows * num_cols);
            }
            return std::move(mat);
        };
        
        // Generate or load the matrices
        auto m1 = gen_mat(m1_path, n, k), m2 = gen_mat(m2_path, k, m);
        
        // Create or load the reference solution
        std::string sol_path = std::filesystem::temp_directory_path() / ("sol-" + std::to_string(n) + "x" + std::to_string(m) + ".dat");
        std::cout << "[2/5] Looking for verification file " << sol_path << std::endl;
        
        if(std::filesystem::exists(sol_path)) {
            std::cout << "[3/5] Verification file found, using existing verification data" << std::endl;
        } else {
            std::cout << "[3/5] Verification file not found. Creating new verification data" << std::endl;
            auto result = std::make_unique<float[]>(n*m);
            for (int i = 0; i < n; i++)
                for (int l = 0; l < k; ++l) {
                    // result[i*m + j] = 0;
                    for (int j=0; j<m; j++) 
                        result[i*m + j] += m1[i*k + l] * m2[l*m + j];
                }
            std::ofstream sol_fs(sol_path, std::ios::binary);
            sol_fs.write(reinterpret_cast<char*>(result.get()), sizeof(float) * n * m);
        }
        
        // Release memory for matrices no longer needed
        m1.reset(); m2.reset();
        
        std::cout << "[4/5] Running CUDA matrix multiplication solution" << std::endl;
        
        // Time the solution's execution
        auto start = std::chrono::high_resolution_clock::now();
        const std::string student_sol_path = solution::compute(m1_path, m2_path, n, k, m);
        auto stop = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
        
        std::cout << "[5/5] Verifying solution" << std::endl;
        
        // Verify the solution against the reference
        std::int32_t fd_sol = open(sol_path.c_str(), O_RDONLY);
        std::int32_t fd_student = open(student_sol_path.c_str(), O_RDONLY);
        const std::size_t file_size = n * m;
        const auto sol_data = reinterpret_cast<float*>(mmap(nullptr, file_size * sizeof(float), PROT_READ, MAP_PRIVATE, fd_sol, 0));
        const auto student_data = reinterpret_cast<float*>(mmap(nullptr, file_size * sizeof(float), PROT_READ, MAP_PRIVATE, fd_student, 0));
        
        // Set error threshold and verify
        constexpr const float error_threshold = 1e-3f;
        std::uint32_t remaining = 0;
        
        #ifdef __AVX512F__
            const __m512 threshold_vec = _mm512_set1_ps(error_threshold);
            for (std::uint32_t i = 0; i + 16 <= file_size; i += 16) {
                __m512 sol_vec = _mm512_loadu_ps(sol_data + i);
                __m512 student_vec = _mm512_loadu_ps(student_data + i);
                __m512 abs_diff_vec = _mm512_max_ps(_mm512_sub_ps(sol_vec, student_vec), _mm512_sub_ps(student_vec, sol_vec));
                __m512 scaled_threshold_vec = _mm512_mul_ps(sol_vec, threshold_vec);
                __mmask16 mask = _mm512_cmp_ps_mask(abs_diff_vec, scaled_threshold_vec, _CMP_GT_OQ);
                if(mask) {
                    __terminate_gracefully("Solution has higher scaled error than required.");
                }
            }
            remaining = file_size % 16;
        #else 
            const __m256 threshold_vec = _mm256_set1_ps(error_threshold);
            for (std::uint32_t i = 0; i + 8 <= file_size; i += 8) {
                __m256 sol_vec = _mm256_loadu_ps(sol_data + i);
                __m256 student_vec = _mm256_loadu_ps(student_data + i);
                __m256 abs_diff_vec = _mm256_max_ps(_mm256_sub_ps(sol_vec, student_vec), _mm256_sub_ps(student_vec, sol_vec));
                __m256 scaled_threshold_vec = _mm256_mul_ps(sol_vec, threshold_vec);
                __m256 mask = _mm256_cmp_ps(abs_diff_vec, scaled_threshold_vec, _CMP_GT_OQ);
                std::int32_t mask_result = _mm256_movemask_ps(mask);
                if(mask_result) {
                    __terminate_gracefully("Solution has higher scaled error than required.");
                }
            }
            remaining = file_size % 8;
        #endif
        
        // Check remaining elements
        for (std::uint32_t i = file_size - remaining; i < file_size; ++i) {
            float sol_val = sol_data[i];
            float student_val = student_data[i];
            float abs_diff = std::abs(sol_val - student_val);
            float rel_error = abs_diff / sol_val;
            if (rel_error > error_threshold) {
                __terminate_gracefully("Solution has higher relative error than required: " + std::to_string(rel_error));
            }
        }

        // Cleanup
        munmap(sol_data, file_size * sizeof(float));
        munmap(student_data, file_size * sizeof(float));
        close(fd_sol);
        close(fd_student);
        std::filesystem::remove(student_sol_path);
        
        std::cout << "Overall execution time: " << duration.count() << " ms" << std::endl;
        std::cout << "✓ Solution verified successfully!" << std::endl;
    
    } catch(const std::exception &e) {
        __terminate_gracefully(e.what());
    }
    
    return EXIT_SUCCESS;
}