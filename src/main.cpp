#pragma GCC optimize("O3,unroll-loops")
#include <immintrin.h>
#include <stdio.h>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <omp.h>
#include <chrono>
#include <algorithm>

namespace solution {
    // Cache-aware blocking parameters optimized for the given architecture
    // These sizes are tuned for Intel Xeon Gold 6226R CPU
    constexpr int MC = 256; // L1 cache blocking parameter
    constexpr int KC = 512; // L2 cache blocking parameter
    constexpr int NC = 4096; // L3 cache blocking parameter
    
    // Micro-kernel blocking parameters for register blocking
    constexpr int MR = 8;  // 8 rows to maximize register usage
    constexpr int NR = 16; // 16 columns to maximize register usage

    // Helper function to pack matrix B into contiguous block for better cache access
    inline void pack_matrix_b(const float* B, float* B_packed, int k, int m, int k_start, int k_size, int m_start, int m_size) {
        // Parallelize the packing of matrix B across column blocks
        #pragma omp parallel for schedule(dynamic)
        for (int j = 0; j < m_size; j += NR) {
            const int j_max = std::min(m_size, j + NR);
            for (int p = 0; p < k_size; p++) {
                for (int jj = j; jj < j_max; jj++) {
                    B_packed[(j * k_size) + p * NR + (jj - j)] = 
                        B[(p + k_start) * m + (jj + m_start)];
                }
            }
        }
    }
    
    // Helper function to pack matrix A into contiguous block for better cache access
    inline void pack_matrix_a(const float* A, float* A_packed, int n, int k, int n_start, int n_size, int k_start, int k_size) {
        // Parallelize the packing of matrix A across row blocks
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n_size; i += MR) {
            const int i_max = std::min(n_size, i + MR);
            for (int p = 0; p < k_size; p++) {
                for (int ii = i; ii < i_max; ii++) {
                    A_packed[(i * k_size) + p * MR + (ii - i)] = 
                        A[(ii + n_start) * k + (p + k_start)];
                }
            }
        }
    }

    // AVX2 micro-kernel for computing small matrix multiplication block
    inline void compute_block_avx2(const float* A_packed, const float* B_packed, float* C,
                          int ldc, int k_size) {
        // Separate accumulators for the first 8 and second 8 columns
        __m256 c00[MR], c01[MR];
        for (int i = 0; i < MR; i++) {
            c00[i] = _mm256_setzero_ps();
            c01[i] = _mm256_setzero_ps();
        }

        for (int p = 0; p < k_size; p++) {
            const __m256 b0 = _mm256_loadu_ps(B_packed + p * NR);
            const __m256 b1 = _mm256_loadu_ps(B_packed + p * NR + 8);
            
            for (int i = 0; i < MR; i++) {
                const __m256 a = _mm256_set1_ps(A_packed[p * MR + i]);
                c00[i] = _mm256_fmadd_ps(a, b0, c00[i]);
                c01[i] = _mm256_fmadd_ps(a, b1, c01[i]);
            }
        }

        // Store results back to C with proper striding
        for (int i = 0; i < MR; i++) {
            float* c_row = C + i * ldc;
            _mm256_storeu_ps(c_row, _mm256_add_ps(c00[i], _mm256_loadu_ps(c_row)));
            _mm256_storeu_ps(c_row + 8, _mm256_add_ps(c01[i], _mm256_loadu_ps(c_row + 8)));
        }
    }

    // AVX512 micro-kernel for computing small matrix multiplication block
    #if defined(__AVX512F__)
    inline void compute_block_avx512(const float* A_packed, const float* B_packed, float* C,
                            int ldc, int k_size) {
        __m512 c[MR];
        for (int i = 0; i < MR; i++) {
            c[i] = _mm512_setzero_ps();
        }

        for (int p = 0; p < k_size; p++) {
            const __m512 b0 = _mm512_loadu_ps(B_packed + p * NR);
            
            for (int i = 0; i < MR; i++) {
                const __m512 a = _mm512_set1_ps(A_packed[p * MR + i]);
                c[i] = _mm512_fmadd_ps(a, b0, c[i]);
            }
        }

        // Store results back to C with proper striding
        for (int i = 0; i < MR; i++) {
            float* c_row = C + i * ldc;
            _mm512_storeu_ps(c_row, _mm512_add_ps(c[i], _mm512_loadu_ps(c_row)));
        }
    }
    #endif

    // Block-panel multiplication
    inline void block_panel_multiply(const float* A, const float* B_packed, float* C,
                             int n, int k, int m, int n_start, int k_start, int m_start,
                             int n_size, int k_size, int m_size, bool use_avx512) {
        // Allocate aligned memory for A_packed
        float* A_packed = static_cast<float*>(aligned_alloc(64, n_size * k_size * sizeof(float)));
    
        // Pack A matrix for better memory access - this is now parallelized internally
        pack_matrix_a(A, A_packed, n, k, n_start, n_size, k_start, k_size);
    
        // Use additional parallelism for large blocks
        if (n_size > MR * 4 && m_size > NR * 4) {
            #pragma omp parallel for collapse(2) schedule(dynamic)
            for (int i = 0; i < n_size; i += MR) {
                for (int j = 0; j < m_size; j += NR) {
                    const int i_max = std::min(n_size, i + MR);
                    const int j_max = std::min(m_size, j + NR);
                    
                    // Point to the correct position in matrix C
                    float* C_block = &C[(i + n_start) * m + (j + m_start)];
                    
                    // Call the appropriate micro-kernel based on available vector instructions
                    if (use_avx512) {
                        #if defined(__AVX512F__)
                        compute_block_avx512(A_packed + i * k_size, B_packed + j * k_size, C_block, m, k_size);
                        #endif
                    } else {
                        compute_block_avx2(A_packed + i * k_size, B_packed + j * k_size, C_block, m, k_size);
                    }
                }
            }
        } else {
            // For smaller blocks, avoid the overhead of creating threads
            for (int i = 0; i < n_size; i += MR) {
                const int i_max = std::min(n_size, i + MR);
                for (int j = 0; j < m_size; j += NR) {
                    const int j_max = std::min(m_size, j + NR);
                    
                    // Point to the correct position in matrix C
                    float* C_block = &C[(i + n_start) * m + (j + m_start)];
                    
                    // Call the appropriate micro-kernel based on available vector instructions
                    if (use_avx512) {
                        #if defined(__AVX512F__)
                        compute_block_avx512(A_packed + i * k_size, B_packed + j * k_size, C_block, m, k_size);
                        #endif
                    } else {
                        compute_block_avx2(A_packed + i * k_size, B_packed + j * k_size, C_block, m, k_size);
                    }
                }
            }
        }
        
        free(A_packed);
    }

    // The main matrix multiplication function
    void matmul_optimized(const float* A, const float* B, float* C, int n, int k, int m, bool use_avx512) {
        // Allocate memory for packing B at each level
        float* B_packed = static_cast<float*>(aligned_alloc(64, KC * NC * sizeof(float)));
        
        // Configure OpenMP for nested parallelism
        int num_threads = omp_get_max_threads();
        omp_set_num_threads(num_threads);
        
        // Enable nested parallelism with controlled thread allocation
        omp_set_nested(1);
        
        // Determine thread distribution based on problem size and hardware
        int outer_threads = std::min(num_threads, (n + MC - 1) / MC);
        int packing_threads = std::max(2, num_threads / outer_threads);
        
        // L3 cache blocking
        for (int k_outer = 0; k_outer < k; k_outer += KC) {
            const int k_size = std::min(k - k_outer, KC);
            
            for (int m_outer = 0; m_outer < m; m_outer += NC) {
                const int m_size = std::min(m - m_outer, NC);
                
                // Pack B for current KC x NC block using parallel threads
                #pragma omp parallel num_threads(packing_threads)
                {
                    #pragma omp single
                    pack_matrix_b(B, B_packed, k, m, k_outer, k_size, m_outer, m_size);
                }
                
                // Parallelize the computation across rows of A
                #pragma omp parallel for num_threads(outer_threads) schedule(dynamic)
                for (int n_outer = 0; n_outer < n; n_outer += MC) {
                    const int n_size = std::min(n - n_outer, MC);
                    
                    // Process a block of MC x KC from A and KC x NC from B
                    block_panel_multiply(A, B_packed, C, n, k, m, n_outer, k_outer, m_outer, 
                                        n_size, k_size, m_size, use_avx512);
                }
            }
        }
        
        free(B_packed);
    }

    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        
        // Open files using C-style I/O
        FILE* sol_fs = fopen(sol_path.c_str(), "wb");
        FILE* m1_fs = fopen(m1_path.c_str(), "rb");
        FILE* m2_fs = fopen(m2_path.c_str(), "rb");
        
        if (!sol_fs || !m1_fs || !m2_fs) {
            if (sol_fs) fclose(sol_fs);
            if (m1_fs) fclose(m1_fs);
            if (m2_fs) fclose(m2_fs);
            return "";
        }

        // Allocate memory for matrices with alignment for SIMD operations
        float* m1_data = static_cast<float*>(aligned_alloc(64, n * k * sizeof(float)));
        float* m2_data = static_cast<float*>(aligned_alloc(64, k * m * sizeof(float)));
        float* result_data = static_cast<float*>(aligned_alloc(64, n * m * sizeof(float)));
        
        // Use RAII for automatic cleanup
        const auto m1 = std::unique_ptr<float[], decltype(&free)>(m1_data, free);
        const auto m2 = std::unique_ptr<float[], decltype(&free)>(m2_data, free);
        auto result = std::unique_ptr<float[], decltype(&free)>(result_data, free);
        
        // Read input matrices using C-style I/O
        fread(m1.get(), sizeof(float), n * k, m1_fs);
        fread(m2.get(), sizeof(float), k * m, m2_fs);
        fclose(m1_fs);
        fclose(m2_fs);
        
        // Initialize result to zeros
        std::memset(result.get(), 0, n * m * sizeof(float));
        
        // Determine available SIMD instruction set
        #if defined(__AVX512F__)
            fprintf(stdout, "Using AVX-512 implementation\n");
            const bool use_avx512 = true;
        #else
            fprintf(stdout, "Using AVX2 implementation\n");
            const bool use_avx512 = false;
        #endif
        
        // Set optimal thread affinity for NUMA architecture (2 sockets detected)
        #ifdef _OPENMP
            // With 2 NUMA nodes, we need to ensure threads stay on their local memory node
            omp_set_nested(1);
            // Use the KMP_AFFINITY environment variable for Intel compilers
            // or the following for generic OpenMP implementation
            omp_set_dynamic(0);
            fprintf(stdout, "Running with %d threads\n", omp_get_max_threads());
        #endif

        // Measure execution time
        auto start = std::chrono::high_resolution_clock::now();
        
        // Perform the optimized matrix multiplication
        matmul_optimized(m1.get(), m2.get(), result.get(), n, m, k, use_avx512);
        
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        fprintf(stdout, "Matrix multiplication took %.3f seconds\n", elapsed.count());
        
        // Write result to output file using C-style I/O
        fwrite(result.get(), sizeof(float), n * m, sol_fs);
        fclose(sol_fs);
        
        return sol_path;
    }
};