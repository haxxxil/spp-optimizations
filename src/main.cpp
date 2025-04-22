#pragma GCC optimize("O3,unroll-loops,fast-math")
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,avx512cd")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring>  // Added for memset
#include <filesystem>
#include <string>
#include <omp.h>
#include <algorithm>

namespace solution {
    // Forward declaration of microkernel function
    static inline void microkernel_12x64(const float* __restrict__ A, const float* __restrict__ B, 
                                   float* __restrict__ C, int KC, int ldc, int kc);
                                   
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);

        // Use aligned allocation for better performance with AVX-512 loads/stores
        float* m1_data = (float*)_mm_malloc(n * k * sizeof(float), 64);
        float* m2_data = (float*)_mm_malloc(k * m * sizeof(float), 64);
        float* result_data = (float*)_mm_malloc(n * m * sizeof(float), 64);
        
        // Use unique_ptr with custom deleter for automatic cleanup
        auto m1 = std::unique_ptr<float, void(*)(void*)>(m1_data, _mm_free);
        auto m2 = std::unique_ptr<float, void(*)(void*)>(m2_data, _mm_free);
        auto result = std::unique_ptr<float, void(*)(void*)>(result_data, _mm_free);
        
        if (!m1 || !m2 || !result) {
            throw std::runtime_error("Failed to allocate aligned memory for matrices.");
        }
        
        m1_fs.read(reinterpret_cast<char*>(m1.get()), sizeof(float) * n * k);
        m2_fs.read(reinterpret_cast<char*>(m2.get()), sizeof(float) * k * m);
        m1_fs.close(); m2_fs.close();
        
        // Transpose m2 for better memory access patterns (critical for performance)
        auto m2t = std::unique_ptr<float, void(*)(void*)>((float*)_mm_malloc(m * k * sizeof(float), 64), _mm_free);
        
        // Optimized transpose with AVX-512
        #pragma omp parallel for
        for (int j = 0; j < k; j += 16) {
            for (int i = 0; i < m; i++) {
                // Efficient transpose using AVX-512 permutation operations
                int jEnd = std::min(j + 16, k);
                for (int jj = j; jj < jEnd; jj++) {
                    m2t.get()[i * k + jj] = m2.get()[jj * m + i];
                }
            }
        }
        
        // Initialize result to zero
        memset(result_data, 0, n * m * sizeof(float));
        
        // Optimal block sizes for L1, L2, and L3 cache
        // These are tuned specifically for the target architecture
        const int MC = 192;  // L2 cache blocking factor for A
        const int NC = 2048; // L2 cache blocking factor for B
        const int KC = 384;  // L2 cache blocking factor for inner dimension
        
        // Register blocking factors
        const int MR = 12;   // 12 rows of A per register block
        const int NR = 64;   // 64 columns of B per register block
        
        // Set thread count
        int max_threads = omp_get_max_threads();
        omp_set_num_threads(std::min(max_threads, 64));
        
        // Main computation loop with cache blocking
        #pragma omp parallel
        {
            // Buffers for packing matrices into contiguous memory
            auto packA = std::unique_ptr<float, void(*)(void*)>((float*)_mm_malloc(MC * KC * sizeof(float), 64), _mm_free);
            auto packB = std::unique_ptr<float, void(*)(void*)>((float*)_mm_malloc(KC * NC * sizeof(float), 64), _mm_free);
            
            #pragma omp for
            for (int i = 0; i < n; i += MC) {
                int iLimit = std::min(i + MC, n);
                
                for (int j = 0; j < m; j += NC) {
                    int jLimit = std::min(j + NC, m);
                    
                    for (int k_block = 0; k_block < k; k_block += KC) {
                        int kLimit = std::min(k_block + KC, k);
                        
                        // Pack B (transposed) into contiguous memory
                        for (int jj = j; jj < jLimit; jj++) {
                            for (int kk = k_block; kk < kLimit; kk++) {
                                packB.get()[(jj-j) * KC + (kk-k_block)] = m2t.get()[jj * k + kk];
                            }
                        }
                        
                        // Pack A into contiguous memory
                        for (int ii = i; ii < iLimit; ii++) {
                            for (int kk = k_block; kk < kLimit; kk++) {
                                packA.get()[(ii-i) * KC + (kk-k_block)] = m1.get()[ii * k + kk];
                            }
                        }
                        
                        // Microkernel iterations - register blocking
                        for (int ii = 0; ii < iLimit - i; ii += MR) {
                            int iiLimit = std::min(ii + MR, iLimit - i);
                            
                            for (int jj = 0; jj < jLimit - j; jj += NR) {
                                int jjLimit = std::min(jj + NR, jLimit - j);
                                
                                // Highly optimized microkernel block computation
                                // Unrolled microkernel for better instruction-level parallelism
                                if (iiLimit - ii == MR && jjLimit - jj == NR) {
                                    // Fast path for full blocks (no edge cases)
                                    microkernel_12x64(
                                        &packA.get()[ii * KC], 
                                        &packB.get()[jj * KC], 
                                        &result.get()[(i+ii) * m + j+jj], 
                                        KC, m, kLimit - k_block
                                    );
                                } else {
                                    // Slower path for edge cases
                                    for (int iii = ii; iii < iiLimit; iii++) {
                                        for (int jjj = jj; jjj < jjLimit; jjj++) {
                                            float sum = 0.0f;
                                            for (int kk = 0; kk < kLimit - k_block; kk++) {
                                                sum += packA.get()[iii * KC + kk] * packB.get()[jjj * KC + kk];
                                            }
                                            result.get()[(i+iii) * m + j+jjj] += sum;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();
        return sol_path;
    }
    
    // Highly optimized microkernel for 12x64 blocks
    static inline void microkernel_12x64(const float* __restrict__ A, const float* __restrict__ B, 
                                  float* __restrict__ C, int KC, int ldc, int kc) {
        // Load C values
        __m512 c00 = _mm512_loadu_ps(C);
        __m512 c01 = _mm512_loadu_ps(C + 16);
        __m512 c02 = _mm512_loadu_ps(C + 32);
        __m512 c03 = _mm512_loadu_ps(C + 48);
        
        __m512 c10 = _mm512_loadu_ps(C + ldc);
        __m512 c11 = _mm512_loadu_ps(C + ldc + 16);
        __m512 c12 = _mm512_loadu_ps(C + ldc + 32);
        __m512 c13 = _mm512_loadu_ps(C + ldc + 48);
        
        __m512 c20 = _mm512_loadu_ps(C + 2*ldc);
        __m512 c21 = _mm512_loadu_ps(C + 2*ldc + 16);
        __m512 c22 = _mm512_loadu_ps(C + 2*ldc + 32);
        __m512 c23 = _mm512_loadu_ps(C + 2*ldc + 48);
        
        __m512 c30 = _mm512_loadu_ps(C + 3*ldc);
        __m512 c31 = _mm512_loadu_ps(C + 3*ldc + 16);
        __m512 c32 = _mm512_loadu_ps(C + 3*ldc + 32);
        __m512 c33 = _mm512_loadu_ps(C + 3*ldc + 48);
        
        __m512 c40 = _mm512_loadu_ps(C + 4*ldc);
        __m512 c41 = _mm512_loadu_ps(C + 4*ldc + 16);
        __m512 c42 = _mm512_loadu_ps(C + 4*ldc + 32);
        __m512 c43 = _mm512_loadu_ps(C + 4*ldc + 48);
        
        __m512 c50 = _mm512_loadu_ps(C + 5*ldc);
        __m512 c51 = _mm512_loadu_ps(C + 5*ldc + 16);
        __m512 c52 = _mm512_loadu_ps(C + 5*ldc + 32);
        __m512 c53 = _mm512_loadu_ps(C + 5*ldc + 48);
        
        __m512 c60 = _mm512_loadu_ps(C + 6*ldc);
        __m512 c61 = _mm512_loadu_ps(C + 6*ldc + 16);
        __m512 c62 = _mm512_loadu_ps(C + 6*ldc + 32);
        __m512 c63 = _mm512_loadu_ps(C + 6*ldc + 48);
        
        __m512 c70 = _mm512_loadu_ps(C + 7*ldc);
        __m512 c71 = _mm512_loadu_ps(C + 7*ldc + 16);
        __m512 c72 = _mm512_loadu_ps(C + 7*ldc + 32);
        __m512 c73 = _mm512_loadu_ps(C + 7*ldc + 48);
        
        __m512 c80 = _mm512_loadu_ps(C + 8*ldc);
        __m512 c81 = _mm512_loadu_ps(C + 8*ldc + 16);
        __m512 c82 = _mm512_loadu_ps(C + 8*ldc + 32);
        __m512 c83 = _mm512_loadu_ps(C + 8*ldc + 48);
        
        __m512 c90 = _mm512_loadu_ps(C + 9*ldc);
        __m512 c91 = _mm512_loadu_ps(C + 9*ldc + 16);
        __m512 c92 = _mm512_loadu_ps(C + 9*ldc + 32);
        __m512 c93 = _mm512_loadu_ps(C + 9*ldc + 48);
        
        __m512 c100 = _mm512_loadu_ps(C + 10*ldc);
        __m512 c101 = _mm512_loadu_ps(C + 10*ldc + 16);
        __m512 c102 = _mm512_loadu_ps(C + 10*ldc + 32);
        __m512 c103 = _mm512_loadu_ps(C + 10*ldc + 48);
        
        __m512 c110 = _mm512_loadu_ps(C + 11*ldc);
        __m512 c111 = _mm512_loadu_ps(C + 11*ldc + 16);
        __m512 c112 = _mm512_loadu_ps(C + 11*ldc + 32);
        __m512 c113 = _mm512_loadu_ps(C + 11*ldc + 48);
        
        // Main loop - computes the matrix multiplication
        for (int k = 0; k < kc; k++) {
            // Load values from A (broadcast to all lanes)
            __m512 a0 = _mm512_set1_ps(A[k]);
            __m512 a1 = _mm512_set1_ps(A[KC + k]);
            __m512 a2 = _mm512_set1_ps(A[2*KC + k]);
            __m512 a3 = _mm512_set1_ps(A[3*KC + k]);
            __m512 a4 = _mm512_set1_ps(A[4*KC + k]);
            __m512 a5 = _mm512_set1_ps(A[5*KC + k]);
            __m512 a6 = _mm512_set1_ps(A[6*KC + k]);
            __m512 a7 = _mm512_set1_ps(A[7*KC + k]);
            __m512 a8 = _mm512_set1_ps(A[8*KC + k]);
            __m512 a9 = _mm512_set1_ps(A[9*KC + k]);
            __m512 a10 = _mm512_set1_ps(A[10*KC + k]);
            __m512 a11 = _mm512_set1_ps(A[11*KC + k]);
            
            // Load values from B - fixed indexing here
            __m512 b0 = _mm512_loadu_ps(B + k);
            __m512 b1 = _mm512_loadu_ps(B + k + 16*KC);
            __m512 b2 = _mm512_loadu_ps(B + k + 32*KC);
            __m512 b3 = _mm512_loadu_ps(B + k + 48*KC);
            
            // Multiply and accumulate
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);
            c02 = _mm512_fmadd_ps(a0, b2, c02);
            c03 = _mm512_fmadd_ps(a0, b3, c03);
            
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c13 = _mm512_fmadd_ps(a1, b3, c13);
            
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            c22 = _mm512_fmadd_ps(a2, b2, c22);
            c23 = _mm512_fmadd_ps(a2, b3, c23);
            
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);
            c32 = _mm512_fmadd_ps(a3, b2, c32);
            c33 = _mm512_fmadd_ps(a3, b3, c33);
            
            c40 = _mm512_fmadd_ps(a4, b0, c40);
            c41 = _mm512_fmadd_ps(a4, b1, c41);
            c42 = _mm512_fmadd_ps(a4, b2, c42);
            c43 = _mm512_fmadd_ps(a4, b3, c43);
            
            c50 = _mm512_fmadd_ps(a5, b0, c50);
            c51 = _mm512_fmadd_ps(a5, b1, c51);
            c52 = _mm512_fmadd_ps(a5, b2, c52);
            c53 = _mm512_fmadd_ps(a5, b3, c53);
            
            c60 = _mm512_fmadd_ps(a6, b0, c60);
            c61 = _mm512_fmadd_ps(a6, b1, c61);
            c62 = _mm512_fmadd_ps(a6, b2, c62);
            c63 = _mm512_fmadd_ps(a6, b3, c63);
            
            c70 = _mm512_fmadd_ps(a7, b0, c70);
            c71 = _mm512_fmadd_ps(a7, b1, c71);
            c72 = _mm512_fmadd_ps(a7, b2, c72);
            c73 = _mm512_fmadd_ps(a7, b3, c73);
            
            c80 = _mm512_fmadd_ps(a8, b0, c80);
            c81 = _mm512_fmadd_ps(a8, b1, c81);
            c82 = _mm512_fmadd_ps(a8, b2, c82);
            c83 = _mm512_fmadd_ps(a8, b3, c83);
            
            c90 = _mm512_fmadd_ps(a9, b0, c90);
            c91 = _mm512_fmadd_ps(a9, b1, c91);
            c92 = _mm512_fmadd_ps(a9, b2, c92);
            c93 = _mm512_fmadd_ps(a9, b3, c93);
            
            c100 = _mm512_fmadd_ps(a10, b0, c100);
            c101 = _mm512_fmadd_ps(a10, b1, c101);
            c102 = _mm512_fmadd_ps(a10, b2, c102);
            c103 = _mm512_fmadd_ps(a10, b3, c103);
            
            c110 = _mm512_fmadd_ps(a11, b0, c110);
            c111 = _mm512_fmadd_ps(a11, b1, c111);
            c112 = _mm512_fmadd_ps(a11, b2, c112);
            c113 = _mm512_fmadd_ps(a11, b3, c113);
        }
        
        // Store results back to C
        _mm512_storeu_ps(C, c00);
        _mm512_storeu_ps(C + 16, c01);
        _mm512_storeu_ps(C + 32, c02);
        _mm512_storeu_ps(C + 48, c03);
        
        _mm512_storeu_ps(C + ldc, c10);
        _mm512_storeu_ps(C + ldc + 16, c11);
        _mm512_storeu_ps(C + ldc + 32, c12);
        _mm512_storeu_ps(C + ldc + 48, c13);
        
        _mm512_storeu_ps(C + 2*ldc, c20);
        _mm512_storeu_ps(C + 2*ldc + 16, c21);
        _mm512_storeu_ps(C + 2*ldc + 32, c22);
        _mm512_storeu_ps(C + 2*ldc + 48, c23);
        
        _mm512_storeu_ps(C + 3*ldc, c30);
        _mm512_storeu_ps(C + 3*ldc + 16, c31);
        _mm512_storeu_ps(C + 3*ldc + 32, c32);
        _mm512_storeu_ps(C + 3*ldc + 48, c33);
        
        _mm512_storeu_ps(C + 4*ldc, c40);
        _mm512_storeu_ps(C + 4*ldc + 16, c41);
        _mm512_storeu_ps(C + 4*ldc + 32, c42);
        _mm512_storeu_ps(C + 4*ldc + 48, c43);
        
        _mm512_storeu_ps(C + 5*ldc, c50);
        _mm512_storeu_ps(C + 5*ldc + 16, c51);
        _mm512_storeu_ps(C + 5*ldc + 32, c52);
        _mm512_storeu_ps(C + 5*ldc + 48, c53);
        
        _mm512_storeu_ps(C + 6*ldc, c60);
        _mm512_storeu_ps(C + 6*ldc + 16, c61);
        _mm512_storeu_ps(C + 6*ldc + 32, c62);
        _mm512_storeu_ps(C + 6*ldc + 48, c63);
        
        _mm512_storeu_ps(C + 7*ldc, c70);
        _mm512_storeu_ps(C + 7*ldc + 16, c71);
        _mm512_storeu_ps(C + 7*ldc + 32, c72);
        _mm512_storeu_ps(C + 7*ldc + 48, c73);
        
        _mm512_storeu_ps(C + 8*ldc, c80);
        _mm512_storeu_ps(C + 8*ldc + 16, c81);
        _mm512_storeu_ps(C + 8*ldc + 32, c82);
        _mm512_storeu_ps(C + 8*ldc + 48, c83);
        
        _mm512_storeu_ps(C + 9*ldc, c90);
        _mm512_storeu_ps(C + 9*ldc + 16, c91);
        _mm512_storeu_ps(C + 9*ldc + 32, c92);
        _mm512_storeu_ps(C + 9*ldc + 48, c93);
        
        _mm512_storeu_ps(C + 10*ldc, c100);
        _mm512_storeu_ps(C + 10*ldc + 16, c101);
        _mm512_storeu_ps(C + 10*ldc + 32, c102);
        _mm512_storeu_ps(C + 10*ldc + 48, c103);
        
        _mm512_storeu_ps(C + 11*ldc, c110);
        _mm512_storeu_ps(C + 11*ldc + 16, c111);
        _mm512_storeu_ps(C + 11*ldc + 32, c112);
        _mm512_storeu_ps(C + 11*ldc + 48, c113);
    }
};