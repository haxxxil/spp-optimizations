#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
// #pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <omp.h>
#include <vector>
#include <cstring>

namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m){
		std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
		std::ofstream sol_fs(sol_path, std::ios::binary);
		std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);

		// Use aligned allocation for better performance with AVX-512 loads/stores
		// Allocate with 64-byte alignment for AVX-512
		float* m1_data = (float*)_mm_malloc(n * k * sizeof(float), 64);
		float* m2_data = (float*)_mm_malloc(k * m * sizeof(float), 64);
		float* result_data = (float*)_mm_malloc(n * m * sizeof(float), 64);

		auto m1 = std::unique_ptr<float, void(*)(void*)>(m1_data, _mm_free);
		auto m2 = std::unique_ptr<float, void(*)(void*)>(m2_data, _mm_free);
		auto result = std::unique_ptr<float, void(*)(void*)>(result_data, _mm_free);


		if (!m1 || !m2 || !result) {
            // Clean up any successfully allocated memory before throwing
            if(m1) _mm_free(m1.get());
            if(m2) _mm_free(m2.get());
            if(result) _mm_free(result.get());
            throw std::runtime_error("Failed to allocate aligned memory for matrices.");
        }

		m1_fs.read(reinterpret_cast<char*>(m1.get()), sizeof(float) * n * k);
		m2_fs.read(reinterpret_cast<char*>(m2.get()), sizeof(float) * k * m);
		m1_fs.close(); m2_fs.close();

		// Initialize result matrix to zero (important for accumulation)
		// Can be partially vectorized, but a simple loop is clear here.
		// for(int i = 0; i < n * m; ++i) result.get()[i] = 0.0f;

        auto start = std::chrono::high_resolution_clock::now();
        // Custom bitset implementation for sparse matrix operations
        const int bits_per_word = 64;
        const int words_needed_for_k = (k + bits_per_word - 1) / bits_per_word;
        
        // Allocate memory for bitsets
        std::vector<std::vector<uint64_t>> m1_rows_bitsets(n, std::vector<uint64_t>(words_needed_for_k, 0));
        std::vector<std::vector<uint64_t>> m2_cols_bitsets(m, std::vector<uint64_t>(words_needed_for_k, 0));
        
        // Build bitsets for each row of m1 (which elements are non-zero)
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                if (m1_data[i * k + j] != 0.0f) {
                    m1_rows_bitsets[i][j / bits_per_word] |= (1ULL << (j % bits_per_word));
                }
            }
        }
        
        // Build bitsets for each column of m2 (which elements are non-zero)
        #pragma omp parallel for schedule(dynamic)
        for (int j = 0; j < m; j++) {
            for (int i = 0; i < k; i++) {
                if (m2_data[i * m + j] != 0.0f) {
                    m2_cols_bitsets[j][i / bits_per_word] |= (1ULL << (i % bits_per_word));
                }
            }
        }
        
        // Rearrange m2 into a more cache-friendly layout
        // We'll split m2 into submatrices of 16 columns each
        const int BLOCK_SIZE = 16;
        const int num_blocks = (m + BLOCK_SIZE - 1) / BLOCK_SIZE;
        
        // New layout: [block_id][row_id][col_id_within_block]
        float* m2_blocked_data = (float*)_mm_malloc(k * m * sizeof(float), 64);
        auto m2_blocked = std::unique_ptr<float, void(*)(void*)>(m2_blocked_data, _mm_free);
        
        #pragma omp parallel for collapse(2)
        for (int row = 0; row < k; row++) {
            for (int block = 0; block < num_blocks; block++) {
                for (int col = 0; col < BLOCK_SIZE; col++) {
                    int global_col = block * BLOCK_SIZE + col;
                    if (global_col < m) {
                        // new_idx = block * (k * BLOCK_SIZE) + row * BLOCK_SIZE + col
                        int new_idx = block * (k * BLOCK_SIZE) + row * BLOCK_SIZE + col;
                        m2_blocked.get()[new_idx] = m2_data[row * m + global_col];
                    }
                }
            }
        }
        auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Format time: "<<duration.count()<<"\n";
        
        

        #pragma omp parallel for schedule(dynamic, 32)
        for(int i=0; i<n*m; i++)
        {
            result.get()[i] = 0.0f;
        }

        int tt = 0;
        
        // Compute the sparse matrix multiplication with blocked m2
        // #pragma omp parallel for schedule(dynamic)
        for (int block = 0; block < num_blocks; block++) {
            // Process blocks of columns for better cache locality
            __builtin_prefetch(m2_blocked.get() + k*BLOCK_SIZE*block, 0, 3);
            #pragma omp parallel for schedule(dynamic)
            for (int i=0; i<n; i++) {
                // Calculate the range of columns for this block
                int start_col = block * BLOCK_SIZE;
                int end_col = std::min(start_col + BLOCK_SIZE, m);
                
                // Process all columns in this block together for better cache usage
                // for (int j = start_col; j < end_col; j++) {
                //     __builtin_prefetch();
                //     for(int w=0; w<words_needed_for_k; w++)
                //     {

                //     }
                    
                //     // float sum = 0.0f;
                    
                //     // For each word in the bitsets
                //     // for (int w = 0; w < words_needed_for_k; w++) {
                //     //     // Find indices where both matrices have non-zero elements using AND
                //     //     uint64_t common_indices = m1_rows_bitsets[i][w] & m2_cols_bitsets[j][w];
                        
                //     //     // If we have potential non-zeros to process
                //     //     while (common_indices) {
                //     //         // Find position of least significant bit
                //     //         int pos = __builtin_ctzll(common_indices);
                //     //         int idx = w * bits_per_word + pos;
                            
                //     //         if (idx < k) {
                //     //             // Calculate the new block-based index for m2
                //     //             int m2_blocked_idx = block * (k * BLOCK_SIZE) + idx * BLOCK_SIZE + (j - start_col);
                //     //             sum += m1_data[i * k + idx] * m2_blocked[m2_blocked_idx];
                //     //         }
                            
                //     //         // Clear the least significant bit
                //     //         common_indices &= (common_indices - 1);
                //     //     }
                //     // }
                    
                //     // result[i * m + j] = sum;
                // }
                for(int w=0; w<words_needed_for_k; w++)
                {
                    for(int j=start_col; j<end_col; j++)
                    {
                        uint64_t common_indices = m1_rows_bitsets[i][w] & m2_cols_bitsets[j][w];
                        
                        // If we have potential non-zeros to process
                        while (common_indices) {
                            // Find position of least significant bit
                            int pos = __builtin_ctzll(common_indices);
                            int idx = w * bits_per_word + pos;
                            
                            // if (idx < k) {
                            //     // Calculate the new block-based index for m2
                            // }
                            int m2_blocked_idx = block * (k * BLOCK_SIZE) + idx * BLOCK_SIZE + (j - start_col);
                            result.get()[i*m + j] += m1_data[i * k + idx] * m2_blocked.get()[m2_blocked_idx];
                            tt++;
                            
                            // Clear the least significant bit
                            common_indices &= (common_indices - 1);
                        }
                    }
                }
            }
        }

        std::cout<<tt<<" products\n";
        
        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();
        
        return sol_path;
    }
};