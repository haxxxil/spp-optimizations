#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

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
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);

        // Read m1 and m2 in row-major format
        std::vector<float> m1_data(n * k), m2_data(k * m);
        m1_fs.read(reinterpret_cast<char*>(m1_data.data()), sizeof(float) * n * k);
        m2_fs.read(reinterpret_cast<char*>(m2_data.data()), sizeof(float) * k * m);
        m1_fs.close();
        m2_fs.close();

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
        #pragma omp parallel for schedule(dynamic, 64)
        for (int j = 0; j < m; j++) {
            for (int i = 0; i < k; i++) {
                if (m2_data[i * m + j] != 0.0f) {
                    m2_cols_bitsets[j][i / bits_per_word] |= (1ULL << (i % bits_per_word));
                }
            }
        }
        
        // Allocate memory for the result
        std::vector<float> result(n * m, 0.0f);
        
        // Compute the sparse matrix multiplication
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                float sum = 0.0f;
                
                // For each word in the bitsets
                for (int w = 0; w < words_needed_for_k; w++) {
                    // Find indices where both matrices have non-zero elements using AND
                    uint64_t common_indices = m1_rows_bitsets[i][w] & m2_cols_bitsets[j][w];
                    
                    // If we have potential non-zeros to process
                    while (common_indices) {
                        // Find position of least significant bit
                        int pos = __builtin_ctzll(common_indices);
                        int idx = w * bits_per_word + pos;
                        
                        if (idx < k) {
                            sum += m1_data[i * k + idx] * m2_data[idx * m + j];
                        }
                        
                        // Clear the least significant bit
                        common_indices &= (common_indices - 1);
                    }
                }
                
                result[i * m + j] = sum;
            }
        }
        
        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.data()), sizeof(float) * n * m);
        sol_fs.close();
        
        return sol_path;
    }
};