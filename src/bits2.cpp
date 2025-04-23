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
#include <bitset>
#include <cstring>

namespace solution {
    // Function to count set bits in a 64-bit integer (popcount)
    inline int count_bits(uint64_t x) {
        return _mm_popcnt_u64(x);
    }
    
    // Function to get positions of set bits in a 64-bit word
    void get_set_bit_positions(uint64_t word, int* positions, int& count) {
        count = 0;
        while (word) {
            int pos = __builtin_ctzll(word);
            positions[count++] = pos;
            word &= (word - 1); // Clear the least significant bit set
        }
    }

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

        auto start = std::chrono::high_resolution_clock::now();
		// const std::string student_sol_path = solution::compute(m1_path, m2_path, n, k, m);
		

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
                if (m1_data[i * k + j] - 0.0f > 1e-6f) {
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
        auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
        std::cout<<"Format time: "<<duration.count()<<"\n";
        
        // Allocate memory for the result
        std::vector<float> result(n * m, 0.0f);
        
        // Arrays to store positions of set bits
        constexpr int MAX_POSITIONS = 64;
        
        // Compute the sparse matrix multiplication
        #pragma omp parallel
        {
            int positions[MAX_POSITIONS];
            
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < m; j++) {
                    float sum = 0.0f;
                    
                    // For each word in the bitsets
                    for (int w = 0; w < words_needed_for_k; w++) {
                        // Find indices where both matrices have non-zero elements using AND
                        uint64_t common_indices = m1_rows_bitsets[i][w] & m2_cols_bitsets[j][w];
                        
                        if (common_indices) {
                            // Get positions of set bits
                            int count;
                            get_set_bit_positions(common_indices, positions, count);
                            
                            // We can process 16 elements at a time with AVX512
                            int idx = 0;
                            
                            if (count >= 16) {
                                // Process blocks of 16 elements with AVX512
                                for (; idx <= count - 16; idx += 16) {
                                    // Load indices and values for 16 elements at once
                                    int base_pos = w * bits_per_word;
                                    
                                    // Initialize vectors
                                    __m512 m1_vec, m2_vec, mul_vec;
                                    __m512 sum_vec = _mm512_setzero_ps();
                                    
                                    // Process 16 elements in parallel
                                    for (int b = 0; b < 16; b++) {
                                        int pos = base_pos + positions[idx + b];
                                        if (pos < k) {
                                            float m1_val = m1_data[i * k + pos];
                                            float m2_val = m2_data[pos * m + j];
                                            // Add the product to the sum vector
                                            sum_vec = _mm512_add_ps(sum_vec, _mm512_set1_ps(m1_val * m2_val));
                                        }
                                    }
                                    
                                    // Reduce the sum vector to a single value
                                    sum += _mm512_reduce_add_ps(sum_vec);
                                }
                            }
                            
                            // Process remaining elements
                            for (; idx < count; idx++) {
                                int pos = w * bits_per_word + positions[idx];
                                if (pos < k) {
                                    sum += m1_data[i * k + pos] * m2_data[pos * m + j];
                                }
                            }
                        }
                    }
                    
                    result[i * m + j] = sum;
                }
            }
        }
        
        // Optimize memory layout for sequential access when writing result
        std::vector<float> result_row_major(n * m);
        #pragma omp parallel for
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                result_row_major[i * m + j] = result[i * m + j];
            }
        }
        
        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result_row_major.data()), sizeof(float) * n * m);
        sol_fs.close();
        
        return sol_path;
    }
};