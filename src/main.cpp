#pragma GCC optimize("O3,unroll-loops")

// Choose either AVX2 or AVX512 based on what your processor supports
// Uncomment only one of these:
// #pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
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

// Define if we're using AVX-512
#if defined(__AVX512F__)
#define USE_AVX512 1
#else
#define USE_AVX512 0
#endif

// Function to check if AVX-512 is supported
bool isAVX512Supported() {
    return USE_AVX512;
}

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

        // #pragma omp parallel for
        for(int i=0; i<n*m; i++)
        {
            result.get()[i] = 0.0f;
        }

        std::vector<std::vector<std::pair<float, int>>> m1k(n);
        std::vector<std::vector<std::pair<float, int>>> m2k(m);

        for(int i=0; i<n; i++)
        {
            // #pragma omp parallel for schedule(dynamic, 32)
            for(int j=0; j<k; j++)
            {
                if(m1.get()[i*k + j]==0.0f) continue;
                m1k[j].push_back({m1.get()[i*k + j], i});
            }
        }
        #pragma omp parallel for schedule(dynamic)
        for(int i=0; i<k; i++)
        {
            for(int j=0; j<m; j++)
            {
                if(m2.get()[i*m + j]==0.0f) continue;
                m2k[i].push_back({m2.get()[i*m + j], j});
            }
        }

        // m1.reset();
        // m2.reset();

        bool avx512_supported = isAVX512Supported();

        #pragma omp parallel for schedule(dynamic)
        for(int l=0; l<k; l++)
        {
            for(auto &p: m1k[l])
            {
                const float p_val = p.first;
                const int p_row = p.second;
                const int base_idx = p_row * m;
                
                const size_t q_size = m2k[l].size();
                size_t q_idx = 0;

#if USE_AVX512
                // AVX-512 implementation when enabled
                if (q_size >= 16) {
                    // Broadcast p_val to all elements of the register
                    __m512 p_val_vec = _mm512_set1_ps(p_val);
                    
                    // Process 16 elements at a time
                    for (; q_idx + 15 < q_size; q_idx += 16) {
                        // Prepare data for vectorized operations
                        float q_vals[16];
                        int q_indices[16];
                        
                        for (int i = 0; i < 16; i++) {
                            q_vals[i] = m2k[l][q_idx + i].first;
                            q_indices[i] = base_idx + m2k[l][q_idx + i].second;
                        }
                        
                        // Load q values into vector register
                        __m512 q_val_vec = _mm512_loadu_ps(q_vals);
                        
                        // Compute the products
                        __m512 product = _mm512_mul_ps(p_val_vec, q_val_vec);
                        
                        // Load current result values using gather
                        // __m512i vindex = _mm512_loadu_si512((__m512i*)q_indices);
                        // __m512 current_values = _mm512_i32gather_ps(vindex, result.get(), 4); // 4 bytes per float
                        
                        // // Add product to current values
                        // __m512 updated_values = _mm512_add_ps(current_values, product);
                        
                        // Store results back using scatter
                        // _mm512_i32scatter_ps(result.get(), vindex, updated_values, 4); // 4 bytes per float
                        float temp[16];
                        _mm512_storeu_ps(temp, product);
                        for (int i = 0; i < 16; i++) {
                            #pragma omp atomic
                            result.get()[q_indices[i]] += temp[i];
                        }
                    }
                }
#else
                // AVX2 implementation for non-AVX512 builds
                if (q_size >= 8) {
                    // Broadcast p_val to all elements of the register
                    __m256 p_val_vec = _mm256_set1_ps(p_val);
                    
                    // Process 8 elements at a time (AVX2 register width)
                    for (; q_idx + 7 < q_size; q_idx += 8) {
                        float q_vals[8];
                        int q_indices[8];
                        
                        for (int i = 0; i < 8; i++) {
                            q_vals[i] = m2k[l][q_idx + i].first;
                            q_indices[i] = base_idx + m2k[l][q_idx + i].second;
                        }
                        
                        // Load q values into vector register
                        __m256 q_val_vec = _mm256_loadu_ps(q_vals);
                        
                        // Compute the products
                        __m256 product = _mm256_mul_ps(p_val_vec, q_val_vec);
                        
                        // Load current result values using gather
                        // __m256i vindex = _mm256_loadu_si256((__m256i*)q_indices);
                        // __m256 current_values = _mm256_i32gather_ps(result.get(), vindex, 4);
                        
                        // // Add product to current values
                        // __m256 updated_values = _mm256_add_ps(current_values, product);
                        
                        // Store results back manually (AVX2 doesn't have scatter)
                        float temp[8];
                        _mm256_storeu_ps(temp, product);
                        for (int i = 0; i < 8; i++) {
                            #pragma omp atomic
                            result.get()[q_indices[i]] += temp[i];
                        }
                    }
                }
#endif
                
                // Process remaining elements
                for (; q_idx < q_size; q_idx++) {
                    #pragma omp atomic
                    result.get()[base_idx + m2k[l][q_idx].second] += p_val * m2k[l][q_idx].first;
                }
            }
        }

        
        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();
        
        return sol_path;
    }
};