#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
// #pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring> // For memset
#include <filesystem>
#include <string>
#include <omp.h>

namespace solution{
	std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m){
		std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
		std::ofstream sol_fs(sol_path, std::ios::binary);
		std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);
		
		// Use aligned allocation for better SIMD performance
		float* m1_data = static_cast<float*>(aligned_alloc(64, n*k*sizeof(float)));
		float* m2_data = static_cast<float*>(aligned_alloc(64, k*m*sizeof(float)));
		float* result_data = static_cast<float*>(aligned_alloc(64, n*m*sizeof(float)));
		
		// Use unique_ptr with custom deleters for automatic cleanup
		const auto m1 = std::unique_ptr<float[], decltype(&free)>(m1_data, free);
		const auto m2 = std::unique_ptr<float[], decltype(&free)>(m2_data, free);
		auto result = std::unique_ptr<float[], decltype(&free)>(result_data, free);
		
		m1_fs.read(reinterpret_cast<char*>(m1.get()), sizeof(float) * n * k);
		m2_fs.read(reinterpret_cast<char*>(m2.get()), sizeof(float) * k * m);
		m1_fs.close(); m2_fs.close();
		
		// Check if AVX-512 is available
		#if defined(__AVX512F__)
			std::cout<<"AVX512 available\n";
		#else
			std::cout<<"Using AVX2\n";
		#endif
		
		auto start = std::chrono::high_resolution_clock::now();
		
		// Transpose m2 for better memory access patterns
		float* m2t_data = static_cast<float*>(aligned_alloc(64, k*m*sizeof(float)));
		const auto m2t = std::unique_ptr<float[], decltype(&free)>(m2t_data, free);
		
		#pragma omp parallel for collapse(2)
		for(int i=0; i<m; i++)
		{
			for(int j=0; j<k; j++)
			{
				m2t[i*k + j] = m2[j*m + i];
			}
			}
		
		auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Transpose time: "<<duration.count()<<" ms\n";
        
		// Initialize result matrix to zeros
		memset(result.get(), 0, n*m*sizeof(float));
		
		// Define block sizes for better cache utilization
		const int block_size_i = 128; // Block size for dimension n
		const int block_size_j = 64; // Block size for dimension m
		const int block_size_l = 128; // Block size for dimension k
		
		start = std::chrono::high_resolution_clock::now();
		
		#pragma omp parallel for collapse(2)
		for(int i_block = 0; i_block < n; i_block += block_size_i) {
			for(int j_block = 0; j_block < m; j_block += block_size_j) {
				for(int l_block = 0; l_block < k; l_block += block_size_l) {
					const int l_end = std::min(l_block + block_size_l, k);
                    const int j_end = std::min(j_block + block_size_j, m);
			        const int i_end = std::min(i_block + block_size_i, n);
					
					// Process the current block with SIMD vectorization
					for(int i = i_block; i < i_end; i++) {
						// Process the current row with vectorization
						for(int j = j_block; j < j_end; j++) {
							float sum = 0.0f;
							
							// Select appropriate SIMD implementation based on available instruction set
							#if defined(__AVX512F__)
							// AVX-512 implementation - Process 16 elements at once
							__m512 sum_vec = _mm512_setzero_ps();
							
							// Process 16 elements at a time
							int l;
							for(l = l_block; l < l_end - 15; l += 16) {
								__m512 m1_vec = _mm512_loadu_ps(&m1[i*k + l]);
								__m512 m2t_vec = _mm512_loadu_ps(&m2t[j*k + l]);
								sum_vec = _mm512_fmadd_ps(m1_vec, m2t_vec, sum_vec);
							}
							
							// Horizontal sum of vector
							sum = _mm512_reduce_add_ps(sum_vec);
							
							// Process remaining elements
							for(; l < l_end; l++) {
								sum += m1[i*k + l] * m2t[j*k + l];
							}
							
							#else
							// AVX2 implementation - Process 8 elements at once
							__m256 sum_vec = _mm256_setzero_ps();
							
							// Process 8 elements at a time
							int l;
							for(l = l_block; l < l_end - 7; l += 8) {
								__m256 m1_vec = _mm256_loadu_ps(&m1[i*k + l]);
								__m256 m2t_vec = _mm256_loadu_ps(&m2t[j*k + l]);
								sum_vec = _mm256_fmadd_ps(m1_vec, m2t_vec, sum_vec);
							}
							
							// Horizontal sum of vector
							float temp[8] __attribute__((aligned(32)));
							_mm256_store_ps(temp, sum_vec);
							sum = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];
							
							// Process remaining elements
							for(; l < l_end; l++) {
								sum += m1[i*k + l] * m2t[j*k + l];
							}
							#endif
							
							result[i*m + j] += sum;
						}
					}
				}
			}
		}
		
		stop = std::chrono::high_resolution_clock::now();
		duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Matrix multiplication time: "<<duration.count()<<" ms\n";
		
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};