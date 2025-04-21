#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring> // For memset
#include <filesystem>
#include <string>
#include <omp.h>
#include <chrono>
#include <algorithm>

namespace solution{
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
		auto start = std::chrono::high_resolution_clock::now();
		// const auto m2t = std::make_unique<float[]>(k*m);
		
		// Vectorized transpose
		#pragma omp parallel for collapse(2)
		for(int i=0; i<m; i++)
		{
			for(int j=i+1; j<k; j++)
			{
				std::swap(m2.get()[i*m + j], m2.get()[j*m + i]);
			}
		}
		#pragma omp parallel for schedule(static, 32)
		for(int i=0; i<n*m; i++)
		{
			result.get()[i] = 0.0f;
		}
		
        
		// Initialize result matrix to zeros
		// memset(result.get(), 0, sizeof(float) * n * m);
		
		// Define block sizes for better cache utilization
		// Adjust block sizes to be multiples of SIMD width (8 for AVX2 with floats)
		const int block_size_i = 32; // Block size for dimension n
		const int block_size_j = 32;  // Block size for dimension m
		const int block_size_l = 32;  // Block size for dimension k
		
		// AVX registers can process 8 floats at once
		const int simd_width = 16;
		
		#pragma omp parallel for collapse(2)
		for(int i_block = 0; i_block < n; i_block += block_size_i) {
			for(int j_block = 0; j_block < m; j_block += block_size_j) {
				for(int l_block = 0; l_block < k; l_block += block_size_l) {
					const int l_end = std::min(l_block + block_size_l, k);
					const int j_end = std::min(j_block + block_size_j, m);
					const int i_end = std::min(i_block + block_size_i, n);
					
					// Process the current block
					for(int i = i_block; i < i_end; i++) {
						for(int j = j_block; j < j_end; j++) {
							// Vectorized inner loop
							__m512 sum_vec = _mm512_setzero_ps(); // Initialize sum vector to zeros
							
							// Process 8 elements at a time with SIMD
							int l = l_block;
							for(; l + simd_width <= l_end; l += simd_width) {
								// Load 8 elements from m1 and m2t
								__m512 m1_vec = _mm512_loadu_ps(&m1.get()[i*k + l]);
								__m512 m2t_vec = _mm512_loadu_ps(&m2.get()[j*k + l]);
								
								// Multiply and add to sum
								__m512 mul_vec = _mm512_mul_ps(m1_vec, m2t_vec);
								sum_vec = _mm512_add_ps(sum_vec, mul_vec);
							}
							
							// Horizontal sum of vector elements
							float sum_array[16];
							_mm512_storeu_ps(sum_array, sum_vec);
							float scalar_sum = sum_array[0] + sum_array[1] + sum_array[2] + sum_array[3] + 
												sum_array[4] + sum_array[5] + sum_array[6] + sum_array[7] +
												sum_array[8] + sum_array[9] + sum_array[10] + sum_array[11] +
												sum_array[12] + sum_array[12] + sum_array[14] + sum_array[15];
							
							// Handle remaining elements
							// for(; l < l_end; l++) {
							// 	scalar_sum += m1[i*k + l] * m2t[j*k + l];
							// }
							
							result.get()[i*m + j] += scalar_sum;
						}
					}
				}
			}
		}
		auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Total time: "<<duration.count()<<" ms\n";
		
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();

		// Aligned memory will be deallocated automatically by unique_ptr with custom deleter
		return sol_path;
	}
};