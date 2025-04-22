#pragma GCC optimize("O3,unroll-loops")
// #pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#pragma GCC target("avx2,avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <omp.h>
#include <algorithm>

namespace solution{
	std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m){
		std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
		std::ofstream sol_fs(sol_path, std::ios::binary);
		std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);
		const auto m1 = std::make_unique<float[]>(n*k), m2 = std::make_unique<float[]>(k*m);
		m1_fs.read(reinterpret_cast<char*>(m1.get()), sizeof(float) * n * k);
		m2_fs.read(reinterpret_cast<char*>(m2.get()), sizeof(float) * k * m);
		m1_fs.close(); m2_fs.close();
		auto result = std::make_unique<float[]>(n*m);
		
		// Initialize result matrix to zeros
		#pragma omp parallel for schedule(static, 32)
		for(int i=0; i<n*m; i++)
		{
			result[i] = 0.0f;
		}

		// Transpose m2 for better memory access patterns with vectorization
		const auto m2t = std::make_unique<float[]>(k*m);
		#pragma omp parallel for collapse(2) schedule(static, 64)
		for(int i=0; i<m; i++) {
			for(int j=0; j<k; j++) {
				m2t[i*k + j] = m2[j*m + i];
			}
		}

		// Block sizes for better cache utilization
		// Adjusted to be multiples of SIMD width (16 for AVX-512 with floats)
		const int BN = 64; // Block size for n dimension
		const int BK = 64; // Block size for k dimension
		const int BM = 64; // Block size for m dimension
		
		// AVX-512 registers can process 16 floats at once
		const int simd_width = 16;

		#pragma omp parallel for collapse(2)
		for (int i0 = 0; i0 < n; i0 += BN) {
			for (int j0 = 0; j0 < m; j0 += BM) {
				for (int l0 = 0; l0 < k; l0 += BK) {
					// Compute boundary limits for each block
					const int iLimit = std::min(i0 + BN, n);
					const int jLimit = std::min(j0 + BM, m);
					const int lLimit = std::min(l0 + BK, k);
					
					// Process block with AVX-512 vectorization
					for (int i = i0; i < iLimit; i++) {
						for (int j = j0; j < jLimit; j++) {
							// Use AVX-512 for vectorized processing
							__m512 sum_vec = _mm512_setzero_ps(); // Initialize sum vector to zeros
							
							// Process 16 elements at a time with SIMD
							int l = l0;
							for (; l + simd_width <= lLimit; l += simd_width) {
								// Load 16 elements from m1 and m2t
								__m512 m1_vec = _mm512_loadu_ps(&m1[i*k + l]);
								__m512 m2t_vec = _mm512_loadu_ps(&m2t[j*k + l]);
								
								// Fused multiply-add: sum += m1 * m2t
								sum_vec = _mm512_fmadd_ps(m1_vec, m2t_vec, sum_vec);
							}
							
							// Horizontal sum of all 16 elements in the vector
							float scalar_sum = _mm512_reduce_add_ps(sum_vec);
							
							// Handle remaining elements that don't fit in a vector
							for (; l < lLimit; l++) {
								scalar_sum += m1[i*k + l] * m2t[j*k + l];
							}
							
							result[i*m + j] += scalar_sum;
						}
					}
				}
			}
		}

		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};