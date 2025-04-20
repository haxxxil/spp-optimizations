#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>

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
		#if defined(__AVX5512F__)
			std::cout<<"AVX512 available\n";
		#endif
		// std::cerr<<"check cerr\n";
	    for (int i = 0; i < n; i++)
	        for (int l = 0; l < k; l++) {
	            // result[i*m + j] = 0;
				// #if defined(__AVX512F__)
					
				// #else
				// 	// AVX2 implementation (fallback)
				// 	const int VECTOR_WIDTH = 8;
				// 	float m1_val = m1[i*k + l];
				// 	__m256 m1_vec = _mm256_set1_ps(m1_val);
					
				// 	int j = 0;
				// 	for (; j <= m - VECTOR_WIDTH; j += VECTOR_WIDTH) {
				// 		__m256 m2_vec = _mm256_loadu_ps(&m2[l*m + j]);
				// 		__m256 result_vec = _mm256_loadu_ps(&result[i*m + j]);
				// 		result_vec = _mm256_fmadd_ps(m1_vec, m2_vec, result_vec);
				// 		_mm256_storeu_ps(&result[i*m + j], result_vec);
				// 	}
					
				// 	// Handle remaining elements
				// 	for (; j < m; ++j) {
				// 		result[i*m + j] += m1[i*k + l] * m2[l*m + j];
				// 	}
				// #endif
				// AVX-512 implementation
				const int VECTOR_WIDTH = 16;
				float m1_val = m1[i*k + l];
				__m512 m1_vec = _mm512_set1_ps(m1_val);
				
				int j = 0;
				for (; j <= m - VECTOR_WIDTH; j += VECTOR_WIDTH) {
					__m512 m2_vec = _mm512_loadu_ps(&m2[l*m + j]);
					__m512 result_vec = _mm512_loadu_ps(&result[i*m + j]);
					result_vec = _mm512_fmadd_ps(m1_vec, m2_vec, result_vec);
					_mm512_storeu_ps(&result[i*m + j], result_vec);
				}
				
				// Handle remaining elements
				for (; j < m; ++j) {
					result[i*m + j] += m1[i*k + l] * m2[l*m + j];
				}
	        }
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};