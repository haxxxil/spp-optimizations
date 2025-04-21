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

		#pragma omp parallel for schedule(static, 32)
		for(int i=0; i<n*m; i++)
		{
			result.get()[i] = 0.0f;
		}
		
        
		// Initialize result matrix to zeros
		// memset(result.get(), 0, sizeof(float) * n * m);
		
		// Define block sizes for better cache utilization
		// Adjust block sizes to be multiples of SIMD width (8 for AVX2 with floats)
		// Block sizes for better cache utilization
		const int BN = 32; // Block size for n dimension
		const int BK = 128; // Block size for k dimension
		const int BM = m; // Block size for m dimension

		#pragma omp parallel for collapse(2)
		for (int i0 = 0; i0 < n; i0 += BN) {
			for (int j0 = 0; j0 < m; j0 += BM) {
				for (int l0 = 0; l0 < k; l0 += BK) {
					// Compute boundary limits for each block
					const int iLimit = std::min(i0 + BN, n);
					const int jLimit = std::min(j0 + BM, m);
					const int lLimit = std::min(l0 + BK, k);
					// const int iLimit = i0+BN;
					// const int jLimit = j0 + BM;
					// const int lLimit = l0 + BK;
					
					// Process block
					for (int i = i0; i < iLimit; i++) {
						for (int l = l0; l < lLimit; l++) {
							const float m1_il = m1.get()[i * k + l]; // Cache this value
							for (int j = j0; j < jLimit; j++) {
								result.get()[i * m + j] += m1_il * m2.get()[l * m + j];
							}
						}
					}
				}
			}
		}

		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();

		// Aligned memory will be deallocated automatically by unique_ptr with custom deleter
		return sol_path;
	}
};