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
		// for (int i = 0; i < n * m; i++) {
		// 	result[i] = 0.0f;
		// }

		// Block sizes for better cache utilization
		const int BN = 512; // Block size for n dimension
		const int BK = 512; // Block size for k dimension
		const int BM = 512; // Block size for m dimension

		// #pragma omp parallel for collapse(2)
		for (int i0 = 0; i0 < n; i0 += BN) {
			for (int j0 = 0; j0 < m; j0 += BM) {
				for (int l0 = 0; l0 < k; l0 += BK) {
					// Compute boundary limits for each block
					const int iLimit = std::min(i0 + BN, n);
					const int jLimit = std::min(j0 + BM, m);
					const int lLimit = std::min(l0 + BK, k);
					
					// Process block
					#pragma omp parallel for
					for (int i = i0; i < iLimit; i++) {
						for (int l = l0; l < lLimit; l++) {
							const float m1_il = m1[i * k + l]; // Cache this value
							// Prefetch the next block of m2 data
							// __builtin_prefetch(&m2[l * m + j0], 0, 1);
							for (int j = j0; j < jLimit; j++) {
								result[i * m + j] += m1_il * m2[l * m + j];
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
};