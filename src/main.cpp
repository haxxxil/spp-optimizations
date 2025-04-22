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
		#pragma omp parallel for
		for(int i = 0; i < n * m; ++i) result[i] = 0.0f;

		// #pragma omp parallel
		// {
		// 	int tid = omp_get_thread_num();
		// 	int tt = omp_get_num_threads();
		// 	for(int i=0; i<n; i++)
		// 	{
		// 		for(int l=0; l<k; l++)
		// 		{
		// 			if(i%tt!=tid) continue;
		// 			float mli = m1[i*k + l];
		// 			for(int j=0; j<m; j++)
		// 			{
		// 				result[i*m + j] += mli * m2[l*m +j];
		// 			}
		// 		}
		// 	}
		// }

		#pragma omp parallel for schedule(dynamic)
		for(int i=0; i<n; i++)
		{
			for(int l=0; l<k; l++)
			{
				float mli = m1[i*k + l];
				for(int j=0; j<m; j++)
				{
					result[i*m + j] += mli * m2[l*m + j];
				}
			}
		}

		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};