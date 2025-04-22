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

		auto m1p = m1.get();
		auto m2p = m2.get();
		auto rp = result.get();

		// Initialize result matrix to zero (important for accumulation)
		// Can be partially vectorized, but a simple loop is clear here.
		#pragma omp parallel for
		for(int i = 0; i < n * m; ++i) rp[i] = 0.0f;

		#pragma omp parallel
		{
			int tid = omp_get_thread_num();
			int tt = omp_get_num_threads();
			int js = 256;
			for(int jb = 0; jb<m; jb+=js)
			{
				int je = jb + js;
				for(int i=0; i<n; i++)
				{
					if(i%tt!=tid) continue;
					for(int l=0; l<k; l++)
					{
						float mli = m1p[i*k + l];
						__m512 mli_vec = _mm512_set1_ps(mli);
						int j = jb;
						for (; j <= je - 16; j += 16) {
							__m512 m2_vec = _mm512_loadu_ps(&m2p[l*m + j]);
							__m512 res_vec = _mm512_loadu_ps(&rp[i*m + j]);
							res_vec = _mm512_add_ps(res_vec, _mm512_mul_ps(mli_vec, m2_vec));
							_mm512_storeu_ps(&rp[i*m + j], res_vec);
						}
						// Handle remaining elements
						for (; j < je; j++) {
							rp[i*m + j] += mli * m2p[l*m + j];
						}
					}
				}
			}
		}

		// #pragma omp parallel for schedule(dynamic)
		// for(int i=0; i<n; i++)
		// {
		// 	for(int l=0; l<k; l++)
		// 	{
		// 		float mli = m1[i*k + l];
		// 		for(int j=0; j<m; j++)
		// 		{
		// 			result[i*m + j] += mli * m2[l*m + j];
		// 		}
		// 	}
		// }

		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};