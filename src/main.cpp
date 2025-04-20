#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")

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
		#if defined(__AVX5512F__)
			std::cout<<"AVX512 available\n";
		#endif
		const auto m2t = std::make_unique<float[]>(k*m);
		#pragma omp parallel for
		for(int i=0; i<m; i++)
		{
			for(int j=0; j<k; j++)
			{
				m2t[i*k + j] = m2[j*m + i];
			}
		}
		// std::cerr<<"check cerr\n";
		// Initialize result matrix to zeros

		// Parallelize the matrix multiplication
		int nb = 4;
		int bsz = k/nb;
		// #pragma omp parallel for
		// #pragma omp parallel
		for(int z=0; z<nb; z++)
		{
			int st = bsz*z;
			int ed = (z+1)*bsz;
			// int tid = omp_get_thread_num();
			// int tt = omp_get_num_threads();
			#pragma omp parallel for
			for (int i = 0; i < n; i++)
			{
				// if(i%tt!=tid) continue;
				for (int j = 0; j < m; j++)
				{
					__m256 sum = _mm256_setzero_ps(); // Initialize accumulator to zeros
					int l;

					// Process 8 elements at a time
					for (l = st; l + 7 < ed; l += 8) {
						__m256 m1_vec = _mm256_loadu_ps(&m1[i * k + l]);
						__m256 m2t_vec = _mm256_loadu_ps(&m2t[j * k + l]);
						sum = _mm256_add_ps(sum, _mm256_mul_ps(m1_vec, m2t_vec));
					}

					// Horizontal sum of the 8 elements in the accumulator
					float temp[8];
					_mm256_storeu_ps(temp, sum);
					float dot_product = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];

					// Handle remaining elements
					for (; l < ed; l++) {
						dot_product += m1[i * k + l] * m2t[j * k + l];
					}

					result[i * m + j] += dot_product;
				}
			}
		}
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};