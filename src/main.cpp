#pragma GCC optimize("O3,unroll-loops")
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
		// const auto m2t = std::make_unique<float[]>(k*m);
		// #pragma omp parallel for
		// for(int i=0; i<m; i++)
		// {
		// 	for(int j=0; j<k; j++)
		// 	{
		// 		m2t[i*k + j] = m2[j*m + i];
		// 	}
		// }
		// // std::cerr<<"check cerr\n";
		// // Initialize result matrix to zeros

		// // Parallelize the matrix multiplication
		// int nb = 4;
		// int bsz = k/nb;
		// // #pragma omp parallel for
		// // #pragma omp parallel
		// for(int z=0; z<nb; z++)
		// {
		// 	int st = bsz*z;
		// 	int ed = (z+1)*bsz;
		// 	// int tid = omp_get_thread_num();
		// 	// int tt = omp_get_num_threads();
		// 	#pragma omp parallel for
		// 	for (int i = 0; i < n; i++)
		// 	{
		// 		// if(i%tt!=tid) continue;
		// 		for (int j = 0; j < m; j++)
		// 		{
		// 			// Initialize accumulator to zeros
		// 			int l;
		// 			__m256 sum = _mm256_setzero_ps();
		// 			// Process 8 elements at a time
		// 			for (l = st; l + 7 < ed; l += 8) {
						
		// 				__m256 m1_vec = _mm256_loadu_ps(&m1[i * k + l]);
		// 				__m256 m2t_vec = _mm256_loadu_ps(&m2t[j * k + l]);
		// 				sum = _mm256_add_ps(sum, _mm256_mul_ps(m1_vec, m2t_vec));
						
		// 				// float n1 = 0;
						
		// 				// float n1 = temp[0] + temp[1] + temp[2] + temp[3] + temp[4] + temp[5] + temp[6] + temp[7];
		// 				// result[i * m + j] += dot_product;
		// 				// for(int y=l; y<l+8; y++)
		// 				// {
		// 				// 	result[i*m + j] += m1[i*k + y] * m2t[j*k + y];
		// 				// }
		// 				// float n2 = 0;
		// 				// for(int y=l; y<l+8; y++)
		// 				// {
		// 				// 	// result[i*m + j] += m1[i*k + y] * m2t[j*k + y];
		// 				// }
		// 				// std::cerr<<std::to_string(n2-n1)<<"\n";
		// 				// if(n2!s=n1) std::cerr<<std::to_string(n1)<<" "<<std::to_string(n2)<<"\n";
		// 			}
		// 			float temp[8];
		// 			_mm256_storeu_ps(temp, sum);
		// 			for(int y=0; y<8; y++)
		// 			{
		// 				result[i*m + j] += temp[y];
		// 			}
					
		// 		}
		// 	}
		// }
		#pragma omp parallel for
		for(int i=0; i<n; i++)
		{
			for(int l=0; l<k; l++)
			{
			// 	// Broadcast the m1 value to all elements of a 512-bit vector
			// 	__m512 m1_val = _mm512_set1_ps(m1[i*k + l]);

			// 	// Process 16 elements at a time
			// 	int j;
			// 	for(j = 0; j + 15 < m; j += 16) {
			// 		// Load 16 consecutive values from m2
			// 		__m512 m2_vals = _mm512_loadu_ps(&m2[l*m + j]);
					
			// 		// Load current result values
			// 		__m512 result_vals = _mm512_loadu_ps(&result[i*m + j]);
					
			// 		// Multiply and add
			// 		result_vals = _mm512_fmadd_ps(m1_val, m2_vals, result_vals);
					
			// 		// Store back the results
			// 		_mm512_storeu_ps(&result[i*m + j], result_vals);
			// 	}

				// Handle remaining elements
				for(int j=0; j < m; j++) {
					result[i*m + j] += m1[i*k + l] * m2[l*m + j];
				}
			}
		}
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};