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
		// std::cerr<<"check cerr\n";
		// Initialize result matrix to zeros

		// Parallelize the matrix multiplication
		#pragma omp parallel
		{
			int tid = omp_get_thread_num();
			int tt = omp_get_num_threads();
			int bs = 64;
			for (int i = 0; i < n; i++) {
				for (int l = 0; l < k; l++) {
					float m1_val = m1[i*k + l];
					// for(int j = 0; j < m; j++) {
					// 	result[i*m + j] += m1_val * m2[l*m + j];
					// }
					for(int j=tid*bs; j<m; j+=bs*tt)
					{
						for(int z=j; z<j+bs; z++)
						{
							result[i*m + z] += m1_val * m2[l*m + z];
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