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
        
		#pragma omp parallel
		{
			int tid = omp_get_thread_num();
			int tt = omp_get_num_threads();
			int bs = 32;
			for(int z=bs*tid; z<n*m; z+=bs*tt)
			{
				for(int y=z; y<z+bs; y++)
				{
					int i = y/m;
					int j = y%m;
					for(int l=0; l<k; l++)
					{
						result[y] += m1[i*k + l] * m2t[j*k + l];
					}
				}
			}
		}
		sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
		sol_fs.close();
		return sol_path;
	}
};