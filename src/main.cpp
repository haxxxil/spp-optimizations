#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <omp.h>
#include <vector>
#include <bitset>

namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);

        // Read m1 and m2 in row-major format
        std::vector<float> m1_data(n * k), m2_data(k * m);
        m1_fs.read(reinterpret_cast<char*>(m1_data.data()), sizeof(float) * n * k);
        m2_fs.read(reinterpret_cast<char*>(m2_data.data()), sizeof(float) * k * m);
        m1_fs.close();
        m2_fs.close();

        // Create bitsets for m1 and m2
		auto start = std::chrono::high_resolution_clock::now();
		// const std::string student_sol_path = solution::compute(m1_path, m2_path, n, k, m);
        std::vector<std::bitset<4096>> m1_bitsets(n), m2_bitsets(m);
        #pragma omp parallel for collapse(2) schedule(dynamic, 64)
		for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                if (m1_data[i * k + j] != 0.0f) {
                    m1_bitsets[i].set(j);
                }
            }
        }

		#pragma omp parallel for collapse(2) schedule(dynamic, 64)
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < k; ++i) {
                if (m2_data[i * m + j] != 0.0f) {
                    m2_bitsets[j].set(i);
                }
            }
        }
		auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Format time: "<<duration.count()<<" ms\n";

        // Allocate result matrix
        float* result_data = (float*)_mm_malloc(n * m * sizeof(float), 64);
        auto result = std::unique_ptr<float, void(*)(void*)>(result_data, _mm_free);

        // Initialize result matrix to zero
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                result.get()[i * m + j] = 0.0f;
            }
        }

        // Sparse matrix multiplication using bitsets
        #pragma omp parallel for collapse(2) schedule(dynamic, 16)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                std::bitset<4096> common = m1_bitsets[i] & m2_bitsets[j];
                for (int idx = 0; idx < k; ++idx) {
                    if (common.test(idx)) {
                        result.get()[i * m + j] += m1_data[i * k + idx] * m2_data[idx * m + j];
                    }
                }
            }
        }

        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();

        return sol_path;
    }
};