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
#include <vector>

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

        // Convert m1 to CSR format
		auto start = std::chrono::high_resolution_clock::now();
        std::vector<int> m1_row_ptr(n + 1, 0), m1_col_idx;
        std::vector<float> m1_values;
        for (int i = 0; i < n; ++i) {
            #pragma omp parallel for
            for (int j = 0; j < k; ++j) {
                float val = m1_data[i * k + j];
				// std::cerr<<i<<" "<<j<<" "<<std::to_string(val)<<"\n";
                if (val - 0.0f > 1e-6f) {
                    #pragma omp critical
                    {
                        m1_col_idx.push_back(j);
                        m1_values.push_back(val);
                    }
                }
            }
            m1_row_ptr[i + 1] = m1_col_idx.size();
        }

        // Convert m2 to CSC format
        std::vector<int> m2_row_ptr(k + 1, 0), m2_col_idx;
        std::vector<float> m2_values;
        for (int i = 0; i < k; ++i) {
            #pragma omp parallel for
            for (int j = 0; j < m; ++j) {
                float val = m2_data[i * m + j];
				// std::cerr<<i<<" "<<j<<" "<<std::to_string(val)<<"\n";
                if (val - 0.0f > 1e-6f) {
                    #pragma omp critical
                    {
                        m2_col_idx.push_back(j);
                        m2_values.push_back(val);
                    }
                }
            }
            m2_row_ptr[i + 1] = m2_col_idx.size();
        }
		auto stop = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(stop - start);
		std::cout<<"Format time: "<<duration.count()<<"\n";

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

        // Sparse matrix multiplication (CSR x CSC)
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
			__builtin_prefetch(result.get() + i*m, 1, 0);
            for (int idx1 = m1_row_ptr[i]; idx1 < m1_row_ptr[i + 1]; ++idx1) {
                int k_idx = m1_col_idx[idx1];
                float val1 = m1_values[idx1];
				// std::cerr<<" "<<i<<" "<<k_idx<<"\n";

                for (int idx2 = m2_row_ptr[k_idx]; idx2 < m2_row_ptr[k_idx + 1]; ++idx2) {
                    int j = m2_col_idx[idx2];
                    float val2 = m2_values[idx2];
					// std::cerr<<i<<" "<<j<<" reached\n";

                    // #pragma omp atomic
                    result.get()[i * m + j] += val1 * val2;
                }
            }
        }

        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();

        return sol_path;
    }
};