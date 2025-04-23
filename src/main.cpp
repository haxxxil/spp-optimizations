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
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

namespace solution {

    
    
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);

        // Use memory mapping to read m1 and m2 in row-major format
        int fd_m1 = open(m1_path.c_str(), O_RDONLY);
        int fd_m2 = open(m2_path.c_str(), O_RDONLY);
        if (fd_m1 == -1 || fd_m2 == -1) {
            throw std::runtime_error("Failed to open matrix files");
        }

        size_t m1_size = sizeof(float) * n * k;
        size_t m2_size = sizeof(float) * k * m;

        float* m1_data = static_cast<float*>(mmap(nullptr, m1_size, PROT_READ, MAP_PRIVATE, fd_m1, 0));
        float* m2_data = static_cast<float*>(mmap(nullptr, m2_size, PROT_READ, MAP_PRIVATE, fd_m2, 0));

        if (m1_data == MAP_FAILED || m2_data == MAP_FAILED) {
            close(fd_m1);
            close(fd_m2);
            throw std::runtime_error("Failed to memory map matrix files");
        }

        close(fd_m1);
        close(fd_m2);

        // Convert m1 to CSR format
        std::vector<int> m1_row_ptr(n + 1, 0), m1_col_idx;
        std::vector<float> m1_values;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                float val = m1_data[i * k + j];
                if (val - 0.0f > 1e-6f) {
                    m1_col_idx.push_back(j);
                    m1_values.push_back(val);
                }
            }
            m1_row_ptr[i + 1] = m1_col_idx.size();
        }

        // Convert m2 to CSC format
        std::vector<int> m2_row_ptr(k + 1, 0), m2_col_idx;
        std::vector<float> m2_values;
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < m; ++j) {
                float val = m2_data[i * m + j];
				// std::cerr<<i<<" "<<j<<" "<<std::to_string(val)<<"\n";
                if (val - 0.0f > 1e-6f) {
                    m2_col_idx.push_back(j);
                    m2_values.push_back(val);
                }
            }
            m2_row_ptr[i + 1] = m2_col_idx.size();
        }

        // Unmap memory after use
        munmap(m1_data, m1_size);
        munmap(m2_data, m2_size);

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