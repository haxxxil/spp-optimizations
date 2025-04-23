#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
// Remove the conflicting target pragma that's causing issues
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
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <string.h>

// Define a master switch for timing
#define ENABLE_TIMING 1

#if ENABLE_TIMING
    #define START_TIMER(name) auto start_##name = std::chrono::high_resolution_clock::now();
    #define STOP_TIMER(name) auto end_##name = std::chrono::high_resolution_clock::now(); \
        std::cerr << #name << " time: " << \
        std::chrono::duration_cast<std::chrono::milliseconds>(end_##name - start_##name).count() \
        << " ms" << std::endl;
#else
    #define START_TIMER(name)
    #define STOP_TIMER(name)
#endif

namespace solution {

    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        START_TIMER(total_computation);
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        std::ofstream sol_fs(sol_path, std::ios::binary);
        std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);

        // Read m1 and m2 in row-major format
        START_TIMER(file_reading);
        // Use mmap for faster file reading and directly access mapped memory
        int m1_fd = open(m1_path.c_str(), O_RDONLY);
        int m2_fd = open(m2_path.c_str(), O_RDONLY);

        if (m1_fd == -1 || m2_fd == -1) {
            perror("Error opening file");
            exit(EXIT_FAILURE);
        }

        float* m1_data = (float*)mmap(nullptr, sizeof(float) * n * k, PROT_READ, MAP_PRIVATE, m1_fd, 0);
        float* m2_data = (float*)mmap(nullptr, sizeof(float) * k * m, PROT_READ, MAP_PRIVATE, m2_fd, 0);

        if (m1_data == MAP_FAILED || m2_data == MAP_FAILED) {
            perror("Error mapping file");
            exit(EXIT_FAILURE);
        }

        int result_fd = open(sol_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
        if (result_fd == -1) {
            perror("Error opening result file");
            exit(EXIT_FAILURE);
        }

        if (ftruncate(result_fd, sizeof(float) * n * m) == -1) {
            perror("Error resizing result file");
            exit(EXIT_FAILURE);
        }

        float* result_data = (float*)mmap(nullptr, sizeof(float) * n * m, PROT_READ | PROT_WRITE, MAP_SHARED, result_fd, 0);
        if (result_data == MAP_FAILED) {
            perror("Error mapping result file");
            exit(EXIT_FAILURE);
        }

        close(m1_fd);
        close(m2_fd);
        // close(result_fd);
        STOP_TIMER(file_reading);

        // Convert m1 to CSR format
        START_TIMER(m1_to_csr);
        std::vector<int> m1_row_ptr(n + 1, 0), m1_col_idx;
        std::vector<float> m1_values;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                float val = m1_data[i * k + j];
				// std::cerr<<i<<" "<<j<<" "<<std::to_string(val)<<"\n";
                if (val - 0.0f > 1e-6f) {
                    m1_col_idx.push_back(j);
                    m1_values.push_back(val);
                }
            }
            m1_row_ptr[i + 1] = m1_col_idx.size();
        }
        STOP_TIMER(m1_to_csr);

        // Convert m2 to CSC format
        START_TIMER(m2_to_csc);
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
        STOP_TIMER(m2_to_csc);

        // Allocate result matrix
        START_TIMER(allocation_and_init);

        // Initialize result matrix to zero
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                result_data[i * m + j] = 0.0f;
            }
        }
        STOP_TIMER(allocation_and_init);

        // Sparse matrix multiplication (CSR x CSC)
        START_TIMER(spmm_computation);
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
			__builtin_prefetch(result_data + i*m, 1, 0);
            for (int idx1 = m1_row_ptr[i]; idx1 < m1_row_ptr[i + 1]; ++idx1) {
                int k_idx = m1_col_idx[idx1];
                float val1 = m1_values[idx1];
				// std::cerr<<" "<<i<<" "<<k_idx<<"\n";

                for (int idx2 = m2_row_ptr[k_idx]; idx2 < m2_row_ptr[k_idx + 1]; ++idx2) {
                    int j = m2_col_idx[idx2];
                    float val2 = m2_values[idx2];
					// std::cerr<<i<<" "<<j<<" reached\n";

                    // #pragma omp atomic
                    result_data[i * m + j] += val1 * val2;
                }
            }
        }
        STOP_TIMER(spmm_computation);

        // Write result matrix to file
        // START_TIMER(file_writing);
        // sol_fs.write(reinterpret_cast<const char*>(result_data), sizeof(float) * n * m);
        // sol_fs.close();
        // STOP_TIMER(file_writing);

        // Use msync to flush changes to the memory-mapped file
        if (msync(result_data, sizeof(float) * n * m, MS_SYNC) == -1) {
            perror("Error syncing result file");
            exit(EXIT_FAILURE);
        }

        // Ensure result_data is unmapped after use
        munmap(result_data, sizeof(float) * n * m);
        close(result_fd);

        STOP_TIMER(total_computation);
        return sol_path;
    }
};