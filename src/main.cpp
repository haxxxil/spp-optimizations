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
#include <vector>
#include <bitset>
#include <functional>

inline void set_bit(__m256i* bitset, int index) {
    int chunk = index / 256;
    int offset = index % 256;
    __m256i mask = _mm256_set1_epi64x(1ULL << offset);
    bitset[chunk] = _mm256_or_si256(bitset[chunk], mask);
}

inline bool test_bit(const __m256i* bitset, int index) {
    int chunk = index / 256;
    int offset = index % 256;
    __m256i mask = _mm256_set1_epi64x(1ULL << offset);
    __m256i result = _mm256_and_si256(bitset[chunk], mask);
    return !_mm256_testz_si256(result, result);
}

inline void and_bitsets(const __m256i* bitset1, const __m256i* bitset2, __m256i* result, int num_chunks) {
    for (int i = 0; i < num_chunks; ++i) {
        result[i] = _mm256_and_si256(bitset1[i], bitset2[i]);
    }
}

inline void iterate_set_bits(const __m256i* bitset, int size, int num_chunks, std::function<void(int)> callback) {
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        __m256i current = bitset[chunk];
        for (int offset = 0; offset < 256; ++offset) {
            if (_mm256_testz_si256(current, _mm256_set1_epi64x(1ULL << offset)) == 0) {
                int index = chunk * 256 + offset;
                if (index < size) {
                    callback(index);
                }
            }
        }
    }
}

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
        int num_chunks = (k + 255) / 256;
        std::vector<__m256i> m1_bitsets(n * num_chunks, _mm256_setzero_si256());
        std::vector<__m256i> m2_bitsets(m * num_chunks, _mm256_setzero_si256());

        #pragma omp parallel for collapse(2) schedule(dynamic, 64)
		for (int i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                if (m1_data[i * k + j] != 0.0f) {
                    set_bit(m1_bitsets.data() + i * num_chunks, j);
                }
            }
        }

		#pragma omp parallel for collapse(2) schedule(dynamic, 64)
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < k; ++i) {
                if (m2_data[i * m + j] != 0.0f) {
                    set_bit(m2_bitsets.data() + j * num_chunks, i);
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
                std::vector<__m256i> common(num_chunks, _mm256_setzero_si256());
                and_bitsets(m1_bitsets.data() + i * num_chunks, m2_bitsets.data() + j * num_chunks, common.data(), num_chunks);
                iterate_set_bits(common.data(), k, num_chunks, [&](int idx) {
                    result.get()[i * m + j] += m1_data[i * k + idx] * m2_data[idx * m + j];
                });
            }
        }

        // Write result matrix to file
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();

        return sol_path;
    }
};