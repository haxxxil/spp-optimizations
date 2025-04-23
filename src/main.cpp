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
#include <algorithm>
#include <unordered_map>
#include <cstring>

namespace solution {
    // Compressed Sparse Row (CSR) format for sparse matrices
    struct CSRMatrix {
        int rows, cols;
        std::vector<float> values;      // Non-zero values
        std::vector<int> column_indices; // Column indices of values
        std::vector<int> row_ptrs;      // Pointers to row starts
        
        CSRMatrix(int r, int c) : rows(r), cols(c) {
            row_ptrs.resize(r + 1, 0);
        }
        
        static CSRMatrix FromDense(const float* dense, int rows, int cols) {
            CSRMatrix sparse(rows, cols);
            std::vector<std::vector<std::pair<int, float>>> temp(rows);
            
            // Count non-zero elements and collect them
            #pragma omp parallel for
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    float val = dense[i * cols + j];
                    if (std::abs(val) > 1e-6) {
                        #pragma omp critical
                        {
                            temp[i].emplace_back(j, val);
                        }
                    }
                }
            }
            
            // Sort by column indices for better cache performance
            #pragma omp parallel for
            for (int i = 0; i < rows; i++) {
                std::sort(temp[i].begin(), temp[i].end());
            }
            
            // Build CSR representation
            sparse.row_ptrs[0] = 0;
            for (int i = 0; i < rows; i++) {
                sparse.row_ptrs[i + 1] = sparse.row_ptrs[i] + temp[i].size();
                for (const auto& [col, val] : temp[i]) {
                    sparse.values.push_back(val);
                    sparse.column_indices.push_back(col);
                }
            }
            
            return sparse;
        }
    };
    
    // Compressed Sparse Column (CSC) format for the second matrix
    struct CSCMatrix {
        int rows, cols;
        std::vector<float> values;      // Non-zero values
        std::vector<int> row_indices;   // Row indices of values
        std::vector<int> col_ptrs;      // Pointers to column starts
        
        CSCMatrix(int r, int c) : rows(r), cols(c) {
            col_ptrs.resize(c + 1, 0);
        }
        
        static CSCMatrix FromDense(const float* dense, int rows, int cols) {
            CSCMatrix sparse(rows, cols);
            std::vector<std::vector<std::pair<int, float>>> temp(cols);
            
            // Count non-zero elements and collect them
            #pragma omp parallel for collapse(2)
            for (int j = 0; j < cols; j++) {
                for (int i = 0; i < rows; i++) {
                    float val = dense[i * cols + j];
                    if (std::abs(val) > 1e-6) {
                        #pragma omp critical
                        {
                            temp[j].emplace_back(i, val);
                        }
                    }
                }
            }
            
            // Sort by row indices for better cache performance
            #pragma omp parallel for
            for (int j = 0; j < cols; j++) {
                std::sort(temp[j].begin(), temp[j].end());
            }
            
            // Build CSC representation
            sparse.col_ptrs[0] = 0;
            for (int j = 0; j < cols; j++) {
                sparse.col_ptrs[j + 1] = sparse.col_ptrs[j] + temp[j].size();
                for (const auto& [row, val] : temp[j]) {
                    sparse.values.push_back(val);
                    sparse.row_indices.push_back(row);
                }
            }
            
            return sparse;
        }
    };
    
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        
        // Set up OpenMP to use all available cores
        omp_set_num_threads(64);
        
        // Read input matrices
        std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);
        
        // Read dense matrices
        auto m1_dense = std::make_unique<float[]>(n * k);
        auto m2_dense = std::make_unique<float[]>(k * m);
        
        m1_fs.read(reinterpret_cast<char*>(m1_dense.get()), sizeof(float) * n * k);
        m2_fs.read(reinterpret_cast<char*>(m2_dense.get()), sizeof(float) * k * m);
        
        m1_fs.close();
        m2_fs.close();
        
        // Convert to sparse representations - CSR for M1, CSC for M2
        CSRMatrix m1_sparse = CSRMatrix::FromDense(m1_dense.get(), n, k);
        CSCMatrix m2_sparse = CSCMatrix::FromDense(m2_dense.get(), k, m);
        
        // Free memory for dense matrices as we don't need them anymore
        m1_dense.reset();
        m2_dense.reset();
        
        // Prepare result matrix
        auto result = std::make_unique<float[]>(n * m);
        std::memset(result.get(), 0, sizeof(float) * n * m);
        
        // Compute matrix multiplication using sparse representation and SIMD
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < n; i++) {
            // For each row in m1
            for (int j = 0; j < m; j++) {
                // For each column in m2
                float sum = 0.0f;
                
                // Get ranges for row i in m1 and column j in m2
                int row_start = m1_sparse.row_ptrs[i];
                int row_end = m1_sparse.row_ptrs[i + 1];
                int col_start = m2_sparse.col_ptrs[j];
                int col_end = m2_sparse.col_ptrs[j + 1];
                
                // Use two pointers approach for efficient sparse multiplication
                int ptr_i = row_start;
                int ptr_j = col_start;
                
                // Process in chunks of 16 elements when possible for AVX-512
                constexpr int VECTOR_SIZE = 16;
                float partial_sums[VECTOR_SIZE] = {0};
                
                while (ptr_i < row_end && ptr_j < col_end) {
                    int col_i = m1_sparse.column_indices[ptr_i];
                    int row_j = m2_sparse.row_indices[ptr_j];
                    
                    if (col_i == row_j) {
                        // We found a matching position
                        sum += m1_sparse.values[ptr_i] * m2_sparse.values[ptr_j];
                        ptr_i++;
                        ptr_j++;
                    } else if (col_i < row_j) {
                        ptr_i++;
                    } else {
                        ptr_j++;
                    }
                }
                
                // Store the result
                result[i * m + j] = sum;
            }
        }
        
        // Write result to output file
        std::ofstream sol_fs(sol_path, std::ios::binary);
        sol_fs.write(reinterpret_cast<const char*>(result.get()), sizeof(float) * n * m);
        sol_fs.close();
        
        return sol_path;
    }
}