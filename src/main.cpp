#pragma GCC optimize("O3,unroll-loops")

// Choose either AVX2 or AVX512 based on what your processor supports
// Uncomment only one of these:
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
#include <cstring>
#include <chrono>  // Add chrono for timing
#include <fcntl.h> // For open, close
#include <unistd.h> // For read, write, close
#include <sys/mman.h> // For mmap, munmap
#include <sys/stat.h> // For file size determination

// Timing macros
#define TIMER_START(label) \
    auto start_##label = std::chrono::high_resolution_clock::now();

#define TIMER_END(label) \
    auto end_##label = std::chrono::high_resolution_clock::now(); \
    std::cout << "Time taken for " << #label << ": " \
              << std::chrono::duration_cast<std::chrono::microseconds>(end_##label - start_##label).count() \
              << " us" << std::endl;

// Define if we're using AVX-512
#if defined(__AVX512F__)
#define USE_AVX512 1
#else
#define USE_AVX512 0
#endif

// Function to check if AVX-512 is supported
bool isAVX512Supported() {
    return USE_AVX512;
}

// Structure to store sparse matrix data with separate arrays
struct SparseMatrix {
    int* row_ptr;      // CSR row pointers
    int* col_idx;      // Column indices
    float* values;     // Non-zero values
    int rows;          // Number of rows
    int cols;          // Number of columns
    int nnz;           // Number of non-zero elements
    
    SparseMatrix(int r, int c, int estimated_nnz) : rows(r), cols(c), nnz(0) {
        // Allocate memory with proper alignment
        row_ptr = (int*)_mm_malloc((r + 1) * sizeof(int), 64);
        col_idx = (int*)_mm_malloc(estimated_nnz * sizeof(int), 64);
        values = (float*)_mm_malloc(estimated_nnz * sizeof(float), 64);
        
        // Initialize row_ptr
        memset(row_ptr, 0, (r + 1) * sizeof(int));
    }
    
    ~SparseMatrix() {
        if (row_ptr) _mm_free(row_ptr);
        if (col_idx) _mm_free(col_idx);
        if (values) _mm_free(values);
    }
};

namespace solution {
    // Fast file loading using memory mapping
    float* load_matrix_mmap(const std::string& filepath, size_t size_bytes) {
        int fd = open(filepath.c_str(), O_RDONLY);
        if (fd == -1) {
            throw std::runtime_error("Failed to open input file: " + filepath);
        }
        
        // Create memory mapping
        void* mapped_data = mmap(nullptr, size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd); // Close file descriptor, mapping remains valid
        
        if (mapped_data == MAP_FAILED) {
            throw std::runtime_error("Failed to memory map input file: " + filepath);
        }
        
        // Advise the kernel about access pattern
        madvise(mapped_data, size_bytes, MADV_SEQUENTIAL);
        
        // Allocate aligned memory for matrix data
        float* matrix = (float*)_mm_malloc(size_bytes, 64);
        if (!matrix) {
            munmap(mapped_data, size_bytes);
            throw std::runtime_error("Failed to allocate memory for matrix");
        }
        
        // Copy data from mapped memory to aligned memory
        memcpy(matrix, mapped_data, size_bytes);
        
        // Unmap the file
        munmap(mapped_data, size_bytes);
        
        return matrix;
    }
    
    // Fast file writing using direct I/O
    void write_matrix_direct(const std::string& filepath, const float* data, size_t size_bytes) {
        // Open file with O_DIRECT for faster writing if supported by filesystem
        #ifdef O_DIRECT
        int fd = open(filepath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd == -1) {
            // Try without O_DIRECT if it's not supported
            fd = open(filepath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        #else
        int fd = open(filepath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        #endif
        
        if (fd == -1) {
            throw std::runtime_error("Failed to open output file: " + filepath);
        }
        
        // Use large buffer size for better performance
        constexpr size_t BUFFER_SIZE = 1024 * 1024; // 1MB buffer
        size_t bytes_written = 0;
        
        while (bytes_written < size_bytes) {
            size_t chunk_size = std::min(BUFFER_SIZE, size_bytes - bytes_written);
            ssize_t result = write(fd, reinterpret_cast<const char*>(data) + bytes_written, chunk_size);
            
            if (result == -1) {
                close(fd);
                throw std::runtime_error("Error writing to file: " + filepath);
            }
            
            bytes_written += result;
        }
        
        // Ensure data is written to disk
        fsync(fd);
        close(fd);
    }

    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m){
        TIMER_START(total);
        std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
        
        // Calculate matrix sizes
        const size_t m1_size = sizeof(float) * n * k;
        const size_t m2_size = sizeof(float) * k * m;
        const size_t result_size = sizeof(float) * n * m;

        // Allocate memory for output matrix
        TIMER_START(allocation);
        float* result_data = (float*)_mm_malloc(result_size, 64);
        auto result = std::unique_ptr<float, void(*)(void*)>(result_data, _mm_free);
        
        if (!result) {
            throw std::runtime_error("Failed to allocate aligned memory for result matrix.");
        }
        TIMER_END(allocation);

        // Initialize result matrix
        TIMER_START(result_init);
        memset(result.get(), 0, result_size);
        TIMER_END(result_init);

        // Read matrix data from files using memory mapping for better performance
        TIMER_START(file_loading);
        
        // Use parallel file loading
        float *m1_data, *m2_data;
        #pragma omp parallel sections
        {
            #pragma omp section
            {
                m1_data = load_matrix_mmap(m1_path, m1_size);
            }
            #pragma omp section
            {
                m2_data = load_matrix_mmap(m2_path, m2_size);
            }
        }
        
        auto m1 = std::unique_ptr<float, void(*)(void*)>(m1_data, _mm_free);
        auto m2 = std::unique_ptr<float, void(*)(void*)>(m2_data, _mm_free);
        
        if (!m1 || !m2) {
            if(m1) _mm_free(m1.get());
            if(m2) _mm_free(m2.get());
            if(result) _mm_free(result.get());
            throw std::runtime_error("Failed to load input matrices.");
        }
        TIMER_END(file_loading);

        // Count non-zeros in each matrix to allocate sparse format
        TIMER_START(count_nonzeros);
        int m1_nnz = 0;
        int m2_nnz = 0;
        
        // Count non-zeros in m1
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                if (m1.get()[i*k + j] != 0.0f) {
                    m1_nnz++;
                }
            }
        }
        
        // Count non-zeros in m2
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < m; j++) {
                if (m2.get()[i*m + j] != 0.0f) {
                    m2_nnz++;
                }
            }
        }
        TIMER_END(count_nonzeros);
        
        // Create sparse matrix representations
        TIMER_START(sparse_format_conversion);
        // Create CSR format for m1 (transposed for easier multiplication)
        auto m1_sparse = std::make_unique<SparseMatrix>(k, n, m1_nnz);
        
        // First count nnz per row to setup row_ptr
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                if (m1.get()[i*k + j] != 0.0f) {
                    m1_sparse->row_ptr[j+1]++;
                }
            }
        }
        
        // Cumulative sum to get row_ptr
        for (int i = 0; i < k; i++) {
            m1_sparse->row_ptr[i+1] += m1_sparse->row_ptr[i];
        }
        
        // Fill in col_idx and values
        std::vector<int> row_counters(k, 0);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                float val = m1.get()[i*k + j];
                if (val != 0.0f) {
                    int idx = m1_sparse->row_ptr[j] + row_counters[j];
                    m1_sparse->col_idx[idx] = i;
                    m1_sparse->values[idx] = val;
                    row_counters[j]++;
                }
            }
        }
        m1_sparse->nnz = m1_nnz;
        
        // Create CSR format for m2
        auto m2_sparse = std::make_unique<SparseMatrix>(k, m, m2_nnz);
        
        // First count nnz per row to setup row_ptr
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < m; j++) {
                if (m2.get()[i*m + j] != 0.0f) {
                    m2_sparse->row_ptr[i+1]++;
                }
            }
        }
        
        // Cumulative sum to get row_ptr
        for (int i = 0; i < k; i++) {
            m2_sparse->row_ptr[i+1] += m2_sparse->row_ptr[i];
        }
        
        // Fill in col_idx and values
        std::fill(row_counters.begin(), row_counters.end(), 0);
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < m; j++) {
                float val = m2.get()[i*m + j];
                if (val != 0.0f) {
                    int idx = m2_sparse->row_ptr[i] + row_counters[i];
                    m2_sparse->col_idx[idx] = j;
                    m2_sparse->values[idx] = val;
                    row_counters[i]++;
                }
            }
        }
        m2_sparse->nnz = m2_nnz;
        TIMER_END(sparse_format_conversion);
        
        // Free original matrices as we now have sparse representations
        m1.reset();
        m2.reset();

        TIMER_START(matrix_multiplication);
        bool avx512_supported = isAVX512Supported();

        #pragma omp parallel for schedule(dynamic)
        for(int l=0; l<k; l++)
        {
            for(int idx = m1_sparse->row_ptr[l]; idx < m1_sparse->row_ptr[l+1]; idx++)
            {
                const float p_val = m1_sparse->values[idx];
                const int p_row = m1_sparse->col_idx[idx];
                const int base_idx = p_row * m;
                
                const size_t q_size = m2_sparse->row_ptr[l+1] - m2_sparse->row_ptr[l];
                size_t q_idx = 0;

#if USE_AVX512
                // AVX-512 implementation when enabled
                if (q_size >= 16) {
                    // Broadcast p_val to all elements of the register
                    __m512 p_val_vec = _mm512_set1_ps(p_val);
                    
                    // Process 16 elements at a time
                    for (; q_idx + 15 < q_size; q_idx += 16) {
                        // Prepare data for vectorized operations
                        float q_vals[16];
                        int q_indices[16];
                        
                        for (int i = 0; i < 16; i++) {
                            q_vals[i] = m2_sparse->values[m2_sparse->row_ptr[l] + q_idx + i];
                            q_indices[i] = base_idx + m2_sparse->col_idx[m2_sparse->row_ptr[l] + q_idx + i];
                        }
                        
                        // Load q values into vector register
                        __m512 q_val_vec = _mm512_loadu_ps(q_vals);
                        
                        // Compute the products
                        __m512 product = _mm512_mul_ps(p_val_vec, q_val_vec);
                        
                        // Store results back using scatter
                        float temp[16];
                        _mm512_storeu_ps(temp, product);
                        for (int i = 0; i < 16; i++) {
                            #pragma omp atomic
                            result.get()[q_indices[i]] += temp[i];
                        }
                    }
                }
#else
                // AVX2 implementation for non-AVX512 builds
                if (q_size >= 8) {
                    // Broadcast p_val to all elements of the register
                    __m256 p_val_vec = _mm256_set1_ps(p_val);
                    
                    // Process 8 elements at a time (AVX2 register width)
                    for (; q_idx + 7 < q_size; q_idx += 8) {
                        float q_vals[8];
                        int q_indices[8];
                        
                        for (int i = 0; i < 8; i++) {
                            q_vals[i] = m2_sparse->values[m2_sparse->row_ptr[l] + q_idx + i];
                            q_indices[i] = base_idx + m2_sparse->col_idx[m2_sparse->row_ptr[l] + q_idx + i];
                        }
                        
                        // Load q values into vector register
                        __m256 q_val_vec = _mm256_loadu_ps(q_vals);
                        
                        // Compute the products
                        __m256 product = _mm256_mul_ps(p_val_vec, q_val_vec);
                        
                        // Store results back manually (AVX2 doesn't have scatter)
                        float temp[8];
                        _mm256_storeu_ps(temp, product);
                        for (int i = 0; i < 8; i++) {
                            #pragma omp atomic
                            result.get()[q_indices[i]] += temp[i];
                        }
                    }
                }
#endif
                
                // Process remaining elements
                for (; q_idx < q_size; q_idx++) {
                    #pragma omp atomic
                    result.get()[base_idx + m2_sparse->col_idx[m2_sparse->row_ptr[l] + q_idx]] += p_val * m2_sparse->values[m2_sparse->row_ptr[l] + q_idx];
                }
            }
        }
        TIMER_END(matrix_multiplication);

        
        // Write result matrix to file
        TIMER_START(file_writing);
        write_matrix_direct(sol_path, result.get(), result_size);
        TIMER_END(file_writing);
        
        TIMER_END(total);
        return sol_path;
    }
};