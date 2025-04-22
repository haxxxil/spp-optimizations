#pragma GCC optimize("O3,unroll-loops")
// Enable AVX-512 instruction sets
#pragma GCC target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl,bmi,bmi2,lzcnt,popcnt")

#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <omp.h>
#include <algorithm>

namespace solution{
	std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m){
		std::string sol_path = std::filesystem::temp_directory_path() / "student_sol.dat";
		std::ofstream sol_fs(sol_path, std::ios::binary);
		std::ifstream m1_fs(m1_path, std::ios::binary), m2_fs(m2_path, std::ios::binary);
		
		// Use aligned allocation for better performance with AVX-512 loads/stores
		float* m1_data = (float*)_mm_malloc(n * k * sizeof(float), 64); // 64-byte alignment for AVX-512
		float* m2_data = (float*)_mm_malloc(k * m * sizeof(float), 64);
		float* result_data = (float*)_mm_malloc(n * m * sizeof(float), 64);
		
		// Use unique_ptr with custom deleter for automatic cleanup
		auto m1 = std::unique_ptr<float, void(*)(void*)>(m1_data, _mm_free);
		auto m2 = std::unique_ptr<float, void(*)(void*)>(m2_data, _mm_free);
		auto result = std::unique_ptr<float, void(*)(void*)>(result_data, _mm_free);
		
		if (!m1 || !m2 || !result) {
			throw std::runtime_error("Failed to allocate aligned memory for matrices.");
		}
		
		m1_fs.read(reinterpret_cast<char*>(m1.get()), sizeof(float) * n * k);
		m2_fs.read(reinterpret_cast<char*>(m2.get()), sizeof(float) * k * m);
		m1_fs.close(); m2_fs.close();
		
		// Initialize result matrix to zeros
		#pragma omp parallel for schedule(static, 32)
		for(int i = 0; i < n*m; i++) {
			result.get()[i] = 0.0f;
		}
		
		// Transpose m2 for better memory access patterns
		auto m2t = std::unique_ptr<float, void(*)(void*)>((float*)_mm_malloc(m * k * sizeof(float), 64), _mm_free);
		
		// Optimize transpose operation with AVX-512
		#pragma omp parallel for schedule(static)
		for(int j = 0; j < m; j += 16) {
			for(int i = 0; i < k; i++) {
				// Handle full 16-element chunks and edge cases
				int jLimit = std::min(j + 16, m);
				for(int jOffset = 0; jOffset < jLimit - j; jOffset++) {
					m2t.get()[(j + jOffset) * k + i] = m2.get()[i * m + j + jOffset];
				}
			}
		}
		
		// Define block sizes for better cache utilization
		// Adjusted for AVX-512 and the specific CPU's cache sizes
		const int BLOCK_I = 96;  // Block size for dimension n (rows of A)
		const int BLOCK_J = 256; // Block size for dimension m (columns of B)
		const int BLOCK_K = 128; // Block size for dimension k (inner dimension)
		
		// Set number of threads - target machine has 64 cores
		int max_threads = omp_get_max_threads();
		omp_set_num_threads(std::min(max_threads, 64));
		
		// Calculate which NUMA node each thread belongs to
		// For our target system with 2 NUMA nodes, thread IDs 0-31 are on node 0, 32-63 on node 1
		#pragma omp parallel
		{
			int thread_id = omp_get_thread_num();
			int numa_node = thread_id / 32; // 0 for threads 0-31, 1 for threads 32-63
			
			// Each thread processes blocks primarily from its NUMA node
			#pragma omp for collapse(2) schedule(static)
			for(int i = 0; i < n; i += BLOCK_I) {
				for(int j = 0; j < m; j += BLOCK_J) {
					const int i_end = std::min(i + BLOCK_I, n);
					const int j_end = std::min(j + BLOCK_J, m);
					
					// Process blocks of k dimension for better cache utilization
					for(int k_block = 0; k_block < k; k_block += BLOCK_K) {
						const int k_end = std::min(k_block + BLOCK_K, k);
						
						// Process block with AVX-512 (16 floats at once)
						for(int i_idx = i; i_idx < i_end; i_idx++) {
							for(int j_idx = j; j_idx < j_end; j_idx += 16) { // Process 16 elements at once with AVX-512
								
								// Handle edge cases where j_idx+16 might go beyond j_end
								int j_limit = std::min(j_idx + 16, j_end);
								int j_valid = j_limit - j_idx;
								
								// Create mask for vector operations when handling edges
								__mmask16 mask = (j_valid == 16) ? 0xFFFF : (1 << j_valid) - 1;
								
								// Load initial result values with mask
								__m512 c_vec = _mm512_maskz_load_ps(mask, &result.get()[i_idx * m + j_idx]);
								
								// Inner product calculation
								for(int k_idx = k_block; k_idx < k_end; k_idx++) {
									// Broadcast the A element to all lanes
									__m512 a_val = _mm512_set1_ps(m1.get()[i_idx * k + k_idx]);
									
									// Load elements from transposed B with mask
									__m512 b_vec = _mm512_maskz_loadu_ps(mask, &m2t.get()[j_idx * k + k_idx]);
									
									// Multiply and accumulate: c += a * b
									c_vec = _mm512_fmadd_ps(a_val, b_vec, c_vec);
								}
								
								// Store the result back with mask
								_mm512_mask_store_ps(&result.get()[i_idx * m + j_idx], mask, c_vec);
							}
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