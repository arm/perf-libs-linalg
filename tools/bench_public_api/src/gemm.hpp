/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_PUBLIC_BENCH_GEMM_HPP
#define PERFLIBS_PUBLIC_BENCH_GEMM_HPP

#include "blas_nflop.hpp"
#include "input.hpp"
#include "pl_linalg_int.h"
#include "random_data.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace perflibs::linalg::public_bench {

// Read a transpose flag as uppercase N, T, or C, defaulting to N and rejecting other values.
inline char transpose_option(const nlohmann::json& input, const char* name) {
	const auto value = input.value(name, std::string { "N" });
	if(value == "N" || value == "n") return 'N';
	if(value == "T" || value == "t") return 'T';
	if(value == "C" || value == "c") return 'C';
	throw std::invalid_argument(std::string(name) + " must be N, T, or C");
}

template<typename T>
struct gemm_parameters {
	char transa, transb;
	pl_linalg_int_t m, n, k;
	pl_linalg_int_t lda, ldb, ldc;
	T alpha, beta;
};

// Read and validate GEMM arguments, applying defaults.
template<typename T>
gemm_parameters<T> parse_gemm(const nlohmann::json& input) {
	check_fields(input, { "transa", "transb", "m", "n", "k", "alpha", "beta", "lda", "ldb", "ldc" });
	const auto transa = transpose_option(input, "transa");
	const auto transb = transpose_option(input, "transb");
	const auto m = required_integer<pl_linalg_int_t>(input, "m", 0);
	const auto n = required_integer<pl_linalg_int_t>(input, "n", 0);
	const auto k = required_integer<pl_linalg_int_t>(input, "k", 0);
	const auto min_lda = std::max<pl_linalg_int_t>(1, transa == 'N' ? m : k);
	const auto min_ldb = std::max<pl_linalg_int_t>(1, transb == 'N' ? k : n);
	const auto min_ldc = std::max<pl_linalg_int_t>(1, m);
	const auto lda = integer_option(input, "lda", min_lda, min_lda);
	const auto ldb = integer_option(input, "ldb", min_ldb, min_ldb);
	const auto ldc = integer_option(input, "ldc", min_ldc, min_ldc);
	const auto alpha = scalar_option<T>(input, "alpha", 1);
	const auto beta = scalar_option<T>(input, "beta", 0);
	return { transa, transb, m, n, k, lda, ldb, ldc, alpha, beta };
}

// Compute the storage size for validated matrix dimensions, including padding, while checking allocation limits.
template<typename T>
std::size_t matrix_elements(const pl_linalg_int_t leading_dimension, const pl_linalg_int_t columns) {
	const std::size_t rows = leading_dimension;
	const std::size_t cols = columns;
	if(cols != 0 && rows > std::vector<T>().max_size() / cols) {
		throw std::invalid_argument("Matrix allocation size exceeds the supported range");
	}
	// Keep a valid pointer even when a public BLAS call has an empty operand.
	return std::max<std::size_t>(1, rows * cols);
}

template<typename T>
class gemm_case {
private:
	const gemm_parameters<T> parameters;
	std::vector<T> a, b, c;

public:
	// Validate the case, allocate its matrices, and fill them with reproducible random values before measurement.
	explicit gemm_case(const nlohmann::json& input) : parameters(parse_gemm<T>(input)) {
		const auto& p = parameters;
		// Check all three sizes before allocating any matrix.
		const auto a_size = matrix_elements<T>(p.lda, p.transa == 'N' ? p.k : p.m);
		const auto b_size = matrix_elements<T>(p.ldb, p.transb == 'N' ? p.n : p.k);
		const auto c_size = matrix_elements<T>(p.ldc, p.n);
		a.resize(a_size);
		b.resize(b_size);
		c.resize(c_size);
		std::mt19937 generator { 0 };
		fill_random(std::span { a }, generator);
		fill_random(std::span { b }, generator);
		fill_random(std::span { c }, generator);
	}

	std::int64_t flops_per_call() const {
		const auto& p = parameters;
		return get_gemm_nflops<T>(p.m, p.n, p.k, p.alpha, p.beta);
	}

	// Call the supplied public GEMM function with the stored arguments and matrix buffers.
	template<auto function>
	void invoke() {
		const auto& p = parameters;
		function(&p.transa, &p.transb, &p.m, &p.n, &p.k, &p.alpha, a.data(), &p.lda,
			b.data(), &p.ldb, &p.beta, c.data(), &p.ldc);
	}
};

} // namespace perflibs::linalg::public_bench

#endif
