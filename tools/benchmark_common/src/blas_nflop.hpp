/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_BENCHMARK_BLAS_NFLOP_HPP
#define PERFLIBS_BENCHMARK_BLAS_NFLOP_HPP

#include <cstdint>
#include <type_traits>

#include "perflibs_type_traits.hpp"

namespace perflibs::linalg {

/**
 * Get the number of floating-point operations that must be done to complete a
 * particular level-3 BLAS operation. Note that you can emulate level-1 and
 * level-2 BLAS functions by setting certain dimensions of the problem to 1 (or
 * 0 in the case of k, if there is no accumulation step).
 *
 * @tparam T The working precision of the operation (complex arithmetic
 *           requires more FLOPs).
 * @param[in] m The first non-accumulating dimension of the problem.
 * @param[in] n The second non-accumulating dimension of the problem.
 * @param[in] k The accumulating dimension of the problem.
 * @param[in] have_alpha Whether we should take a multiplication of the
 *                       accumulation by an alpha parameter into account.
 * @param[in] have_beta  Whether we should take a pre-multiplication of the
 *                       output array by a beta parameter into account.
 */
template<typename T>
inline std::int64_t get_nflops(const std::int64_t m, const std::int64_t n, const std::int64_t k, const bool have_alpha, const bool have_beta) {
	constexpr int op_tol_mod_mul = is_complex_v<std::remove_cv_t<T>> ? 6 : 1;
	constexpr int op_tol_mod_mac = is_complex_v<std::remove_cv_t<T>> ? 8 : 2;
	const auto elements = m * n;

	std::int64_t nflops = 0;
	if (k > 0) {
		// k multiply-accumulate ops per element, m*n times.
		nflops += elements * (k-1) * op_tol_mod_mac;
		// the first one should be a multiply rather than a multiply-accumulate
		nflops += elements * op_tol_mod_mul;
	}

	if (!have_alpha && !have_beta) {
		return nflops;
	}

	// can do one of the two operations as a multiply-accumulate
	// the other one (if present) needs to just be a lone multiply.
	nflops += elements * op_tol_mod_mac;
	if (have_alpha && have_beta) {
		nflops += elements * op_tol_mod_mul;
	}
	return nflops;
}

// Count GEMM arithmetic using working precision T and the supplied scalars.
// Setting the output to zero or leaving it unchanged requires no arithmetic.
template<typename T, typename ScalarType>
inline std::int64_t get_gemm_nflops(const std::int64_t m, const std::int64_t n, const std::int64_t k,
	const ScalarType alpha, const ScalarType beta) {
	if(m == 0 || n == 0) return 0;
	constexpr int multiply_flops = is_complex_v<std::remove_cv_t<T>> ? 6 : 1;
	constexpr int add_flops = is_complex_v<std::remove_cv_t<T>> ? 2 : 1;
	const auto elements = m * n;
	const ScalarType zero { 0 };
	const ScalarType one { 1 };

	// With no product, only a nonzero, nonunit beta requires arithmetic.
	if(alpha == zero || k == 0) return beta == zero || beta == one ? 0 : elements * multiply_flops;

	auto nflops = get_nflops<T>(m, n, k, false, false);
	if(alpha != one) nflops += elements * multiply_flops;
	if(beta != zero) {
		nflops += elements * add_flops;
		if(beta != one) nflops += elements * multiply_flops;
	}
	return nflops;
}

} // namespace perflibs::linalg

#endif // PERFLIBS_BENCHMARK_BLAS_NFLOP_HPP
