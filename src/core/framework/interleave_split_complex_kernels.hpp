/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_SPLIT_COMPLEX_KERNELS_HPP
#define PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_SPLIT_COMPLEX_KERNELS_HPP

#include "perflibs_numeric_utils.hpp"
#include "framework/linalg_util.hpp"
#include "perflibs_assert.hpp"

namespace perflibs::linalg {

template<typename FloatType>
PERFLIBS_LINALG_INLINE
void n_interleave_split_complex_ir4(
	std::size_t m, std::size_t n,
	const std::complex<FloatType> *a, std::size_t lda,
	std::size_t dst_m, std::size_t dst_n,
	      std::complex<FloatType> *b, std::size_t ldb) {
	using value_type = std::complex<FloatType>;

	const std::size_t n_interleave_rows = 4;

	//dimensions of b
	const std::size_t nb = iround_div(n, n_interleave_rows);
	const std::size_t mb = m * n_interleave_rows;

	PERFLIBS_ASSERT(m <= lda); //the lda is reasonable for the request
	PERFLIBS_ASSERT(mb <= ldb); //the ldb is reasonable for the request

	for (std::size_t j=0; j < nb; j++) { // col
		for(std::size_t i=0; i < m; i++) { // row
			const auto ai = i;
			const auto aj = j*n_interleave_rows;

			const auto dst = b + j * ldb + i * n_interleave_rows;
			const auto src = a + aj * lda + ai;
			const auto v0 = src[0];
			const auto v1 = aj + 1 < n ? src[lda] : zero<value_type>;
			const auto v2 = aj + 2 < n ? src[2 * lda] : zero<value_type>;
			const auto v3 = aj + 3 < n ? src[3 * lda] : zero<value_type>;
			dst[0] = {v0.real(), v1.real()};
			dst[1] = {v2.real(), v3.real()};
			dst[2] = {v0.imag(), v1.imag()};
			dst[3] = {v2.imag(), v3.imag()};
		}
	}
}

template<typename FloatType>
PERFLIBS_LINALG_INLINE
void t_interleave_split_complex_ir4(
	std::size_t am, std::size_t an,
	const std::complex<FloatType> *a, std::size_t lda,
	std::size_t dstm, std::size_t dstn,
	      std::complex<FloatType> *b, std::size_t ldb) {
	using value_type = std::complex<FloatType>;

	const std::size_t n_interleave_rows = 4;

	//dimensions of b
	const std::size_t nb = iround_div(am, n_interleave_rows);

	for (std::size_t j=0; j < nb; j++) { // col
		for(std::size_t i=0; i < an; i++) { // row
			const auto ai = j * n_interleave_rows;
			const auto aj = i;

			const auto dst = b + j * ldb + i * n_interleave_rows;
			const auto src = a + aj * lda + ai;
			const auto v0 = src[0];
			const auto v1 = ai + 1 < am ? src[1] : zero<value_type>;
			const auto v2 = ai + 2 < am ? src[2] : zero<value_type>;
			const auto v3 = ai + 3 < am ? src[3] : zero<value_type>;
			dst[0] = {v0.real(), v1.real()};
			dst[1] = {v2.real(), v3.real()};
			dst[2] = {v0.imag(), v1.imag()};
			dst[3] = {v2.imag(), v3.imag()};
		}
	}
}

} //namespace perflibs::linalg

#endif //PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_SPLIT_COMPLEX_KERNELS_HPP
