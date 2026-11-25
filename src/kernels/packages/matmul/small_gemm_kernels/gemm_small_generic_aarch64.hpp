/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef GEMM_SMALL_GENERIC_AARCH64_HPP
#define GEMM_SMALL_GENERIC_AARCH64_HPP

#include "framework/linalg_blas_types.hpp"

namespace perflibs::gemm {

// Serial rectangles with original matrix strides. The caller supplies nonzero M, N and K.
void sgemm_unpacked_nn_12x4(
	linalg::perflibs_trans transa, linalg::perflibs_trans transb, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc);

void sgemm_unpacked_nt_12x4(
	linalg::perflibs_trans transa, linalg::perflibs_trans transb, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc);

void sgemm_unpacked_tn_5x3(
	linalg::perflibs_trans transa, linalg::perflibs_trans transb, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc);

void sgemm_unpacked_tt_4x12(
	linalg::perflibs_trans transa, linalg::perflibs_trans transb, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc);

// NN implementation with a 12-by-6 main tile and its own remainder handling.
void sgemm_unpacked_nn_12x6(
	linalg::perflibs_trans transa, linalg::perflibs_trans transb, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc);

} // namespace perflibs::gemm

#endif // GEMM_SMALL_GENERIC_AARCH64_HPP
