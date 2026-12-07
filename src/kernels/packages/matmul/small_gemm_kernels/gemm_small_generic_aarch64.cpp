/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_util.hpp"
#include "sgemm_unrolled.hpp"
#include "gemm_small_generic_aarch64.hpp"

#include <arm_neon.h>

using sgemm_body = void(kernel_inttype, const float*, kernel_inttype,
                       const float*, kernel_inttype, float*, kernel_inttype, float, float);

extern "C" {

sgemm_body sgemm_alt_kernel_NN_n4m12k8_bet1;
sgemm_body sgemm_alt_kernel_NN_n4m12k8_bet0;
sgemm_body sgemm_alt_kernel_NN_n4m12k8;

sgemm_body sgemm_alt_kernel_NT_n4m12k8_bet1;
sgemm_body sgemm_alt_kernel_NT_n4m12k8_bet0;
sgemm_body sgemm_alt_kernel_NT_n4m12k8;

sgemm_body sgemm_alt_kernel_TN_n3m5k8_bet1;
sgemm_body sgemm_alt_kernel_TN_n3m5k8_bet0;
sgemm_body sgemm_alt_kernel_TN_n3m5k8;

sgemm_body sgemm_alt_kernel_TT_m4n12k8_bet1;
sgemm_body sgemm_alt_kernel_TT_m4n12k8_bet0;
sgemm_body sgemm_alt_kernel_TT_m4n12k8;
}


namespace perflibs::gemm {
namespace {

// Compute one rectangle. Cache blocking and threading belong to the strategy.
template<int MR, int NR, bool TransA, bool TransB>
void sgemm_rectangle(kernel_inttype m, kernel_inttype n, kernel_inttype k,
                     float alpha, const float* a, kernel_inttype lda,
                     const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc,
                     sgemm_body* body, decltype(&sgemm_unrolled_NN) remainder) {
	const kernel_inttype mf = m - m % MR, nf = n - n % NR, kf = k - k % 8;
	const kernel_inttype am = TransA ? lda : 1, ak = TransA ? 1 : lda;
	const kernel_inttype bn = TransB ? 1 : ldb, bk = TransB ? ldb : 1;

	if (kf != 0) {
		if constexpr (TransA && TransB) {
			for (kernel_inttype i = 0; i < mf; i += MR)
				for (kernel_inttype j = 0; j < nf; j += NR)
					body(kf, a + i*am, lda, b + j*bn, ldb, c + i + j*ldc, ldc, alpha, beta);
		} else {
			for (kernel_inttype j = 0; j < nf; j += NR)
				for (kernel_inttype i = 0; i < mf; i += MR)
					body(kf, a + i*am, lda, b + j*bn, ldb, c + i + j*ldc, ldc, alpha, beta);
		}
	}

	if (mf != 0 && nf != 0 && kf != k)
		remainder(mf, nf, k-kf, alpha, a + kf*ak, lda, b + kf*bk, ldb, kf ? 1.f : beta, c, ldc);

	// Separate aligned M/K work from tails, including in column cleanup.
	auto cleanup = [&](kernel_inttype i, kernel_inttype j, kernel_inttype rows, kernel_inttype cols) {
		const auto* aa = a + i*am;
		const auto* bb = b + j*bn;
		auto* cc = c + i + j*ldc;

		if (kf != 0)
			remainder(rows, cols, kf, alpha, aa, lda, bb, ldb, beta, cc, ldc);
		if (kf != k)
			remainder(rows, cols, k-kf, alpha, aa + kf*ak, lda, bb + kf*bk, ldb, kf ? 1.f : beta, cc, ldc);
	};

	if (mf != m && nf != 0)
		cleanup(mf, 0, m-mf, nf);

	if (nf != n) {
		if (mf != 0) cleanup(0, nf, mf, n-nf);
		if (mf != m) cleanup(mf, nf, m-mf, n-nf);
	}
}

// Load four adjacent K values at a time, then sum the vector lanes
// to produce each output.
template<int Rows, int Cols, bool TransB = false>
inline void transposed_a_dot_tile(kernel_inttype k, const float* a, kernel_inttype lda,
                       const float* b, kernel_inttype ldb, float* c, kernel_inttype ldc,
                       float alpha, float beta) {
	float32x4_t sum[Rows][Cols]{};
	const kernel_inttype k_full = k - k % 4;
	for (kernel_inttype p = 0; p < k_full; p += 4) {
		float32x4_t rhs[Cols];
		for (int j = 0; j < Cols; ++j) {
			if constexpr (TransB)
				rhs[j] = float32x4_t{b[p * ldb + j], b[(p + 1) * ldb + j],
				          b[(p + 2) * ldb + j], b[(p + 3) * ldb + j]};
			else
				rhs[j] = vld1q_f32(b + j * ldb + p);
		}
		for (int i = 0; i < Rows; ++i) {
			const auto lhs = vld1q_f32(a + i * lda + p);
			for (int j = 0; j < Cols; ++j)
				sum[i][j] = vfmaq_f32(sum[i][j], lhs, rhs[j]);
		}
	}

	// Unroll these loops so each accumulator has a constant index and
	// can stay in a vector register instead of spilling to the stack.
	#pragma GCC unroll 4
	for (int j = 0; j < Cols; ++j) {
		#pragma GCC unroll 4
		for (int i = 0; i < Rows; ++i) {
			float dot = vaddvq_f32(sum[i][j]);
			for (kernel_inttype p = k_full; p < k; ++p)
				dot += a[i * lda + p] * b[TransB ? p * ldb + j : j * ldb + p];
			auto& out = c[j * ldc + i];
			out = beta == 0.f ? alpha * dot : alpha * dot + beta * out;
		}
	}
}

template<int Cols, bool TransB = false>
void transposed_a_dot_columns(kernel_inttype m, kernel_inttype k, const float* a, kernel_inttype lda,
                   const float* b, kernel_inttype ldb, float* c, kernel_inttype ldc,
                   float alpha, float beta) {
	const kernel_inttype m_full = m - m % 4;
	for (kernel_inttype i = 0; i < m_full; i += 4)
		transposed_a_dot_tile<4, Cols, TransB>(k, a + i * lda, lda, b, ldb, c + i, ldc, alpha, beta);
	for (kernel_inttype i = m_full; i < m; ++i)
		transposed_a_dot_tile<1, Cols, TransB>(k, a + i * lda, lda, b, ldb, c + i, ldc, alpha, beta);
}

} // namespace

void sgemm_unpacked_nn_12x4(
	linalg::perflibs_trans, linalg::perflibs_trans, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc) {
	auto body = beta == 0.f ? &sgemm_alt_kernel_NN_n4m12k8_bet0
	          : beta == 1.f ? &sgemm_alt_kernel_NN_n4m12k8_bet1 : &sgemm_alt_kernel_NN_n4m12k8;

	sgemm_rectangle<12, 4, false, false>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, body, &sgemm_unrolled_NN);
}

void sgemm_unpacked_nt_12x4(
	linalg::perflibs_trans, linalg::perflibs_trans, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc) {
	auto body = beta == 0.f ? &sgemm_alt_kernel_NT_n4m12k8_bet0
	          : beta == 1.f ? &sgemm_alt_kernel_NT_n4m12k8_bet1 : &sgemm_alt_kernel_NT_n4m12k8;

	sgemm_rectangle<12, 4, false, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, body, &sgemm_unrolled_NT);
}

void sgemm_unpacked_tn_5x3(
	linalg::perflibs_trans, linalg::perflibs_trans, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc) {
	auto body = beta == 0.f ? &sgemm_alt_kernel_TN_n3m5k8_bet0
	          : beta == 1.f ? &sgemm_alt_kernel_TN_n3m5k8_bet1 : &sgemm_alt_kernel_TN_n3m5k8;

	const kernel_inttype rectangle_rows = k < 4 ? m : m - m % 5;
	const kernel_inttype rectangle_cols = k < 4 ? n : n - n % 3;

	sgemm_rectangle<5, 3, true, false>(
		rectangle_rows, rectangle_cols, k, alpha, a, lda, b, ldb, beta, c, ldc,
		body, &sgemm_unrolled_TN);

	// Remaining rows in full column tiles.
	if (rectangle_rows != m)
		for (kernel_inttype j = 0; j < rectangle_cols; j += 3)
			transposed_a_dot_columns<3>(m - rectangle_rows, k, a + rectangle_rows * lda, lda, b + j * ldb, ldb,
			                  c + rectangle_rows + j * ldc, ldc, alpha, beta);

	// Remaining columns across all rows.
	if (rectangle_cols != n) {
		const auto* tail_b = b + rectangle_cols * ldb;
		auto* tail_c = c + rectangle_cols * ldc;
		if (n - rectangle_cols == 1)
			transposed_a_dot_columns<1>(m, k, a, lda, tail_b, ldb, tail_c, ldc, alpha, beta);
		else
			transposed_a_dot_columns<2>(m, k, a, lda, tail_b, ldb, tail_c, ldc, alpha, beta);
	}
}

void sgemm_unpacked_tt_4x12(
	linalg::perflibs_trans, linalg::perflibs_trans, kernel_inttype m, kernel_inttype n, kernel_inttype k,
	float alpha, const float* a, kernel_inttype lda,
	const float* b, kernel_inttype ldb, float beta, float* c, kernel_inttype ldc) {
	auto body = beta == 0.f ? &sgemm_alt_kernel_TT_m4n12k8_bet0
	          : beta == 1.f ? &sgemm_alt_kernel_TT_m4n12k8_bet1 : &sgemm_alt_kernel_TT_m4n12k8;

	const kernel_inttype cols = k < 4 ? n : n - n % 4;
	sgemm_rectangle<4, 12, true, true>(
		m, cols, k, alpha, a, lda, b, ldb, beta, c, ldc, body, &sgemm_unrolled_TT);

	switch (n - cols) {
	case 1:
		transposed_a_dot_columns<1, true>(m, k, a, lda, b + cols, ldb, c + cols * ldc, ldc, alpha, beta);
		break;
	case 2:
		transposed_a_dot_columns<2, true>(m, k, a, lda, b + cols, ldb, c + cols * ldc, ldc, alpha, beta);
		break;
	case 3:
		transposed_a_dot_columns<3, true>(m, k, a, lda, b + cols, ldb, c + cols * ldc, ldc, alpha, beta);
		break;
	}
}

} // namespace perflibs::gemm
