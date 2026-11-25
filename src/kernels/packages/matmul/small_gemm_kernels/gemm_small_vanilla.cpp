/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_util.hpp"
#include "framework/linalg_blas_types.hpp"
#include "cgemm_unrolled.hpp"
#include "gemm_small_vanilla.hpp"

using cgemm_body = void(kernel_inttype, kernel_inttype, kernel_inttype,
                        const complex_float*, kernel_inttype, const complex_float*, kernel_inttype,
                        complex_float*, kernel_inttype, complex_float, complex_float);

extern "C" {
cgemm_body cgemm_small_kernel_NN_nmk;
cgemm_body cgemm_small_kernel_TN_nmk;
cgemm_body cgemm_small_kernel_CN_nmk;
cgemm_body cgemm_small_kernel_TT_mnk;
cgemm_body cgemm_small_kernel_TC_mnk;
cgemm_body cgemm_small_kernel_CT_mnk;
cgemm_body cgemm_small_kernel_CC_mnk;
cgemm_body cgemm_small_kernel_NT_nmk;
cgemm_body cgemm_small_kernel_NC_nmk;
}


namespace perflibs::gemm {


namespace {

template<int NR, bool TransA, bool TransB>
void cgemm_rectangle(kernel_inttype m, kernel_inttype n, kernel_inttype k,
                     complex_float alpha, const complex_float* a, kernel_inttype lda,
                     const complex_float* b, kernel_inttype ldb, complex_float beta,
                     complex_float* c, kernel_inttype ldc,
                     cgemm_body* body, decltype(&cgemm_unrolled_NN) remainder) {
	const kernel_inttype mf = m - m % 4, nf = n - n % NR;
	const kernel_inttype mblock = mf != 0 ? mf : m, nblock = nf != 0 ? nf : n;
	const kernel_inttype am = TransA ? lda : 1, bn = TransB ? 1 : ldb;

	if (mblock % 4 == 0 && nblock % NR == 0) {
		body(mblock, nblock, k, a, lda, b, ldb, c, ldc, alpha, beta);
	} else {
		remainder(mblock, nblock, k, alpha, a, lda, b, ldb, beta, c, ldc);
	}
	if (mblock != m) {
		remainder(m-mblock, nblock, k, alpha, a + mblock*am, lda, b, ldb, beta, c + mblock, ldc);
	}
	if (nblock != n) {
		remainder(mblock, n-nblock, k, alpha, a, lda, b + nblock*bn, ldb, beta, c + nblock*ldc, ldc);
	}
	if (nblock != n && mblock != m) {
		remainder(m-mblock, n-nblock, k, alpha, a + mblock*am, lda, b + nblock*bn, ldb,
			beta, c + nblock*ldc + mblock, ldc);
	}
}

} // namespace

void cgemm_unpacked_nn_4x2(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<2, false, false>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_NN_nmk, &cgemm_unrolled_NN);
}

void cgemm_unpacked_nt_4x2(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<2, false, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_NT_nmk, &cgemm_unrolled_NT);
}

void cgemm_unpacked_nc_4x2(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<2, false, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_NC_nmk, &cgemm_unrolled_NC);
}

void cgemm_unpacked_tn_4x2(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<2, true, false>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_TN_nmk, &cgemm_unrolled_TN);
}

void cgemm_unpacked_tt_4x4(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<4, true, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_TT_mnk, &cgemm_unrolled_TT);
}

void cgemm_unpacked_tc_4x4(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<4, true, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_TC_mnk, &cgemm_unrolled_TC);
}

void cgemm_unpacked_cn_4x2(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<2, true, false>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_CN_nmk, &cgemm_unrolled_CN);
}

void cgemm_unpacked_ct_4x4(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<4, true, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_CT_mnk, &cgemm_unrolled_CT);
}

void cgemm_unpacked_cc_4x4(
	linalg::perflibs_trans, linalg::perflibs_trans,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float* a, const kernel_inttype lda,
	const complex_float* b, const kernel_inttype ldb, const complex_float beta,
	complex_float* c, const kernel_inttype ldc) {
	cgemm_rectangle<4, true, true>(
		m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
		&cgemm_small_kernel_CC_mnk, &cgemm_unrolled_CC);
}

} // namespace perflibs::gemm
