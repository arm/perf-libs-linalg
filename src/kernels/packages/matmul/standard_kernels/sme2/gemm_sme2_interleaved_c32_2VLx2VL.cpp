/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_complex.hpp"
#include "perflibs_util.hpp"

extern "C" {

void sme2_interleaved_nomerge_fp32_mopa_2VLx2VL(const float*, const float*, float*,
		kernel_inttype k, kernel_inttype m, kernel_inttype n, kernel_inttype ldc, float alpha,
		float beta);


void sme2_interleaved_nomerge_c32_mopa_2VLx2VL(const perflibs::c32 *A, const perflibs::c32 *B,
		perflibs::c32 *C, kernel_inttype k, kernel_inttype m, kernel_inttype n, kernel_inttype ldc,
		perflibs::c32 alpha, perflibs::c32 beta) {

	// Complex beta will have been handled in `kernel_exec.hpp`, where it is then set to one.

	// Packing kernel will have already multiplied the A matrix by alpha when its imag part is not
	// zero. In this case can set it to one here.
	float alpha_real = alpha.real();
	if (alpha.imag() != 0.0f) {
		alpha_real = 1.0f;
	}

	sme2_interleaved_nomerge_fp32_mopa_2VLx2VL(
		reinterpret_cast<const float *>(A),
		// B uses pack1r as part of the 1M method described in the paper: 'Implementing
		// High-Performance Complex Matrix Multiplication Via the 1M Method' by Field G. Van Zee.
		// This is the same as the split-complex format with a full panel split factor.
		reinterpret_cast<const float *>(B),
		reinterpret_cast<float *>(C),
		2 * k,
		2 * m,
		n,
		2 * (n == 1 ? m : ldc),
		alpha_real,
		beta.real());
}

}
