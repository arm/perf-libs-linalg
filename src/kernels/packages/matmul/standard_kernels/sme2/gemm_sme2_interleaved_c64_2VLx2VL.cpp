/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_complex.hpp"
#include "perflibs_util.hpp"

extern "C" {

void sme2_interleaved_nomerge_fp64_mopa_2VLx2VL(const double*, const double*, double*,
		kernel_inttype k, kernel_inttype m, kernel_inttype n, kernel_inttype ldc, double alpha,
		double beta);


void sme2_interleaved_nomerge_c64_mopa_2VLx2VL(const perflibs::c64 *A, const perflibs::c64 *B,
		perflibs::c64 *C, kernel_inttype k, kernel_inttype m, kernel_inttype n, kernel_inttype ldc,
		perflibs::c64 alpha, perflibs::c64 beta) {

	// Packing kernel will have already multiplied the A matrix by alpha when its imag part is not
	// zero. In this case we can set it to one here.
	double alpha_real = alpha.real();
	if (alpha.imag() != 0.0) {
		alpha_real = 1.0;
	}

	// Complex beta will have been handled in `kernel_exec.hpp`, where it is then set to one.

	sme2_interleaved_nomerge_fp64_mopa_2VLx2VL(
		reinterpret_cast<const double *>(A),
		// B uses pack1r as part of the 1M method as described in the paper: 'Implementing
		// High-Performance Complex Matrix Multiplication Via the 1M method' by Field G. Van Zee.
		// This is the same as the split-complex format with a full panel split factor.
		reinterpret_cast<const double *>(B),
		reinterpret_cast<double *>(C),
		2 * k,
		2 * m,
		n,
		2 * (n == 1 ? m : ldc),
		alpha_real,
		beta.real());
}

}
