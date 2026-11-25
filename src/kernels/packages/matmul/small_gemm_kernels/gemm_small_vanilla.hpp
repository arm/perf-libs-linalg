/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef GEMM_SMALL_VANILLA_H
#define GEMM_SMALL_VANILLA_H

#include "perflibs_complex.hpp"
#include "perflibs_util.hpp"
#include "framework/linalg_blas_types.hpp"


namespace perflibs::gemm {

using cgemm_unpacked_kernel = void(
	const linalg::perflibs_trans transa, const linalg::perflibs_trans transb,
	const kernel_inttype m, const kernel_inttype n, const kernel_inttype k,
	const complex_float alpha, const complex_float *const a, const kernel_inttype lda,
	const complex_float *const b, const kernel_inttype ldb, const complex_float beta,
	complex_float *const c, const kernel_inttype ldc);

cgemm_unpacked_kernel cgemm_unpacked_nn_4x2;
cgemm_unpacked_kernel cgemm_unpacked_nt_4x2;
cgemm_unpacked_kernel cgemm_unpacked_nc_4x2;
cgemm_unpacked_kernel cgemm_unpacked_tn_4x2;
cgemm_unpacked_kernel cgemm_unpacked_tt_4x4;
cgemm_unpacked_kernel cgemm_unpacked_tc_4x4;
cgemm_unpacked_kernel cgemm_unpacked_cn_4x2;
cgemm_unpacked_kernel cgemm_unpacked_ct_4x4;
cgemm_unpacked_kernel cgemm_unpacked_cc_4x4;

}

#endif // ifndef GEMM_SMALL_VANILLA_H
