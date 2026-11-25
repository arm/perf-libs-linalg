/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNEL_SPEC_HPP
#define PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNEL_SPEC_HPP

#include "framework/linalg_blas_types.hpp"
#include "framework/linalg_util.hpp"

#include <limits>

namespace perflibs::linalg {

// One serial rectangle of the original matrices. The kernel handles all tails,
// applies alpha and beta, and does not read C when beta is zero. M, N and K are positive.
template<typename A, typename B = A, typename C = A, typename Scalar = promote_t<A, B, C>>
using unpacked_matmul_kernel = void(
	perflibs_trans transa, perflibs_trans transb,
	kernel_inttype m, kernel_inttype n, kernel_inttype k,
	Scalar alpha, const A* a, kernel_inttype lda, const B* b, kernel_inttype ldb,
	Scalar beta, C* c, kernel_inttype ldc);

template<typename A, typename B = A, typename C = A>
struct unpacked_matmul_kernel_spec {
	unpacked_matmul_kernel<A, B, C>* kernel {};

	// Preferred output split boundaries, not divisibility requirements.
	kernel_inttype m_unroll = 1, n_unroll = 1;

	// Maximum rectangle dimensions; unbounded unless the kernel benefits from blocking.
	kernel_inttype m_block = std::numeric_limits<kernel_inttype>::max();
	kernel_inttype n_block = std::numeric_limits<kernel_inttype>::max();
	kernel_inttype k_block = std::numeric_limits<kernel_inttype>::max();
};

} // namespace perflibs::linalg

#endif // PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNEL_SPEC_HPP
