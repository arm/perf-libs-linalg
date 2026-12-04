/*
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_LU_UNBLOCKED_NO_PIVOT_KERNEL_HPP
#define PERFLIBS_LINALG_LU_UNBLOCKED_NO_PIVOT_KERNEL_HPP

#include "framework/linalg_util.hpp"

namespace perflibs::linalg {

/**
 *  A basic implementation of LU factorization without pivoting of the first
 *  columns_to_factor columns (right-looking, so the trailing columns are left
 *  with the Schur complement; stops at the first exactly zero pivot)
 */
template<typename ArchitectureSpec, typename T, typename IntType>
void lu_unblocked_no_pivot_kernel(const kernel_inttype m, const kernel_inttype n,
                                  const kernel_inttype columns_to_factor, T *A,
                                  const kernel_inttype lda, IntType& info) {

	PERFLIBS_ASSERT(m >= 0, " The number of rows in the matrix A must be greater or equal to zero");
	PERFLIBS_ASSERT(n >= 0, " The number of columns in the matrix A must be greater or equal to zero");
	PERFLIBS_ASSERT(columns_to_factor >= 0 && columns_to_factor <= min(m, n),
	             " The number of columns to factor must be in [0, min(m, n)]");
	PERFLIBS_ASSERT(lda >= max(1, m),
	             " The leading dimension the matrix A must be greater than the number of rows");

	for (kernel_inttype k = 0; k < columns_to_factor; k++) {
		kernel_inttype r = k + 1;

		// stop at the first zero pivot, returning a 1-based (Fortran) index
		if (A[k * lda + k] == T(0)) {
			if (info == 0) {
				info = k + 1;
			}
			return;
		}

		// update kth column below the diagonal
		//   A(k+1,k) = A(k+1,k)/A(k,k)
		T recipAkk = T(1) / A[k * lda + k];
		for (kernel_inttype i = r; i < m; i++) {
			A[k * lda + i] = A[k * lda + i] * recipAkk;
		}

		// rank-1 update (GER) of all the columns to the right
		//    A(k+1,k+1) = A(k+1,k+1) - A(k+1,k) A(k,k+1)
		auto y_idx = r * lda + k;
		for (kernel_inttype j = r; j < n; j++) {
			auto Akr = A[y_idx];
			for (kernel_inttype i = r; i < m; i++) {
				A[j * lda + i] = A[j * lda + i] - A[k * lda + i] * Akr;
			}
			y_idx += lda;
		}
	}
}

} // namespace perflibs::linalg

#endif // PERFLIBS_LINALG_LU_UNBLOCKED_NO_PIVOT_KERNEL_HPP
