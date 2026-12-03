/*
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LU_NO_PIVOT_RECURSIVE_HPP
#define PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LU_NO_PIVOT_RECURSIVE_HPP

#include "framework/compute.hpp"
#include "spec/problem_context.hpp"

#include "packages/factorization/fwd.hpp"
#include "matrix/adaptors.hpp"

#include "perflibs_util.hpp"

#include <span>
#include <string_view>

namespace perflibs::linalg::factorization {

/*
 * Recursive LU factorization without pivoting of the first k = columns_to_factor columns.
 *
 *	[ A11 A12 ]   1. factor the first k1 columns [A11; A21] (recursively)
 *	[ A21 A22 ]   2. A12 = L11^-1 A12 and A22 = A22 - L21 A12 (lu_panel_update with no pivots)
 *	              3. factor the remaining k - k1 columns of A22 (recursively)
 * Partial factorization (k < n): k1 = k, so the trailing columns get the Schur complement in one
 * update and step 3 has nothing left to do. Full factorization (k = n): k1 = k/2.
 * A zero pivot in step 1 at column s limits step 2 to the s - 1 factored columns and skips step 3.
 */
class lu_no_pivot_recursive {

	template<typename ADataType, typename IntType, typename ArchitectureSpec>
	using lu_no_pivot_pctx_t = spec::problem_context<
		lu_factorization_no_pivot<general_matrix<matrix_base<ADataType>>, IntType>,
		ArchitectureSpec
	>;

public:
	static constexpr std::string_view name() { return "lu_no_pivot_recursive"; }

	template<typename ADataType, typename IntType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	bool operator()(const lu_no_pivot_pctx_t<ADataType, IntType, ArchitectureSpec>& pctx) const {
		if (!can_compute(pctx)) return false;

		auto a                  = pctx.a;
		const kernel_inttype m  = a.cntg();
		const kernel_inttype n  = a.strd();
		const kernel_inttype k  = pctx.columns_to_factor;
		const kernel_inttype k1 = k < n ? k : k / 2;
		const std::span<IntType> no_pivot{};

		// 1. factor the first k1 columns
		auto left      = get_strd_panel(a, 0, k1);
		IntType iinfo  = 0;
		auto left_pctx = spec::problem_context{
			lu_factorization_no_pivot{ left, k1, iinfo },
			pctx.architecture_spec
		};
		compute(left_pctx);

		// 2. update the columns to the right with the factored columns
		const kernel_inttype factored = iinfo > 0 ? kernel_inttype(iinfo - 1) : k1;
		if (factored > 0) {
			auto factored_panel = get_strd_panel(a, 0, factored);
			auto right          = get_strd_panel(a, k1, n - k1);
			auto update_pctx    = spec::problem_context{
				lu_panel_update{ factored_panel, right, no_pivot },
				pctx.architecture_spec
			};
			compute(update_pctx);
		}

		if (iinfo > 0) {
			if (pctx.info == 0) {
				pctx.info = iinfo;
			}
			return true;
		}

		// 3. factor the remaining k - k1 columns of the trailing matrix
		if (k > k1) {
			auto trailing      = a.sub_matrix(k1, m - k1, k1, n - k1);
			IntType tinfo      = 0;
			auto trailing_pctx = spec::problem_context{
				lu_factorization_no_pivot{ trailing, kernel_inttype(k - k1), tinfo },
				pctx.architecture_spec
			};
			compute(trailing_pctx);
			if (pctx.info == 0 && tinfo > 0) {
				pctx.info = tinfo + k1;
			}
		}
		return true;
	}

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool operator()(const ProblemContext&) const { return false; }

	template<typename ADataType, typename IntType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	bool can_compute(const lu_no_pivot_pctx_t<ADataType, IntType, ArchitectureSpec>& pctx) const {
		// the leaves need column-major storage, and there must be something to split: a partial
		// factorization (k < n) of at least one column, or a full one with at least two columns
		const kernel_inttype k = pctx.columns_to_factor;
		return pctx.a.cntg_step() == 1 && (k >= 2 || (k == 1 && pctx.a.strd() > 1));
	}

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool can_compute(const ProblemContext&) const { return false; }
}; // class lu_no_pivot_recursive
} // namespace perflibs::linalg::factorization

#endif // PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LU_NO_PIVOT_RECURSIVE_HPP
