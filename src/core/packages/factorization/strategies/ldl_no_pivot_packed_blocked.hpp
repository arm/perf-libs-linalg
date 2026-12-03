/*
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LDL_NO_PIVOT_PACKED_BLOCKED_HPP
#define PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LDL_NO_PIVOT_PACKED_BLOCKED_HPP

#include "framework/compute.hpp"
#include "spec/problem_context.hpp"

#include "packages/factorization/fwd.hpp"
#include "packages/factorization/problem_context_bases.hpp"
#include "packages/factorization/strategies/ldl_no_pivot_packed_unblocked.hpp"
#include "packages/matmul/problem_context_bases.hpp"
#include "packages/matmul/fwd.hpp"
#include "packages/matmul/strategies/matmul3_vector_scalar.hpp"

#include "matrix/matrix.hpp"
#include "matrix/adaptors.hpp"
#include "matrix/operations.hpp"

#include "pod_vector.hpp"

#include <string_view>

namespace perflibs::linalg::factorization {

/*
 * Blocked partial LDL^T factorization without pivoting, lower packed storage.
 *
 * For each panel of panel_width columns:
 *   1. copy the lower trapezoid of the panel into a dense buffer panel_ld
 *   2. factor the panel recursively, keeping panel_ld = L*D (unscaled) and panel_l = L
 *   3. update the trailing columns block by block: copy the lower trapezoid of block_width
 *      columns into a dense buffer, subtract panel_ld * panel_l^T from it, copy it back
 *   4. store the panel columns in the requested output format
 */
class ldl_no_pivot_packed_blocked {

	template<typename DataType, typename ArchitectureSpec>
	using ldl_packed_pctx_t = spec::problem_context<ldl_factorization_no_pivot<packed_matrix_base<DataType>>, ArchitectureSpec>;

	// c = c - a * b^T on the lower trapezoid of c, for c with at least as many rows as columns
	template<typename MatrixType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	static void lower_update(const MatrixType& c, const MatrixType& a, const MatrixType& b,
	                         const ArchitectureSpec& architecture_spec) {
		using T = typename MatrixType::value_type;
		const kernel_inttype rows    = c.cntg();
		const kernel_inttype columns = c.strd();
		const kernel_inttype inner   = a.strd();

		const auto b_op = to_const(b.transpose());

		auto diagonal_pctx = spec::problem_context{
			matmul::matmul3{
				to_const(a.sub_matrix(0, columns, 0, inner).transpose()),
				b_op,
				triangular_matrix{ PERFLIBS_LOWER, PERFLIBS_NOUNIT, c.sub_matrix(0, columns, 0, columns).get_matrix_base() },
				T(-1), one<T> },
			architecture_spec
		};
		matmul::compute(diagonal_pctx);

		if (rows > columns) {
			auto below_pctx = spec::problem_context{
				matmul::matmul3{
					to_const(a.sub_matrix(columns, rows - columns, 0, inner).transpose()),
					b_op,
					c.sub_matrix(columns, rows - columns, 0, columns),
					T(-1), one<T> },
				architecture_spec
			};
			matmul::compute(below_pctx);
		}
	}

	// y = alpha * x + beta * y for columns x and y, with the axpby kernels of matmul3_vector_scalar
	template<typename MatrixType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	static void column_axpby(const MatrixType& y, const MatrixType& x,
	                         typename MatrixType::value_type alpha, typename MatrixType::value_type beta,
	                         const ArchitectureSpec& architecture_spec) {
		using T = typename MatrixType::value_type;
		auto pctx = spec::problem_context{
			matmul::matmul3{
				to_const(x.transpose()),
				general_matrix{ matrix_base{ &one<T>, kernel_inttype{ 1 }, kernel_inttype{ 1 }, kernel_inttype{ 0 }, kernel_inttype{ 0 } } },
				y,
				alpha, beta,
				zero_mode::set
			},
			architecture_spec
		};
		// without a spec, the call would match the overload that returns false and update nothing
		static_assert(spec::has_get_spec<spec::strategy_tag<matmul::matmul3_vector_scalar>, decltype(pctx)>);
		matmul::matmul3_vector_scalar{}(pctx);
	}

	// factor columns [first, last) of the dense panel: panel_ld keeps L*D, panel_l gets L
	template<typename MatrixType, typename ArchitectureSpec>
	static void factor_panel(const MatrixType& panel_ld, const MatrixType& panel_l,
	                         kernel_inttype first, kernel_inttype last, kernel_inttype base_width,
	                         const ArchitectureSpec& architecture_spec) {
		using T = typename MatrixType::value_type;
		const kernel_inttype panel_rows = panel_ld.cntg();

		if (last - first <= base_width) {
			for (kernel_inttype p = first; p < last; p++) {
				const kernel_inttype below = panel_rows - p - 1;
				if (below == 0) break;   // last row of the matrix: nothing below the diagonal
				const T d    = panel_ld(p, p);
				const T rcpd = (d == T(0)) ? T(0) : T(1) / d;   // a zero pivot updates nothing
				// L(p+1:, p) = A(p+1:, p) / d
				column_axpby(panel_l.sub_matrix(p + 1, below, p, 1), panel_ld.sub_matrix(p + 1, below, p, 1),
				             rcpd, zero<T>, architecture_spec);
				// A(j:, j) -= A(j:, p) * L(j, p) for the other panel columns
				for (kernel_inttype j = p + 1; j < last; j++) {
					column_axpby(panel_ld.sub_matrix(j, panel_rows - j, j, 1), panel_ld.sub_matrix(j, panel_rows - j, p, 1),
					             -panel_l(j, p), one<T>, architecture_spec);
				}
			}
			return;
		}
		const kernel_inttype mid = first + (last - first) / 2;
		factor_panel(panel_ld, panel_l, first, mid, base_width, architecture_spec);
		lower_update(panel_ld.sub_matrix(mid, panel_rows - mid, mid, last - mid),
		             panel_ld.sub_matrix(mid, panel_rows - mid, first, mid - first),
		             panel_l.sub_matrix(mid, last - mid, first, mid - first),
		             architecture_spec);
		factor_panel(panel_ld, panel_l, mid, last, base_width, architecture_spec);
	}

public:
	static constexpr std::string_view name() { return "ldl_no_pivot_packed_blocked"; }

	template<typename DataType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	bool operator()(const ldl_packed_pctx_t<DataType, ArchitectureSpec>& pctx) const {
		if (!can_compute(pctx)) return false;

		using T = DataType;
		const kernel_inttype n                 = pctx.a.cntg();
		const kernel_inttype columns_to_factor = pctx.columns_to_factor;
		const bool inverse_diagonal            = pctx.output_format == ldl_output_format::inverse_diagonal;
		const auto a                           = triangular_matrix{ PERFLIBS_LOWER, PERFLIBS_NOUNIT, pctx.a };

		const auto spec = get_spec(spec::strategy_tag<ldl_factorization_no_pivot_generic>{}, pctx);
		const kernel_inttype panel_width = min(spec.panel_width, columns_to_factor);
		const kernel_inttype block_width = min(spec.block_width, n);

		pod_vector<T> panel_ld_buffer(static_cast<std::size_t>(n) * panel_width);
		pod_vector<T> panel_l_buffer(static_cast<std::size_t>(n) * panel_width);
		pod_vector<T> trailing_buffer(static_cast<std::size_t>(n) * block_width);

		for (kernel_inttype k0 = 0; k0 < columns_to_factor; k0 += panel_width) {
			const kernel_inttype panel_columns = min(panel_width, columns_to_factor - k0);
			const kernel_inttype panel_rows    = n - k0;

			const auto panel_ld = general_matrix{ matrix_base{ panel_ld_buffer.data(), panel_rows, panel_columns, kernel_inttype{ 1 }, panel_rows } };
			const auto panel_l  = general_matrix{ matrix_base{ panel_l_buffer.data(), panel_rows, panel_columns, kernel_inttype{ 1 }, panel_rows } };
			auto packed_panel   = a.sub_matrix(k0, panel_rows, k0, panel_columns);

			// 1. copy the panel
			auto dense_panel = triangular_matrix{ PERFLIBS_LOWER, PERFLIBS_NOUNIT, panel_ld.get_matrix_base() };
			copy(packed_panel, dense_panel);

			// 2. factor the panel
			factor_panel(panel_ld, panel_l, kernel_inttype{ 0 }, panel_columns, spec.base_width, pctx.architecture_spec);

			// 3. update the trailing columns
			for (kernel_inttype j0 = k0 + panel_columns; j0 < n; j0 += block_width) {
				const kernel_inttype block_columns = min(block_width, n - j0);
				const kernel_inttype block_rows    = n - j0;
				const kernel_inttype panel_row     = j0 - k0;   // first row of the block in the panel

				const auto trailing_block = general_matrix{ matrix_base{ trailing_buffer.data(), block_rows, block_columns, kernel_inttype{ 1 }, block_rows } };
				auto dense_block          = triangular_matrix{ PERFLIBS_LOWER, PERFLIBS_NOUNIT, trailing_block.get_matrix_base() };
				auto packed_block         = a.sub_matrix(j0, block_rows, j0, block_columns);

				copy(packed_block, dense_block);
				lower_update(trailing_block,
				             panel_ld.sub_matrix(panel_row, block_rows, 0, panel_columns),
				             panel_l.sub_matrix(panel_row, block_columns, 0, panel_columns),
				             pctx.architecture_spec);
				copy(dense_block, packed_block);
			}

			// 4. store the panel: 1/D on the diagonal and L*D below, or D and L
			for (kernel_inttype p = 0; p < panel_columns; p++) {
				const T d = panel_ld(p, p);
				if (inverse_diagonal) {
					panel_ld(p, p, write) = (d == T(0)) ? T(0) : T(1) / d;
				}
				else {
					panel_l(p, p, write) = d;
				}
			}
			auto factored_panel = triangular_matrix{ PERFLIBS_LOWER, PERFLIBS_NOUNIT,
			                                         (inverse_diagonal ? panel_ld : panel_l).get_matrix_base() };
			copy(factored_panel, packed_panel);
		}
		return true;
	}

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool operator()(const ProblemContext&) const { return false; }

	template<typename DataType, typename ArchitectureSpec>
	PERFLIBS_LINALG_INLINE
	bool can_compute(const ldl_packed_pctx_t<DataType, ArchitectureSpec>& pctx) const {
		// the panel and block views assume a whole matrix in lower column-packed storage
		return is_lower_column_packed(pctx.a);
	}

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool can_compute(const ProblemContext&) const { return false; }
}; // class ldl_no_pivot_packed_blocked
} // namespace perflibs::linalg::factorization

#endif // PERFLIBS_LINALG_FACTORIZATION_STRATEGIES_LDL_NO_PIVOT_PACKED_BLOCKED_HPP
