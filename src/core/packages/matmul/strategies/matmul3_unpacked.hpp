/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_MATMUL_STRATEGIES_MATMUL3_UNPACKED_HPP
#define PERFLIBS_LINALG_MATMUL_STRATEGIES_MATMUL3_UNPACKED_HPP

#include "spec/strategy_tag.hpp"
#include "spec/problem_context_helpers.hpp"
#include "framework/2d_split.hpp"
#include "operators/parallelize_2d.hpp"
#include "operators/residents.hpp"
#include "kernel_specs/matmul3_unpacked_kernel_spec.hpp"

#include <string_view>

namespace perflibs::linalg::matmul {

class matmul3_unpacked {
public:
	static constexpr std::string_view name() { return "matmul3_unpacked"; }

	template<typename ProblemContext>
	requires spec::has_get_spec<spec::strategy_tag<matmul3_unpacked>, ProblemContext>
	PERFLIBS_LINALG_INLINE
	bool operator()(const ProblemContext& pctx) const {
		const auto spec = get_spec(spec::strategy_tag<matmul3_unpacked>{}, pctx);
		const auto& kernel = spec.kernel_spec;

		if (!kernel.kernel) return false;
		if (empty(pctx.c)) return true;

		const auto transa = c_to_trans(spec::gemm_transa(pctx));
		const auto transb = c_to_trans(spec::gemm_transb(pctx));
		const auto lda = spec::gemm_lda(pctx);
		const auto ldb = spec::gemm_ldb(pctx);
		const auto ldc = pctx.c.strd_step();

		auto execute = [kernel, transa, transb, lda, ldb, ldc](
			const auto& a, const auto& b, const auto& c, compute_position pos, auto alpha, auto beta) {
			if (pos.cntg != 0) beta = one<decltype(beta)>;

			kernel.kernel(transa, transb, c.cntg(), c.strd(), a.cntg(),
				alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
		};

		if (spec.max_threads == 1
		    && pctx.a.strd() <= kernel.m_block
		    && pctx.b.strd() <= kernel.n_block
		    && pctx.a.cntg() <= kernel.k_block) {
			execute(pctx.a, pctx.b, pctx.c, compute_position{}, pctx.alpha, pctx.beta);
			return true;
		}

		const auto [mt, nt] = split_2d(spec.max_threads, pctx.a.strd(), pctx.b.strd());
		const auto [m_split, n_split] = make_parallel_2d_split(
			mt, pctx.a.strd(), kernel.m_unroll, nt, pctx.b.strd(), kernel.n_unroll);

		auto driver =
			parallelize_2d { std::true_type{}, std::false_type{}, m_split, n_split,
			resident       { b_matrix, kernel.k_block, kernel.n_block, false,
			resident       { a_matrix, kernel.k_block, kernel.m_block, false, execute } } };

		driver(pctx.a, pctx.b, pctx.c, compute_position{}, pctx.alpha, pctx.beta);

		return true;
	}

	template<typename ProblemContext>
	requires spec::has_get_spec<spec::strategy_tag<matmul3_unpacked>, ProblemContext>
	PERFLIBS_LINALG_INLINE
	bool can_compute(const ProblemContext& pctx) const {
		const auto spec = get_spec(spec::strategy_tag<matmul3_unpacked>{}, pctx);
		return spec.kernel_spec.kernel != nullptr;
	}

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool operator()(const ProblemContext&) const { return false; }

	template<typename ProblemContext>
	PERFLIBS_LINALG_INLINE
	constexpr bool can_compute(const ProblemContext&) const { return false; }
};

} // namespace perflibs::linalg::matmul

#endif // PERFLIBS_LINALG_MATMUL_STRATEGIES_MATMUL3_UNPACKED_HPP
