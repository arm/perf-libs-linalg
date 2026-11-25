/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNELS_HPP
#define PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNELS_HPP

#include "kernel_specs/matmul3_unpacked_kernel_spec.hpp"
#include "kernel_specs/matmul3_kernel_spec.hpp"
#include "gemm_small_generic_aarch64.hpp"
#include "gemm_small_vanilla.hpp"
#include "detect/os.hpp"
#include "spec/problem_context_helpers.hpp"

#include <concepts>

namespace perflibs::linalg {

inline constexpr unpacked_matmul_kernel_spec<float> sgemm_unpacked_nn_12x4_spec {
	&gemm::sgemm_unpacked_nn_12x4, 12, 4, 60, 84, 240 };
inline constexpr unpacked_matmul_kernel_spec<float> sgemm_unpacked_nt_12x4_spec {
	&gemm::sgemm_unpacked_nt_12x4, 12, 4, 60, 84, 240 };
inline constexpr unpacked_matmul_kernel_spec<float> sgemm_unpacked_tn_5x3_spec {
	&gemm::sgemm_unpacked_tn_5x3, 5, 3, 125, 84, 256 };
inline constexpr unpacked_matmul_kernel_spec<float> sgemm_unpacked_tt_4x12_spec {
	&gemm::sgemm_unpacked_tt_4x12, 4, 12, 128, 84, 256 };
inline constexpr unpacked_matmul_kernel_spec<float> sgemm_unpacked_nn_12x6_spec {
	&gemm::sgemm_unpacked_nn_12x6, 12, 6, 60, 84, 240 };

inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_nn_4x2_spec {
	&gemm::cgemm_unpacked_nn_4x2, 4, 2 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_nt_4x2_spec {
	&gemm::cgemm_unpacked_nt_4x2, 4, 2 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_nc_4x2_spec {
	&gemm::cgemm_unpacked_nc_4x2, 4, 2 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_tn_4x2_spec {
	&gemm::cgemm_unpacked_tn_4x2, 4, 2 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_tt_4x4_spec {
	&gemm::cgemm_unpacked_tt_4x4, 4, 4 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_tc_4x4_spec {
	&gemm::cgemm_unpacked_tc_4x4, 4, 4 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_cn_4x2_spec {
	&gemm::cgemm_unpacked_cn_4x2, 4, 2 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_ct_4x4_spec {
	&gemm::cgemm_unpacked_ct_4x4, 4, 4 };
inline constexpr unpacked_matmul_kernel_spec<complex_float> cgemm_unpacked_cc_4x4_spec {
	&gemm::cgemm_unpacked_cc_4x4, 4, 4 };

namespace spec {

template<typename StrategyTag, typename ProblemContext, typename System>
PERFLIBS_LINALG_INLINE
auto get_spec_system(gemm_kernel_tag<gemm_kernel_types::unpacked, StrategyTag>,
                     const ProblemContext& pctx, System)
	requires (std::same_as<compute_precision_t<ProblemContext>, r32>
	          || std::same_as<compute_precision_t<ProblemContext>, c32>) {
	using value_type = compute_precision_t<ProblemContext>;
	using kernel_spec = unpacked_matmul_kernel_spec<value_type>;

	// These assembly implementations use registers unavailable under Arm64EC.
	if constexpr (os::windows_arm64ec) {
		return kernel_spec{};
	} else {
		// set_or_scale handles zero alpha and K. These kernels implement beta=0 as setting C.
		if (pctx.alpha == zero<> || pctx.a.cntg() == 0
		    || (pctx.beta == zero<> && pctx.beta_zero_mode == zero_mode::scale)) return kernel_spec{};

		const auto ta = gemm_transa(pctx);
		const auto tb = gemm_transb(pctx);

		// These kernels read the original matrices directly and require BLAS-compatible layouts.
		if (!is_blas_layout(pctx) || pctx.c.is_conj()) return kernel_spec{};

		if constexpr (std::same_as<value_type, r32>) {
			if (ta == 'N') return tb == 'N' ? sgemm_unpacked_nn_12x4_spec : sgemm_unpacked_nt_12x4_spec;
			return tb == 'N' ? sgemm_unpacked_tn_5x3_spec : sgemm_unpacked_tt_4x12_spec;
		} else {
			// Conjugation without transpose cannot be represented by these kernels.
			if ((ta == 'N' && pctx.a.is_conj()) || (tb == 'N' && pctx.b.is_conj())) return kernel_spec{};
			if (ta == 'N') {
				if (tb == 'N') return cgemm_unpacked_nn_4x2_spec;
				return tb == 'T' ? cgemm_unpacked_nt_4x2_spec : cgemm_unpacked_nc_4x2_spec;
			}
			if (ta == 'T') {
				if (tb == 'N') return cgemm_unpacked_tn_4x2_spec;
				return tb == 'T' ? cgemm_unpacked_tt_4x4_spec : cgemm_unpacked_tc_4x4_spec;
			}
			if (tb == 'N') return cgemm_unpacked_cn_4x2_spec;
			return tb == 'T' ? cgemm_unpacked_ct_4x4_spec : cgemm_unpacked_cc_4x4_spec;
		}
	}
}

} // namespace spec

} // namespace perflibs::linalg

#endif // PERFLIBS_LINALG_MATMUL3_UNPACKED_KERNELS_HPP
