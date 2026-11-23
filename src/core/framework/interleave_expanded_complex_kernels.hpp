/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP
#define PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP

#include "framework/linalg_util.hpp"

#include <cstddef>

namespace perflibs::linalg {

template<kernel_inttype CntgInterleave, bool Conj, bool ComplexAlpha, typename SrcDataType,
    typename DstDataType>
void interleave_expanded_complex_sme2_c32(std::size_t src_cntg, std::size_t src_strd,
	const SrcDataType *src, std::size_t src_cntg_step, std::size_t src_strd_step,
	std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
	SrcDataType alpha);

template<bool Conj>
PERFLIBS_LINALG_INLINE
void interleave_expanded_complex_sme2_c32_adapter(std::size_t src_cntg, std::size_t src_strd,
	const c32 *src, std::size_t src_cntg_step, std::size_t src_strd_step, std::size_t dst_cntg,
	std::size_t dst_strd, c32 *dst, std::size_t dst_strd_step, kernel_inttype, kernel_inttype) {
	// The view uses complex elements, but the expanded_complex kernel writes a real matrix with
	// twice as many elements in the cntg and strd dimensions. Convert the dst_strd_step (panel
	// stride) from complex elements to real elements too.
	interleave_expanded_complex_sme2_c32<1_ki, Conj, false>(src_cntg, src_strd, src, src_cntg_step,
		src_strd_step, 2 * dst_cntg, 2 * dst_strd, reinterpret_cast<r32*>(dst), 2 * dst_strd_step,
		c32{1.0f, 0.0f});
}

// Need this second adapter as adding an alpha argument in the adapter above would require changing
// the function signature for all interleave kernels.
template<bool Conj>
PERFLIBS_LINALG_INLINE
void scaled_interleave_expanded_complex_sme2_c32_adapter(std::size_t src_cntg,
	std::size_t src_strd, const c32 *src, std::size_t src_cntg_step, std::size_t src_strd_step,
	std::size_t dst_cntg, std::size_t dst_strd, c32 *dst, std::size_t dst_strd_step,
	kernel_inttype, kernel_inttype, c32 alpha) {
	// Pass in alpha from the adapter call.
	interleave_expanded_complex_sme2_c32<1_ki, Conj, true>(src_cntg, src_strd, src, src_cntg_step,
		src_strd_step, 2 * dst_cntg, 2 * dst_strd, reinterpret_cast<r32*>(dst), 2 * dst_strd_step,
		alpha);
}

template<kernel_inttype CntgInterleave, bool Conj, bool ComplexAlpha, typename SrcDataType,
	typename DstDataType>
void interleave_expanded_complex_sme2_c64(std::size_t src_cntg, std::size_t src_strd,
	const SrcDataType *src, std::size_t src_cntg_step, std::size_t src_strd_step,
	std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
	SrcDataType alpha);

template<bool Conj>
PERFLIBS_LINALG_INLINE
void interleave_expanded_complex_sme2_c64_adapter(std::size_t src_cntg, std::size_t src_strd,
	const c64 *src, std::size_t src_cntg_step, std::size_t src_strd_step, std::size_t dst_cntg,
	std::size_t dst_strd, c64 *dst, std::size_t dst_strd_step, kernel_inttype, kernel_inttype) {
	// Convert destination dimensions and panel stride from complex to real elements.
	interleave_expanded_complex_sme2_c64<1_ki, Conj, false>(src_cntg, src_strd, src, src_cntg_step,
		src_strd_step, 2 * dst_cntg, 2 * dst_strd, reinterpret_cast<r64*>(dst), 2 * dst_strd_step,
		c64{1.0, 0.0});
}

// Second adapter to allow for complex alpha to be passed in without needing to change the function signature
// for all interleave kernels.
template<bool Conj>
PERFLIBS_LINALG_INLINE
void scaled_interleave_expanded_complex_sme2_c64_adapter(std::size_t src_cntg,
	std::size_t src_strd, const c64 *src, std::size_t src_cntg_step, std::size_t src_strd_step,
	std::size_t dst_cntg, std::size_t dst_strd, c64 *dst, std::size_t dst_strd_step,
	kernel_inttype, kernel_inttype, c64 alpha) {
	// Pass in alpha from the adapter call.
	interleave_expanded_complex_sme2_c64<1_ki, Conj, true>(src_cntg, src_strd, src, src_cntg_step,
		src_strd_step, 2 * dst_cntg, 2 * dst_strd, reinterpret_cast<r64*>(dst), 2 * dst_strd_step,
		alpha);
}


} // namespace perflibs::linalg

#endif //PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP
