/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP
#define PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP

#include "framework/linalg_util.hpp"

#include <cstddef>

namespace perflibs::linalg {

template<kernel_inttype CntgInterleave, typename SrcDataType, typename DstDataType>
void interleave_expanded_complex_sme2_c32(std::size_t src_cntg, std::size_t src_strd,
	const SrcDataType *src, std::size_t src_cntg_step, std::size_t src_strd_step,
	std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step);

} // namespace perflibs::linalg

#endif //PERFLIBS_LINALG_FRAMEWORK_INTERLEAVE_EXPANDED_COMPLEX_KERNELS_HPP
