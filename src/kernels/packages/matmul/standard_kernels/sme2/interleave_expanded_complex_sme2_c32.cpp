/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "framework/interleave_expanded_complex_kernels.hpp"
#include "framework/linalg_util.hpp"
#include <arm_sme.h>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace perflibs::linalg {

template<bool Conj, bool ComplexAlpha, typename SrcDataType>
__attribute__((always_inline))
inline void expanded_complex_store_columns(
		float* dst, std::size_t panel_offset, std::size_t src_col, std::uint32_t real_rows_per_panel,
		std::uint32_t fp32_lanes, svfloat32_t even_col_lo, svfloat32_t even_col_hi, svbool_t pg_lo,
		svbool_t pg_hi, SrcDataType alpha) __arm_streaming __arm_inout("za") {

	const svbool_t ptrue = svptrue_b32();
	const svbool_t pfalse = svpfalse_b();
	const svbool_t pimag = svzip1_b32(pfalse, ptrue);

	svfloat32_t odd_col_lo = even_col_lo;
	svfloat32_t odd_col_hi = even_col_hi;

	if constexpr(Conj) {
		// Even col is conjugated when conj is true.
		even_col_lo = svneg_f32_m(even_col_lo, pimag, even_col_lo);
		even_col_hi = svneg_f32_m(even_col_hi, pimag, even_col_hi);
	}

	if constexpr(ComplexAlpha) {
		// Multiply by alpha if alpha.imag != 0.
		const svfloat32_t alpha_pairs = svzip1_f32(svdup_n_f32(alpha.real()), svdup_n_f32(alpha.imag()));
		const svfloat32_t zero = svdup_n_f32(0.0f);
		svfloat32_t scaled_lo = svcmla_f32_m(pg_lo, zero, alpha_pairs, even_col_lo, 0);
		even_col_lo = svcmla_f32_m(pg_lo, scaled_lo, alpha_pairs, even_col_lo, 90);
		svfloat32_t scaled_hi = svcmla_f32_m(pg_hi, zero, alpha_pairs, even_col_hi, 0);
		even_col_hi = svcmla_f32_m(pg_hi, scaled_hi, alpha_pairs, even_col_hi, 90);
	}

	if constexpr (ComplexAlpha || !Conj) {
		// When ComplexAlpha, the even_col will have been scaled.
		// So need to remake odd_col using that scaled version.
		// When !Conj, the odd_col needs to be conjugated to be in expanded_complex format.
		odd_col_lo = svneg_f32_m(even_col_lo, pimag, even_col_lo);
		odd_col_hi = svneg_f32_m(even_col_hi, pimag, even_col_hi);
	}

	// Odd (duplicated) column is pairwise swapped.
	svuint64_t u64_odd_col_lo = svreinterpret_u64_f32(odd_col_lo);
	svuint64_t u64_odd_col_hi = svreinterpret_u64_f32(odd_col_hi);
	odd_col_lo = svreinterpret_f32_u64(svrevw_u64_x(ptrue, u64_odd_col_lo));
	odd_col_hi = svreinterpret_f32_u64(svrevw_u64_x(ptrue, u64_odd_col_hi));

	float* even_col_addr = dst + panel_offset + (2 * src_col * real_rows_per_panel);
	float* odd_col_addr = even_col_addr + real_rows_per_panel;

	// Using predicates at the store instrs here makes it so the 'padded parts' of memory aren't
	// touched.
	svst1_f32(pg_lo, even_col_addr, even_col_lo);
	svst1_f32(pg_hi, even_col_addr + fp32_lanes, even_col_hi);
	svst1_f32(pg_lo, odd_col_addr, odd_col_lo);
	svst1_f32(pg_hi, odd_col_addr + fp32_lanes, odd_col_hi);
}


template<bool Conj, bool ComplexAlpha, typename SrcDataType, typename SrcCntgStepType>
__attribute__((always_inline))
inline void expanded_complex_notrans_columns(std::size_t src_cntg, const SrcDataType *src,
		SrcCntgStepType src_cntg_step, std::size_t first_m, std::size_t remaining_complex,
		float *dst, std::size_t panel_offset, std::uint32_t fp32_lanes,
		std::uint32_t real_rows_per_panel, svbool_t pg_lo, svbool_t pg_hi, SrcDataType alpha)
		__arm_streaming __arm_inout("za") {
	const svfloat32_t zero = svdup_n_f32(0.0f);

	for (std::size_t src_col = 0; src_col < src_cntg; ++src_col) {
		const float* column = reinterpret_cast<const float*>(
				src + first_m + (src_col * src_cntg_step));
		const svfloat32_t col_lo = svld1_f32(pg_lo, column);
		svfloat32_t col_hi = zero;
		if (remaining_complex > fp32_lanes / 2)
			col_hi = svld1_f32(pg_hi, column + fp32_lanes);

		expanded_complex_store_columns<Conj, ComplexAlpha>(dst, panel_offset, src_col,
			real_rows_per_panel, fp32_lanes, col_lo, col_hi, pg_lo, pg_hi, alpha);
	}
}


template<bool Conj, bool ComplexAlpha, typename SrcDataType, typename SrcStrdStepType>
__attribute__((__always_inline__))
inline void expanded_complex_trans_columns(std::size_t src_cntg, const SrcDataType *src,
		SrcStrdStepType src_strd_step, std::size_t first_m, std::size_t remaining_complex,
		float *dst, std::size_t panel_offset, std::uint32_t fp32_lanes,
		std::uint32_t real_rows_per_panel, svbool_t pg_lo, svbool_t pg_hi, SrcDataType alpha)
		__arm_streaming __arm_inout("za") {
	// Each ZA64 element holds one complex value
	const std::uint32_t tile_dim = fp32_lanes / 2;
	const svuint64_t zero_complex = svdup_n_u64(0);
	const svbool_t pg_m_lo = svwhilelt_b64(std::uint64_t{0},
			static_cast<std::uint64_t>(remaining_complex));
	const svbool_t pg_m_hi = svwhilelt_b64(static_cast<std::uint64_t>(tile_dim),
			static_cast<std::uint64_t>(remaining_complex));

	// remaining_complex includes later panels so cap each tile at tile_dim rows.
	const std::size_t tile0_rows = remaining_complex < tile_dim ? remaining_complex : tile_dim;
	// Tile 1's rows start after tile 0's tile_dim rows.
	const std::size_t remaining_tile1 = remaining_complex > tile_dim ?
			remaining_complex - tile_dim : 0;
	const std::size_t tile1_rows = remaining_tile1 < tile_dim ? remaining_tile1 : tile_dim;

	for (std::size_t first_k = 0; first_k < src_cntg; first_k += tile_dim) {
		const std::size_t remaining_k = src_cntg - first_k;
		const std::size_t k_cols_in_block = remaining_k < tile_dim ? remaining_k : tile_dim;
		const svbool_t pg_k = svwhilelt_b64(std::uint64_t{0},
				static_cast<std::uint64_t>(k_cols_in_block));

		// Load along K horizontally into ZA64 tiles.
		for (std::uint32_t tile_row = 0; tile_row < tile0_rows; ++tile_row) {
			// Tile 0 holds values from the panel's first group of rows.
			svld1_hor_za64(0, tile_row, pg_k, src + first_k + (first_m + tile_row) * src_strd_step);
		}
		for (std::uint32_t tile_row = 0; tile_row < tile1_rows; ++tile_row) {
			// Tile 1 holds values from the next group of rows.
			svld1_hor_za64(1, tile_row, pg_k,
				src + first_k + (first_m + tile_dim + tile_row) * src_strd_step);
		}

		// Read slices vertically, preserving each real / imag pair.
		for (std::uint32_t tile_col = 0; tile_col < k_cols_in_block; ++tile_col) {
			const svfloat32_t col_lo = svreinterpret_f32_u64(
					svread_ver_za64_u64_m(zero_complex, pg_m_lo, 0, tile_col));
			const svfloat32_t col_hi = svreinterpret_f32_u64(
					svread_ver_za64_u64_m(zero_complex, pg_m_hi, 1, tile_col));
			expanded_complex_store_columns<Conj, ComplexAlpha>(dst, panel_offset,
				first_k + tile_col, real_rows_per_panel, fp32_lanes, col_lo, col_hi, pg_lo, pg_hi,
				alpha);
		}
	}
}


template<kernel_inttype CntgInterleave, bool Trans, bool Conj, bool ComplexAlpha,
	typename SrcDataType, typename DstDataType, typename SrcCntgStepType, typename SrcStrdStepType>
__arm_new("za")
void interleave_expanded_complex_sme2_c32_impl(std::size_t src_cntg, std::size_t src_strd,
		const SrcDataType *src, SrcCntgStepType src_cntg_step, SrcStrdStepType src_strd_step,
		std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
		SrcDataType alpha) __arm_streaming {

	static_assert(CntgInterleave == 1);
	static_assert(std::is_same_v<SrcDataType, std::complex<float>>);
	static_assert(std::is_same_v<DstDataType, float>);

	if constexpr (Trans) {
		PERFLIBS_ASSERT(src_cntg_step == 1,
				"ZA tile transposed path requires contiguous input along K dimension.");
	} else {
		PERFLIBS_ASSERT(src_strd_step == 1,
				"Non-transposed packing requires contiguous elements along the M dimension.");
	}
	PERFLIBS_ASSERT(dst_cntg / 2 >= src_cntg, "Destination K extent too small.");
	PERFLIBS_ASSERT(src_strd * 2 == dst_strd,
			"Destination M extent must be exactly twice the source extent.");

	const std::uint32_t fp32_lanes = svcntw();
	const std::uint32_t real_rows_per_panel = 2 * fp32_lanes;
	const std::size_t num_panels = (dst_strd / real_rows_per_panel) +
			(dst_strd % real_rows_per_panel != 0);

	PERFLIBS_ASSERT(dst_strd_step >= dst_cntg * real_rows_per_panel,
			"Destination panel stride is too small.");

	for (std::size_t panel = 0; panel < num_panels; ++panel) {
		const std::size_t first_m = panel * fp32_lanes;
		// Add this float offset to dst to get the output panel address.
		const std::size_t panel_offset = panel * dst_strd_step;
		// Number of complex rows remaining in the source.
		const std::size_t remaining_complex = src_strd - first_m;

		const std::size_t remaining_floats = remaining_complex * 2;

		// Getting 2VL worth of elements per iteration, so need two predicates.
		const svbool_t pg_lo = svwhilelt_b32(std::uint64_t{0},
				static_cast<std::uint64_t>(remaining_floats));
		const svbool_t pg_hi = svwhilelt_b32(static_cast<std::uint64_t>(std::size_t{fp32_lanes}),
				static_cast<std::uint64_t>(remaining_floats));

		if constexpr(Trans) {
			expanded_complex_trans_columns<Conj, ComplexAlpha>(src_cntg, src, src_strd_step, first_m,
				remaining_complex, dst, panel_offset, fp32_lanes, real_rows_per_panel, pg_lo,
				pg_hi, alpha);
		}
		else {
			expanded_complex_notrans_columns<Conj, ComplexAlpha>(src_cntg, src, src_cntg_step, first_m,
				remaining_complex, dst, panel_offset, fp32_lanes, real_rows_per_panel, pg_lo,
				pg_hi, alpha);
		}
	}
}


// expanded_complex format maps to the term 'pack1e' from the paper:
// Implementing High-Performance Complex Matrix Multiplication Via the 1M Method by Field G. Van
// Zee.

// Source dimensions and strides are in terms of complex elements.
// Destination dimensions, offsets and strides are in terms of floats.
// Full output panels must be allocated, but padding is not initialised.
template<kernel_inttype CntgInterleave, bool Conj, bool ComplexAlpha, typename SrcDataType,
		typename DstDataType>
void interleave_expanded_complex_sme2_c32(std::size_t src_cntg, std::size_t src_strd,
		const SrcDataType *src, std::size_t src_cntg_step, std::size_t src_strd_step,
		std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
		SrcDataType alpha) {

	if (src_strd_step == 1) {
		interleave_expanded_complex_sme2_c32_impl<CntgInterleave, false, Conj, ComplexAlpha>(
			src_cntg, src_strd, src, src_cntg_step, std::size_t{1},
			dst_cntg, dst_strd, dst, dst_strd_step, alpha);
	}
	else if (src_cntg_step == 1) {
		interleave_expanded_complex_sme2_c32_impl<CntgInterleave, true, Conj, ComplexAlpha>(
			src_cntg, src_strd, src, std::size_t{1}, src_strd_step,
			dst_cntg, dst_strd, dst, dst_strd_step, alpha);
	} else {
		PERFLIBS_ASSERT(false,
			"Expanded complex packing requires contiguous input along either K or M dimensions.");
	}
}


// Explicitly tell the compiler to make a compiled version of
// interleave_expanded_complex_sme2_c32 with CntgInterleave = 1 and required data types.
// Do so for all combinations of Conj and ComplexAlpha
template void interleave_expanded_complex_sme2_c32<1_ki, false, false, std::complex<float>, float>(
		std::size_t, std::size_t, const std::complex<float>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, float*, std::size_t, std::complex<float>);

template void interleave_expanded_complex_sme2_c32<1_ki, true, false, std::complex<float>, float>(
		std::size_t, std::size_t, const std::complex<float>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, float*, std::size_t, std::complex<float>);

template void interleave_expanded_complex_sme2_c32<1_ki, false, true, std::complex<float>, float>(
		std::size_t, std::size_t, const std::complex<float>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, float*, std::size_t, std::complex<float>);

template void interleave_expanded_complex_sme2_c32<1_ki, true, true, std::complex<float>, float>(
		std::size_t, std::size_t, const std::complex<float>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, float*, std::size_t, std::complex<float>);

} // namespace perflibs::linalg
