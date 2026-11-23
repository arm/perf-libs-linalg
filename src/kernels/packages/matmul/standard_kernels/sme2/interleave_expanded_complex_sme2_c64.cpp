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
		double* dst, std::size_t panel_offset, std::size_t src_col, std::uint32_t real_rows_per_panel,
		std::uint32_t fp64_lanes, svfloat64_t even_col_lo, svfloat64_t even_col_hi, svbool_t pg_lo,
		svbool_t pg_hi, SrcDataType alpha) __arm_streaming __arm_inout("za") {

	const svbool_t ptrue = svptrue_b64();
	const svbool_t pfalse = svpfalse_b();
	const svbool_t pimag = svzip1_b64(pfalse, ptrue);

	svfloat64_t odd_col_lo = even_col_lo;
	svfloat64_t odd_col_hi = even_col_hi;

	if constexpr(Conj) {
		// Even col is conjugated when conj is true.
		even_col_lo = svneg_f64_m(even_col_lo, pimag, even_col_lo);
		even_col_hi = svneg_f64_m(even_col_hi, pimag, even_col_hi);
	}

	if constexpr(ComplexAlpha) {
		// Multiply by alpha if alpha.imag != 0.
		const svfloat64_t alpha_pairs = svzip1_f64(svdup_n_f64(alpha.real()),
				svdup_n_f64(alpha.imag()));
		const svfloat64_t zero = svdup_n_f64(0.0f);
		svfloat64_t scaled_lo = svcmla_f64_m(pg_lo, zero, alpha_pairs, even_col_lo, 0);
		even_col_lo = svcmla_f64_m(pg_lo, scaled_lo, alpha_pairs, even_col_lo, 90);
		svfloat64_t scaled_hi = svcmla_f64_m(pg_hi, zero, alpha_pairs, even_col_hi, 0);
		even_col_hi = svcmla_f64_m(pg_hi, scaled_hi, alpha_pairs, even_col_hi, 90);
	}

	if constexpr (ComplexAlpha || !Conj) {
		// When ComplexAlpha, the even_col will have been scaled.
		// So need to remake odd_col using that scaled version.
		// When !Conj, the odd_col needs to be conjugated to be in expanded_complex format.
		// When ComplexAlpha && Conj, this path is also taken. But even_col is already conjugated,
		// so this will make a non-conjugated odd_col overall, as required.
		odd_col_lo = svneg_f64_m(even_col_lo, pimag, even_col_lo);
		odd_col_hi = svneg_f64_m(even_col_hi, pimag, even_col_hi);
	}

	// Odd (duplicated) column is pairwise swapped.
	// Indices: [1, 0, 3, 2, ...]
	const svuint64_t swap_pairs = sveor_n_u64_x(ptrue, svindex_u64(0, 1), 1);
	// Elements from those indices in odd_col vector.
	odd_col_lo = svtbl_f64(odd_col_lo, swap_pairs);
	odd_col_hi = svtbl_f64(odd_col_hi, swap_pairs);

	double* even_col_addr = dst + panel_offset + (2 * src_col * real_rows_per_panel);
	double* odd_col_addr = even_col_addr + real_rows_per_panel;

	// Using predicates at the store instrs here makes it so the 'padded parts' of memory aren't
	// touched.
	svst1_f64(pg_lo, even_col_addr, even_col_lo);
	svst1_f64(pg_hi, even_col_addr + fp64_lanes, even_col_hi);
	svst1_f64(pg_lo, odd_col_addr, odd_col_lo);
	svst1_f64(pg_hi, odd_col_addr + fp64_lanes, odd_col_hi);
}


template<bool Conj, bool ComplexAlpha, typename SrcDataType, typename SrcCntgStepType>
__attribute__((always_inline))
inline void expanded_complex_notrans_columns(std::size_t src_cntg, const SrcDataType *src,
		SrcCntgStepType src_cntg_step, std::size_t first_m, std::size_t remaining_complex,
		double* dst, std::size_t panel_offset, std::uint32_t fp64_lanes,
		std::uint32_t real_rows_per_panel, svbool_t pg_lo, svbool_t pg_hi, SrcDataType alpha)
		__arm_streaming __arm_inout("za") {
	const svfloat64_t zero = svdup_n_f64(0.0f);

	for (std::size_t src_col = 0; src_col < src_cntg; ++src_col) {
		const double* column = reinterpret_cast<const double*>(
				src + first_m + (src_col * src_cntg_step));
		const svfloat64_t col_lo = svld1_f64(pg_lo, column);
		svfloat64_t col_hi = zero;
		if (remaining_complex > fp64_lanes / 2)
			col_hi = svld1_f64(pg_hi, column + fp64_lanes);

		expanded_complex_store_columns<Conj, ComplexAlpha>(dst, panel_offset, src_col,
			real_rows_per_panel, fp64_lanes, col_lo, col_hi, pg_lo, pg_hi, alpha);
	}
}


template<bool Conj, bool ComplexAlpha, typename SrcDataType, typename SrcStrdStepType>
__attribute__((__always_inline__))
inline void expanded_complex_trans_columns(std::size_t src_cntg, const SrcDataType *src,
		SrcStrdStepType src_strd_step, std::size_t first_m, std::size_t remaining_complex,
		double *dst, std::size_t panel_offset, std::uint32_t fp64_lanes,
		std::uint32_t real_rows_per_panel, svbool_t pg_lo, svbool_t pg_hi, SrcDataType alpha)
		__arm_streaming __arm_inout("za") {
	// Each ZA128 element holds one complex value.
	const std::uint32_t tile_dim = fp64_lanes / 2;
	const svfloat64_t zero_complex = svdup_n_f64(0.0f);
	// Express the complex row bounds in double lanes for the ZA128 read instrs.
	// Each complex value occupies two lanes here.
	const svbool_t pg_m_lo = svwhilelt_b64(std::uint64_t{0},
			2 * static_cast<std::uint64_t>(remaining_complex));
	const svbool_t pg_m_hi = svwhilelt_b64(2 * static_cast<std::uint64_t>(tile_dim),
			2 * static_cast<std::uint64_t>(remaining_complex));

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
				2 * static_cast<std::uint64_t>(k_cols_in_block));

		// Load along K horizontally into ZA128 tiles.
		for (std::uint32_t tile_row = 0; tile_row < tile0_rows; ++tile_row) {
			// Tile 0 holds values from the panel's first group of rows.
			svld1_hor_za128(0, tile_row, pg_k,
					src + first_k + (first_m + tile_row) * src_strd_step);
		}
		for (std::uint32_t tile_row = 0; tile_row < tile1_rows; ++tile_row) {
			// Tile 1 holds values from the next group of rows.
			svld1_hor_za128(1, tile_row, pg_k,
					src + first_k + (first_m + tile_dim + tile_row) * src_strd_step);
		}

		// Read slices vertically, preserving each real / imag pair.
		for (std::uint32_t tile_col = 0; tile_col < k_cols_in_block; ++tile_col) {
			const svfloat64_t col_lo = svread_ver_za128_f64_m(zero_complex, pg_m_lo, 0, tile_col);
			const svfloat64_t col_hi = svread_ver_za128_f64_m(zero_complex, pg_m_hi, 1, tile_col);
			expanded_complex_store_columns<Conj, ComplexAlpha>(dst, panel_offset,
				first_k + tile_col, real_rows_per_panel, fp64_lanes, col_lo, col_hi, pg_lo, pg_hi,
				alpha);
		}
	}
}

template<kernel_inttype CntgInterleave, bool Trans, bool Conj, bool ComplexAlpha,
		typename SrcDataType, typename DstDataType, typename SrcCntgStepType,
		typename SrcStrdStepType>
__arm_new("za")
void interleave_expanded_complex_sme2_c64_impl(std::size_t src_cntg, std::size_t src_strd,
		const SrcDataType *src, SrcCntgStepType src_cntg_step, SrcStrdStepType src_strd_step,
		std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
		SrcDataType alpha) __arm_streaming {

	static_assert(CntgInterleave == 1);
	static_assert(std::is_same_v<SrcDataType, std::complex<double>>);
	static_assert(std::is_same_v<DstDataType, double>);

	if constexpr(Trans) {
		PERFLIBS_ASSERT(src_cntg_step == 1,
				"ZA tile transposed path requires contiguous input along K dimension.");
	} else {
		PERFLIBS_ASSERT(src_strd_step == 1,
				"Non-transposed packing requires contiguous elements along the M dimension.");
	}
	PERFLIBS_ASSERT(dst_cntg / 2 >= src_cntg, "Destination K extent too small.");
	PERFLIBS_ASSERT(src_strd * 2 == dst_strd,
		"Destination M extent must be exactly twice the source extent.");

	const std::uint32_t fp64_lanes = svcntd();
	const std::uint32_t real_rows_per_panel = 2 * fp64_lanes;
	const std::size_t num_panels = (dst_strd / real_rows_per_panel) +
			(dst_strd % real_rows_per_panel != 0);

	PERFLIBS_ASSERT(dst_strd_step >= dst_cntg * real_rows_per_panel,
			"Destination panel stride is too small.");

	for (std::size_t panel = 0; panel < num_panels; ++panel) {
		const std::size_t first_m = panel * fp64_lanes;
		// Add this double offset to dst to get the output panel address.
		const std::size_t panel_offset = panel * dst_strd_step;
		// Number of complex rows remaining in the source.
		const std::size_t remaining_complex = src_strd - first_m;

		const std::size_t remaining_doubles = remaining_complex * 2;

		// Each complex value occupies 2 double lanes. Predicate the two vectors
		// separately to handle a partially filled panel.
		const svbool_t pg_lo = svwhilelt_b64(std::uint64_t{0},
				static_cast<std::uint64_t>(remaining_doubles));
		const svbool_t pg_hi = svwhilelt_b64(static_cast<std::uint64_t>(std::size_t{fp64_lanes}),
				static_cast<std::uint64_t>(remaining_doubles));

		if constexpr(Trans) {
			expanded_complex_trans_columns<Conj, ComplexAlpha>(src_cntg, src, src_strd_step, first_m,
				remaining_complex, dst, panel_offset, fp64_lanes, real_rows_per_panel, pg_lo,
				pg_hi, alpha);
		}
		else {
			expanded_complex_notrans_columns<Conj, ComplexAlpha>(src_cntg, src, src_cntg_step, first_m,
				remaining_complex, dst, panel_offset, fp64_lanes, real_rows_per_panel, pg_lo,
				pg_hi, alpha);
		}
	}
}

// expanded_complex format maps to the term 'pack1e' from the paper:
// Implementing High-Performance Complex Matrix Multiplication Via the 1M Method by Field G. Van
// Zee.

// Source dimensions and strides are in terms of complex elements.
// Destination dimensions, offsets and strides are in terms of doubles.
// Full output panels must be allocated, but padding is not initialised.
template<kernel_inttype CntgInterleave, bool Conj, bool ComplexAlpha, typename SrcDataType,
		typename DstDataType>
void interleave_expanded_complex_sme2_c64(std::size_t src_cntg, std::size_t src_strd,
		const SrcDataType *src, std::size_t src_cntg_step, std::size_t src_strd_step,
		std::size_t dst_cntg, std::size_t dst_strd, DstDataType *dst, std::size_t dst_strd_step,
		SrcDataType alpha) {

	if (src_strd_step == 1) {
		interleave_expanded_complex_sme2_c64_impl<CntgInterleave, false, Conj, ComplexAlpha>(
			src_cntg, src_strd, src, src_cntg_step, std::size_t{1},
			dst_cntg, dst_strd, dst, dst_strd_step, alpha);
	}
	else if (src_cntg_step == 1) {
		interleave_expanded_complex_sme2_c64_impl<CntgInterleave, true, Conj, ComplexAlpha>(
			src_cntg, src_strd, src, std::size_t{1}, src_strd_step,
			dst_cntg, dst_strd, dst, dst_strd_step, alpha);
	} else {
		PERFLIBS_ASSERT(false,
			"Expanded complex packing requires contiguous input along either K or M dimensions.");
	}
}

// Explicitly tell the compiler to make a compiled version of
// interleave_expanded_complex_sme2_c64 with CntgInterleave = 1 and required data types.
// Do so for all combinations of Conj and ComplexAlpha
template void interleave_expanded_complex_sme2_c64<1_ki, false, false, std::complex<double>, double>(
		std::size_t, std::size_t, const std::complex<double>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, double*, std::size_t, std::complex<double>);

template void interleave_expanded_complex_sme2_c64<1_ki, true, false, std::complex<double>, double>(
		std::size_t, std::size_t, const std::complex<double>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, double*, std::size_t, std::complex<double>);

template void interleave_expanded_complex_sme2_c64<1_ki, false, true, std::complex<double>, double>(
		std::size_t, std::size_t, const std::complex<double>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, double*, std::size_t, std::complex<double>);

template void interleave_expanded_complex_sme2_c64<1_ki, true, true, std::complex<double>, double>(
		std::size_t, std::size_t, const std::complex<double>*,
		std::size_t, std::size_t,
		std::size_t, std::size_t, double*, std::size_t, std::complex<double>);

} // namespace perflibs::linalg
