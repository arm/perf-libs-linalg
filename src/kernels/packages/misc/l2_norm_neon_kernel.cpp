/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_complex.hpp"
#include "perflibs_assert.hpp"
#include "framework/l2_norm_kernels.hpp"
#include "matrix/interleave_batch.hpp"

#include <arm_neon.h>

namespace perflibs {

struct l2_norm_scale_constants_vec {
	float64x2_t TR_SMALL;
	float64x2_t TR_BIG;
	float64x2_t SCALE_SMALL;
	float64x2_t SCALE_BIG;
};

inline void l2_norm_step_vec(float64x2x2_t xis_batch, float64x2_t &ssq_sml, float64x2_t &ssq_med, float64x2_t &ssq_big,
                             const l2_norm_scale_constants_vec &scale_constants) {
	uint64x2x2_t mask_big;
	uint64x2x2_t mask_sml;
	uint64x2x2_t mask_med;

	#pragma GCC unroll 2
	for (kernel_inttype i = 0; i < 2; i++) {
		// Compute masks
		xis_batch.val[i] = linalg::simd::abs(xis_batch.val[i]);
		mask_big.val[i]  = linalg::simd::cmgt(xis_batch.val[i], scale_constants.TR_BIG);
		mask_sml.val[i]  = linalg::simd::cmlt(xis_batch.val[i], scale_constants.TR_SMALL);
		mask_med.val[i]  = linalg::simd::orr(mask_big.val[i], mask_sml.val[i]);
		auto mask_zero   = linalg::simd::cmeqz(xis_batch.val[i]);
		mask_med.val[i]  = linalg::simd::bit_clear(mask_med.val[i], mask_zero);
	}

	// Combine medium masks
	auto mask_med_all = linalg::simd::orr(mask_med.val[0], mask_med.val[1]);

	// Skip scaling computation if there are only medium values
	if (__builtin_expect(!linalg::simd::is_zero(mask_med_all), 0)) {
		#pragma GCC unroll 2
		for (kernel_inttype i = 0; i < 2; i++) {
			// Scale down large values
			auto big_xs = linalg::simd::apply_mask(mask_big.val[i], xis_batch.val[i]);
			big_xs      = linalg::simd::mul(big_xs, scale_constants.SCALE_BIG);
			ssq_big     = linalg::simd::mla(ssq_big, big_xs, big_xs);

			// Scale up sml values
			auto sml_xs = linalg::simd::apply_mask(mask_sml.val[i], xis_batch.val[i]);
			sml_xs      = linalg::simd::mul(sml_xs, scale_constants.SCALE_SMALL);
			ssq_sml     = linalg::simd::mla(ssq_sml, sml_xs, sml_xs);
		}
	}

	#pragma GCC unroll 2
	for (kernel_inttype i = 0; i < 2; i++) {
		// Leave medium values unscaled
		auto med_xs = linalg::simd::bit_clear(xis_batch.val[i], mask_med.val[i]);
		ssq_med     = linalg::simd::mla(ssq_med, med_xs, med_xs);
	}
}

// A double can hold the sum of squared float components for any supported length.
static double norm_float_components(const float *values, size_t count) {
	auto low = vdupq_n_f64(0);
	auto high = vdupq_n_f64(0);
	size_t i = 0;
	for (; i + 4 <= count; i += 4) {
		auto v = vld1q_f32(values + i);
		auto lo = vcvt_f64_f32(vget_low_f32(v));
		auto hi = vcvt_high_f64_f32(v);
		low = vfmaq_f64(low, lo, lo);
		high = vfmaq_f64(high, hi, hi);
	}
	double sum = vaddvq_f64(vaddq_f64(low, high));
	for (; i < count; ++i) {
		double v = values[i];
		sum += v * v;
	}
	return std::sqrt(sum);
}

template<>
double l2_norm_neon_kernel<float>(kernel_inttype n, const float *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);
	return norm_float_components(x, static_cast<size_t>(n));
}

template<>
double l2_norm_neon_kernel<complex_float>(kernel_inttype n, const complex_float *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);
	return norm_float_components(reinterpret_cast<const float *>(x), 2 * static_cast<size_t>(n));
}

template<typename T>
double l2_norm_neon_kernel(kernel_inttype n, const T *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);

	constexpr double zero { 0.0 };
	using scale_constants_scalar = linalg::l2_norm_scale_constants<double>;
	// Expand scale constants to vector type
	l2_norm_scale_constants_vec scale_constants = {
		linalg::simd::dup(scale_constants_scalar::TR_SMALL),
		linalg::simd::dup(scale_constants_scalar::TR_BIG),
		linalg::simd::dup(scale_constants_scalar::SCALE_SMALL),
		linalg::simd::dup(scale_constants_scalar::SCALE_BIG)
	};

	perflibs::linalg::l2_norm_accumulator<T> acc;
	constexpr kernel_inttype vec_size = 16 / sizeof(T);
	constexpr kernel_inttype batch_size = 2 * vec_size;

	float64x2_t ssq_sml_vec = linalg::simd::dup(zero);
	float64x2_t ssq_med_vec = linalg::simd::dup(zero);
	float64x2_t ssq_big_vec = linalg::simd::dup(zero);

	kernel_inttype remain_n = n % batch_size;
	kernel_inttype i = 0;

	for (; i < remain_n; i++) {
		acc.complex_add(x[i * incx]);
	}

	#pragma GCC unroll 4
	for (; i < n; i += batch_size) {
		auto batch = linalg::simd::load_batch2(reinterpret_cast<const double*>(&x[i * incx]));
		l2_norm_step_vec(batch, ssq_sml_vec, ssq_med_vec, ssq_big_vec, scale_constants);
	}


	acc.ssq_sml += linalg::simd::sum(ssq_sml_vec);
	acc.ssq_med += linalg::simd::sum(ssq_med_vec);
	acc.ssq_big += linalg::simd::sum(ssq_big_vec);

	return acc.finish();
};

template double l2_norm_neon_kernel<double>(kernel_inttype n, const double *x, const kernel_inttype incx);
template double l2_norm_neon_kernel<complex_double>(kernel_inttype n, const complex_double *x, const kernel_inttype incx);

} // end namespace perflibs
