/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "perflibs_complex.hpp"
#include "perflibs_assert.hpp"
#include "framework/l2_norm_kernels.hpp"
#include "framework/vector_length.hpp"
#include "matrix/interleave_batch.hpp"

#include <arm_sve.h>

namespace perflibs {

template<typename T>
using real_type = typename perflibs::remove_complex_t<T>;

inline void l2_norm_step_vec(svfloat64_t values, svfloat64_t &ssq_sml, svfloat64_t &ssq_med,
                             svfloat64_t &ssq_big, svbool_t pg) {
	using scale_constants = linalg::l2_norm_scale_constants<double>;
	auto xis = svabs_x(pg, values);

	// Compute predicates
	svbool_t p_big = svcmpgt(pg, xis, scale_constants::TR_BIG);
	svbool_t p_sml = svcmplt(pg, xis, scale_constants::TR_SMALL);
	svbool_t p_med = svnor_b_z(pg, p_big, p_sml);

	// Scale down large values
	auto scaled_big = svmul_x(p_big, xis, scale_constants::SCALE_BIG);
	ssq_big = svmla_m(p_big, ssq_big, scaled_big, scaled_big);

	// Scale up small values
	auto scaled_sml = svmul_x(p_sml, xis, scale_constants::SCALE_SMALL);
	ssq_sml = svmla_m(p_sml, ssq_sml, scaled_sml, scaled_sml);

	ssq_med = svmla_m(p_med, ssq_med, xis, xis);
}


// A double can hold the sum of squared float components for any supported length.
static double norm_float_components(const float *values, size_t count) {
	auto low = svdup_f64(0);
	auto high = svdup_f64(0);
	const auto pg = svptrue_b64();
	for (size_t i = 0; i < count; i += svcntw()) {
		auto v = svld1_f32(svwhilelt_b32_u64(i, count), values + i);
		// Conversion reads even lanes. Duplicate each half into lane pairs.
		auto lo = svcvt_f64_f32_x(pg, svzip1_f32(v, v));
		auto hi = svcvt_f64_f32_x(pg, svzip2_f32(v, v));
		low = svmla_f64_x(pg, low, lo, lo);
		high = svmla_f64_x(pg, high, hi, hi);
	}
	return std::sqrt(svaddv_f64(pg, svadd_f64_x(pg, low, high)));
}

template<>
double l2_norm_sve_kernel<float>(kernel_inttype n, const float *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);
	return norm_float_components(x, static_cast<size_t>(n));
}

template<>
double l2_norm_sve_kernel<complex_float>(kernel_inttype n, const complex_float *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);
	return norm_float_components(reinterpret_cast<const float *>(x), 2 * static_cast<size_t>(n));
}

template<typename T>
double l2_norm_sve_kernel(kernel_inttype n, const T *x, const kernel_inttype incx) {
	PERFLIBS_ASSERT(incx == 1);
	using real_type_t = real_type<T>;

	auto ssq_sml_vec = svdup_f64(0);
	auto ssq_med_vec = svdup_f64(0);
	auto ssq_big_vec = svdup_f64(0);

	constexpr bool is_complex = perflibs::is_complex_v<T>;
	const auto ptrue = svptrue_b64();
	const auto vec_size = linalg::vl<linalg::extensions::sve, real_type_t, 1>();

	kernel_inttype i = 0;
	kernel_inttype n_values = is_complex ? 2 * n : n;

	svbool_t pg = svwhilelt_b64(i, n_values);
	do {
		#pragma GCC unroll(4)
		for (int j = 0; j < 4; j++) {
			auto values = svld1(pg, reinterpret_cast<const real_type_t*>(x) + i * incx);
			l2_norm_step_vec(values, ssq_sml_vec, ssq_med_vec, ssq_big_vec, pg);
			i += vec_size;
			pg = svwhilelt_b64(i, n_values);
		}
	} while (svptest_any(ptrue, pg));

	// Use ordered reduce to ensure sufficient accuracy for CSTEDC/CSTEGR
	perflibs::linalg::l2_norm_accumulator<real_type_t> acc;
	acc.ssq_sml = svadda(ptrue, real_type_t(0), ssq_sml_vec);
	acc.ssq_med = svadda(ptrue, real_type_t(0), ssq_med_vec);
	acc.ssq_big = svadda(ptrue, real_type_t(0), ssq_big_vec);

	return acc.finish();
};

template double l2_norm_sve_kernel<double>(kernel_inttype n, const double *x, const kernel_inttype incx);
template double l2_norm_sve_kernel<complex_double>(kernel_inttype n, const complex_double *x, const kernel_inttype incx);

} // end namespace perflibs
