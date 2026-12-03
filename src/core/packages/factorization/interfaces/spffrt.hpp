/*
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FACTORIZATION_INTERFACES_SPFFRT_HPP
#define PERFLIBS_LINALG_FACTORIZATION_INTERFACES_SPFFRT_HPP

#include "packages/factorization/strategies.hpp"
#include "packages/factorization/problem_context_bases.hpp"

#include "spec/strategy_tag.hpp"
#include "framework/compute.hpp"
#include "framework/linalg_util.hpp"
#include "framework/xerbla.hpp"
#include "matrix/packed_matrix_base.hpp"

#include <complex>
#include <string_view>
#include <type_traits>

namespace perflibs::linalg {

// Partial LDL^T without pivoting of the first ncolm columns of a symmetric (complex symmetric)
// matrix in lower packed storage, leaving the Schur complement in the trailing block.
// An exactly zero pivot is given the reciprocal zero. work and work2 are not referenced.

template<typename AType>
PERFLIBS_LINALG_INLINE
constexpr std::string_view spffrt_name(factorization::ldl_output_format output_format) {
	const bool inverse = output_format == factorization::ldl_output_format::inverse_diagonal;
	if constexpr (std::is_same_v<AType, double>) {
		return inverse ? "DSPFFRT2 " : "DSPFFRTX ";
	}
	else if constexpr (std::is_same_v<AType, float>) {
		return inverse ? "SSPFFRT2 " : "SSPFFRTX ";
	}
	else if constexpr (std::is_same_v<AType, std::complex<float>>) {
		return inverse ? "CSPFFRT2 " : "CSPFFRTX ";
	}
	else {
		return inverse ? "ZSPFFRT2 " : "ZSPFFRTX ";
	}
}

template<typename IntType, typename AType>
PERFLIBS_LINALG_INLINE
bool spffrt_param_check(const IntType *n, const IntType *ncolm,
                        const factorization::ldl_output_format output_format) {
	pl_linalg_int_t info = 0;

	if (*n < 0) {
		info = 2;
	}
	else if (*ncolm < 0 || *ncolm > *n) {
		info = 3;
	}
	if (info != 0) {
		call_xerbla(spffrt_name<AType>(output_format), info);
		return false;
	}
	return true;
}

template<typename IntType, typename AType, typename ArchitectureSpec>
PERFLIBS_LINALG_INLINE
void spffrt_compute(AType *ap, const IntType n, const IntType ncolm,
                    const factorization::ldl_output_format output_format) {
	if (n == 0 || ncolm == 0) return;

	// lower triangle packed by columns
	constexpr bool is_strd_unit = false;

	auto pctx = spec::problem_context{
		factorization::ldl_factorization_no_pivot{
			packed_matrix_base<AType>{ ap, kernel_inttype(n), kernel_inttype(n), PERFLIBS_LOWER, is_strd_unit },
			kernel_inttype(ncolm), output_format },
		ArchitectureSpec{ machine::get_system_unsafe() }
	};
	factorization::compute(pctx);
}

template<bool Paramcheck, typename IntType, typename AType, typename ArchitectureSpec>
PERFLIBS_LINALG_INLINE
void spffrt2(AType *ap, const IntType *n, const IntType *ncolm, AType *work, AType *work2) {
	(void)work; (void)work2;
	constexpr auto output_format = factorization::ldl_output_format::inverse_diagonal;
	if constexpr (Paramcheck) {
		if (!spffrt_param_check<IntType, AType>(n, ncolm, output_format)) return;
	}
	spffrt_compute<IntType, AType, ArchitectureSpec>(ap, *n, *ncolm, output_format);
}

template<bool Paramcheck, typename IntType, typename AType, typename ArchitectureSpec>
PERFLIBS_LINALG_INLINE
void spffrtx(AType *ap, const IntType *n, const IntType *ncolm, AType *work, AType *work2) {
	(void)work; (void)work2;
	constexpr auto output_format = factorization::ldl_output_format::diagonal;
	if constexpr (Paramcheck) {
		if (!spffrt_param_check<IntType, AType>(n, ncolm, output_format)) return;
	}
	spffrt_compute<IntType, AType, ArchitectureSpec>(ap, *n, *ncolm, output_format);
}
} // namespace perflibs::linalg

#endif // PERFLIBS_LINALG_FACTORIZATION_INTERFACES_SPFFRT_HPP
