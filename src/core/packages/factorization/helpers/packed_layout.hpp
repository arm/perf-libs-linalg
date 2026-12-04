/*
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_FACTORIZATION_HELPERS_PACKED_LAYOUT_HPP
#define PERFLIBS_LINALG_FACTORIZATION_HELPERS_PACKED_LAYOUT_HPP

#include "matrix/packed_matrix_base.hpp"

namespace perflibs::linalg::factorization {

// true if a is a whole square matrix in lower packed storage, packed by columns
template<typename DataType>
PERFLIBS_LINALG_INLINE
bool is_lower_column_packed(const packed_matrix_base<DataType>& a) {
	return a.cntg() == a.strd() && a.uplo() == PERFLIBS_LOWER && !a.is_strd_unit() && !a.is_trans()
	    && a.absolute_cntg() == 0 && a.absolute_strd() == 0 && a.parent_cntg() == a.cntg();
}

} // namespace perflibs::linalg::factorization

#endif // PERFLIBS_LINALG_FACTORIZATION_HELPERS_PACKED_LAYOUT_HPP
