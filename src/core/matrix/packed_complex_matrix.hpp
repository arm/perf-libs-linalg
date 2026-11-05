/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_LINALG_PACKED_COMPLEX_MATRIX
#define PERFLIBS_LINALG_PACKED_COMPLEX_MATRIX

#include "expanded_complex_matrix.hpp"
#include "interleaved_tile_matrix_base.hpp"
#include "split_complex_matrix.hpp"

#include <variant>

namespace perflibs::linalg {

// A common view for complex packing formats so they can be selected at runtime.
template<typename T>
class packed_complex_matrix {
	static_assert(is_complex_v<T>, "type of packed_complex_matrix must be complex");

public:
	using value_type = T;
    using const_value_type = const T;
    using precision_t = typename value_type::value_type;

private:
    // Holds one view, selected at runtime.
    std::variant<split_complex_matrix<T>, expanded_complex_matrix<T>,
            interleaved_tile_matrix_base<T>> matrix_;

public:
	// Define constructors for each variant.
	PERFLIBS_LINALG_INLINE
	packed_complex_matrix(const split_complex_matrix<T>& matrix) : matrix_ { matrix } {}

	PERFLIBS_LINALG_INLINE
	packed_complex_matrix(const expanded_complex_matrix<T>& matrix) : matrix_ { matrix } {}

	PERFLIBS_LINALG_INLINE
	packed_complex_matrix(const interleaved_tile_matrix_base<T>& matrix) : matrix_ { matrix } {}

	template<typename Visitor>
	PERFLIBS_LINALG_INLINE
	void visit(Visitor visitor) const {
		std::visit(visitor, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype cntg() const {
		return std::visit([](const auto& matrix) { return matrix.cntg(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype strd() const {
		return std::visit([](const auto& matrix) { return matrix.strd(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	value_type * data() const {
		return std::visit([](const auto& matrix) { return matrix.data(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype cntg_interleave() const {
		return std::visit([](const auto& matrix) { return matrix.cntg_interleave(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype strd_interleave() const {
		return std::visit([](const auto& matrix) { return matrix.strd_interleave(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype cntg_interleave_step() const {
		return std::visit([](const auto& matrix) { return matrix.cntg_interleave_step(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype strd_interleave_step() const {
		return std::visit([](const auto& matrix) { return matrix.strd_interleave_step(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype cntg_tile_step() const {
		return std::visit([](const auto& matrix) { return matrix.cntg_tile_step(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	kernel_inttype strd_tile_step() const {
		return std::visit([](const auto& matrix) { return matrix.strd_tile_step(); }, matrix_);
	}

	PERFLIBS_LINALG_INLINE
	packed_complex_matrix sub_matrix(kernel_inttype cntg_pos, kernel_inttype cntg_size,
				kernel_inttype strd_pos, kernel_inttype strd_size) const {
		// Create a submatrix using the selected format's indexing rules.
		// Then wrap the result in the common packed matrix type.
		return std::visit([&](const auto& matrix) -> packed_complex_matrix {
			return { matrix.sub_matrix(cntg_pos, cntg_size, strd_pos, strd_size) };
		}, matrix_);
	}

}; // class packed_complex_matrix

} // namespace perflibs::linalg

#endif // PERFLIBS_LINALG_PACKED_COMPLEX_MATRIX
