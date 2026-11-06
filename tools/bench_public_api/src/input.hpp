/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_PUBLIC_BENCH_INPUT_HPP
#define PERFLIBS_PUBLIC_BENCH_INPUT_HPP

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace perflibs::linalg::public_bench {

// Read an integer value, rejecting values below the minimum or outside the target type's range.
template<typename Integer>
Integer read_integer(const nlohmann::json& value, const char* name, const Integer minimum) {
	if(!value.is_number_integer()
		|| (!value.is_number_unsigned() && value.get<std::int64_t>() < minimum)
		|| value.get<std::uint64_t>() < std::uint64_t(minimum)
		|| value.get<std::uint64_t>() > std::uint64_t(std::numeric_limits<Integer>::max())) {
		throw std::invalid_argument(std::string(name) + " is outside the supported integer range");
	}
	return value.get<Integer>();
}

// Read and validate a required integer field, throwing an exception if it is missing.
template<typename Integer>
Integer required_integer(const nlohmann::json& input, const char* name, const Integer minimum) {
	return read_integer<Integer>(input.at(name), name, minimum);
}

// Read and validate an optional integer field, returning the fallback if it is missing.
template<typename Integer>
Integer integer_option(const nlohmann::json& input, const char* name, const Integer fallback, const Integer minimum) {
	const auto it = input.find(name);
	return it == input.end() ? fallback : read_integer<Integer>(*it, name, minimum);
}

// Allow an integer option to remain unset when its fallback is std::nullopt.
template<typename Integer>
std::optional<Integer> integer_option(const nlohmann::json& input, const char* name,
	const std::optional<Integer> fallback, const Integer minimum) {
	const auto it = input.find(name);
	return it == input.end() ? fallback : std::optional { read_integer<Integer>(*it, name, minimum) };
}

// Read a numeric value within the target type's finite range.
template<typename T>
T read_scalar(const nlohmann::json& input, const char* name) {
	if(!input.is_number()) throw std::invalid_argument(std::string(name) + " must be a number");
	const auto value = input.get<double>();
	// Check the range before narrowing, since an out-of-range conversion is not portable.
	if(!std::isfinite(value) || std::abs(value) > std::numeric_limits<T>::max()) {
		throw std::invalid_argument(std::string(name) + " must be finite in the selected precision");
	}
	return T(value);
}

// Read an optional numeric field, returning the fallback if it is missing.
template<typename T>
T scalar_option(const nlohmann::json& input, const char* name, const T fallback) {
	const auto it = input.find(name);
	return it == input.end() ? fallback : read_scalar<T>(*it, name);
}

// Allow a numeric option to remain unset when its fallback is std::nullopt.
template<typename T>
std::optional<T> scalar_option(const nlohmann::json& input, const char* name, const std::optional<T> fallback) {
	const auto it = input.find(name);
	return it == input.end() ? fallback : std::optional { read_scalar<T>(*it, name) };
}

// Reject input fields whose names are absent from both the common fields and the supplied routine fields.
inline void check_fields(const nlohmann::json& input, const std::initializer_list<std::string_view> routine_fields) {
	constexpr std::string_view common_fields[] = { "routine", "pre_runs", "nruns", "niters", "target_secs" };
	for(const auto& item : input.items()) {
		const auto& key = item.key();
		if(std::find(std::begin(common_fields), std::end(common_fields), key) == std::end(common_fields)
			&& std::find(routine_fields.begin(), routine_fields.end(), key) == routine_fields.end()) {
			throw std::invalid_argument("Unknown input field: " + key);
		}
	}
}

} // namespace perflibs::linalg::public_bench

#endif
