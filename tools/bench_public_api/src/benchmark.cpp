/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "benchmark.hpp"
#include "blas.h"
#include "gemm.hpp"
#include "input.hpp"
#include "null_prepare.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace perflibs::linalg::public_bench {

template<typename T, auto function>
measurement_result run_gemm(const nlohmann::json& input, measurement_settings settings) {
	// Validate arguments and allocate and fill matrices before measurement starts.
	gemm_case<T> problem { input };
	settings.flops_per_call = problem.flops_per_call();
	// Reuse C between calls, including warm-ups, so nonzero beta uses the previous result.
	return measure(settings, null_prepare {}, [&] {
		problem.template invoke<function>();
		return true;
	});
}

// Read and validate timing settings, then dispatch the requested routine to its typed handler.
measurement_result run_benchmark(const nlohmann::json& input) {
	if(!input.is_object()) throw std::invalid_argument("Expected one JSON object");

	const auto target_secs = scalar_option<double>(input, "target_secs", std::nullopt);
	if(target_secs && *target_secs <= 0) throw std::invalid_argument("target_secs must be positive");
	auto nruns = integer_option<std::int64_t>(input, "nruns", std::nullopt, 1);
	// Both limits are optional; default to one measurement when neither is supplied.
	if(!nruns && !target_secs) nruns = 1;
	const measurement_settings settings {
		integer_option<std::int64_t>(input, "pre_runs", 1, 0),
		nruns,
		integer_option<std::int64_t>(input, "niters", 1, 1),
		0,
		target_secs
	};
	// Match the routine's precision to the corresponding public BLAS function.
	const auto routine = input.at("routine").get<std::string>();
	if(routine == "sgemm") return run_gemm<float, &sgemm_>(input, settings);
	if(routine == "dgemm") return run_gemm<double, &dgemm_>(input, settings);
	throw std::invalid_argument("Unsupported routine: " + routine);
}

} // namespace perflibs::linalg::public_bench
