/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_BENCHMARK_MEASUREMENT_HPP
#define PERFLIBS_BENCHMARK_MEASUREMENT_HPP

#include "null_prepare.hpp"
#include "statistics.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace perflibs::linalg {

struct measurement_settings {
	std::int64_t pre_runs; // Individual warm-up calls, excluded from statistics.
	std::optional<std::int64_t> nruns; // Number of measured batches to collect; absent means no count limit.
	std::int64_t niters; // Requested calls per measured batch.
	double time_limit_secs; // Budget for timed batches, including preparation; zero means unlimited.
	std::optional<double> target_secs; // Target for total timed batches; absent means no time target.
	double flops_per_call; // Operation count per invocation, supplied by the routine handler.
};

struct measurement_result {
	bool success = true;
	bool out_of_time = false;
	// Statistics across batch averages, expressed in seconds per invocation.
	statistics::normal_distribution time {};
	// Minimum batch average; remains infinite when no measurement is accepted.
	double min_time = std::numeric_limits<double>::infinity();
	// Supplied by the routine handler; zero is valid for calls with no arithmetic.
	double flops_per_call;
	// Statistics across batch throughputs, expressed in MFLOP/s.
	statistics::normal_distribution mflops {};
	// Throughput is nonnegative; remains zero when no measurement is accepted.
	double max_mflops = 0;
};

// A null_prepare skips preparation; other callbacks run before each invoke().
// invoke() returns execution success. Callers supply operation-specific behavior.
// Callers set settings.flops_per_call; the count is retained even when measurement fails.
template<typename Clock = std::chrono::steady_clock, typename Prepare, typename Invoke>
measurement_result measure(const measurement_settings& settings, const Prepare& prepare, const Invoke& invoke) {
	measurement_result result { .flops_per_call = settings.flops_per_call };
	// Warm-up calls are outside both the statistics and the measurement budget.
	// If the invocation fails then we cannot obtain performance from this case.
	for(std::int64_t i = 0; result.success && i != settings.pre_runs; ++i) {
		if constexpr(!std::is_same_v<Prepare, null_prepare>) { prepare(); }
		result.success &= invoke();
	}
	if(!result.success) { return result; }

	std::int64_t num_measurements = 0;
	constexpr auto max_niters = std::numeric_limits<std::int64_t>::max();
	// adapted_niters != settings.niters because it might get adjusted later on.
	auto adapted_niters = std::max<std::int64_t>(1, settings.niters);

	typename Clock::duration total_measurement_time {};

	for(; result.success && !result.out_of_time && (!settings.nruns || num_measurements != *settings.nruns);) {
		std::int64_t executed_iters = 0;
		// TODO: Exclude preparation timing from total_measurement_time
		const auto iter_start = Clock::now();
		// Need to pay attention to failed invocations for the case where pre_runs==0
		for(; result.success && executed_iters != adapted_niters; ++executed_iters) {
			if constexpr(!std::is_same_v<Prepare, null_prepare>) { prepare(); }
			result.success &= invoke();
		}
		const auto iter_end = Clock::now();

		const auto elapsed = iter_end - iter_start;
		// Budget only the timed measurements; exclude bookkeeping between them.
		// Keep the clock's native units to avoid rounding each measurement to seconds.
		total_measurement_time += elapsed;
		const auto total_secs = std::chrono::duration<double>(total_measurement_time).count();
		// Check if we have time_limit_secs setting activated.
		// If so, check between measurements and discard the measurement that exceeds the budget.
		// This cannot interrupt an invocation that is still running.
		if(settings.time_limit_secs > 0 && total_secs > settings.time_limit_secs) {
			result.out_of_time = true;
			break;
		}
		// Discard a failed measurement before updating statistics or retrying.
		if(!result.success) { break; }
		// In case the operations happen very fast, we need to increase the number
		// of iterations. We do this by doubling this number (making sure we don't
		// overflow this value).
		if(elapsed <= Clock::duration::zero()) {
			if(adapted_niters > max_niters / 2) {
				result.success = false;
				break;
			}
			adapted_niters *= 2;
			continue;
		}
		const auto time_per_iter = std::chrono::duration<double>(elapsed).count() / executed_iters;
		const auto mflops_per_iter = result.flops_per_call / time_per_iter / 1e6;
		result.min_time = std::min(result.min_time, time_per_iter);
		result.max_mflops = std::max(result.max_mflops, mflops_per_iter);
		// Each accepted batch contributes one average, regardless of its call count.
		result.time = statistics::sample_normal_incremental(result.time, time_per_iter);
		result.mflops = statistics::sample_normal_incremental(result.mflops, mflops_per_iter);
		++num_measurements;
		// Keep the batch that reaches the target and finish without reporting a timeout.
		if(settings.target_secs && total_secs >= *settings.target_secs) { break; }
	}
	return result;
}

} // namespace perflibs::linalg

#endif
