/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "benchmark_io.hpp"
#include "json_optional.hpp"
#include "perflibs_util.hpp"
#include "statistics_json.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <stdexcept>
#include <utility>

namespace perflibs::linalg {

bench_settings parse_bench_settings(const nlohmann::json& j, std::span<const std::string_view> strategy_names) {
	const auto n_strategies = strategy_names.size();
	const auto pre_runs        = from_json_or(j, "pre_runs",        1_ki               );
	const auto nruns           = from_json_or(j, "nruns",           1_ki               );
	const auto niters          = from_json_or(j, "niters",          1_ki               );
	const auto time_limit_secs = from_json_or(j, "time_limit_secs", 0.                 );
	      auto ignore          = from_json_or(j, "ignore",          std::vector<bool>{});

	ignore.resize(n_strategies, false);

	// last_strategy is exclusive.
	const auto [first_strategy, last_strategy] = [&] {
		if (const auto name = perflibs::from_json<std::string>(j, "strategy")) {
			if (*name == "sweep") {
				return std::pair { 0uz, n_strategies };
			}
			for (std::size_t i = 0; i < strategy_names.size(); ++i) {
				if (strategy_names[i] == *name) {
					return std::pair { i, i + 1uz };
				}
			}
			std::string message = "Unknown strategy '" + *name + "'. Available strategies:";
			for (const auto available : strategy_names) {
				message += " " + std::string(available);
			}
			throw std::invalid_argument(message);
		}

		const auto strategy_index = perflibs::from_json<std::size_t>(j, "strategy");
		if (!strategy_index) {
			throw std::invalid_argument("strategy must be an integer index, a strategy name, or 'sweep'");
		}
		if (*strategy_index >= n_strategies) {
			throw std::out_of_range("Strategy index is out of range");
		}

		return std::pair { *strategy_index, *strategy_index + 1uz };
	}();

	return { { pre_runs, nruns, niters, time_limit_secs }, std::move(ignore), first_strategy, last_strategy };
}

bench_result make_bench_result(const measurement_result& measurement, double nflops) {
	const auto& time = measurement.time;
	return {
		measurement.success,
		measurement.out_of_time,
		time,
		time.n > 0 ? (nflops / time) / 1e6 : time,
		std::max(0., nflops / measurement.min_time) / 1e6
	};
}

nlohmann::json make_bench_output(const nlohmann::json& j) {
	auto j2 = j;
	j2["results"] = nlohmann::json::array();
	return j2;
}

void append_bench_result(nlohmann::json& output, std::size_t index, std::string_view name,
	const bench_result& result) {
	nlohmann::json entry {
		{ "strategy_index", index },
		{ "strategy_name", std::string { name } },
		{ "compute_success", result.success },
		{ "out_of_time", result.out_of_time },
	};

	if(result.success) {
		entry["max_mflops"] = result.max_mflops;
		entry["time"]       = to_json(result.time);
		entry["mflops"]     = to_json(result.mflops);
	}

	output["results"].push_back(entry);
}

void print_bench_output(nlohmann::json& output, const std::vector<bool>& ignore) {
	output["ignore"] = to_json(ignore);
	std::cout << std::setw(4) << output << std::endl;
}

} // namespace perflibs::linalg
