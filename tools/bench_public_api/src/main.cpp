/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "benchmark.hpp"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace perflibs::linalg::public_bench;

// 1. Select STDIN or FILE <path> from the command-line arguments.
// 2. Parse one JSON benchmark case from the selected input.
// 3. Call run_benchmark() to validate the case, prepare the matrices, and measure the requested routine.
// 4. Print the returned measurement fields as a JSON object to stdout.
// 5. Return success only if measurement succeeded and at least one sample was accepted.
// Exceptions from these steps are reported to stderr and cause a failure exit status.
int main(const int argc, const char* const argv[]) {
	try {
		std::ifstream file;
		std::istream* input = &std::cin;
		if(argc == 3 && std::string_view(argv[1]) == "FILE") {
			file.open(argv[2]);
			if(!file) throw std::invalid_argument("Cannot open input file: " + std::string(argv[2]));
			input = &file;
		} else if(argc != 2 || std::string_view(argv[1]) != "STDIN") {
			throw std::invalid_argument("Usage: bench_public_api STDIN | FILE <path>");
		}
		const auto request = nlohmann::json::parse(*input);
		const auto result = run_benchmark(request);
		const nlohmann::json output {
			{ "success", result.success },
			{ "time", {
				{ "n", result.time.n },
				{ "mean", result.time.mean },
				{ "stddev", result.time.stddev },
				{ "min", result.min_time }
			}},
			{ "mflops", {
				{ "flops_per_call", result.flops_per_call },
				{ "n", result.mflops.n },
				{ "mean", result.mflops.mean },
				{ "stddev", result.mflops.stddev },
				{ "max", result.max_mflops }
			}}
		};
		std::cout << output.dump(4) << std::endl;
		if(!std::cout) throw std::runtime_error("Failed to write benchmark results");
		return result.success && result.time.n > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
	} catch(const std::exception& error) {
		std::cerr << "bench_public_api: " << error.what() << '\n';
		return EXIT_FAILURE;
	}
}
