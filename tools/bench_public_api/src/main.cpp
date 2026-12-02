/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#include "benchmark.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace perflibs::linalg::public_bench;

// 1. Select STDIN or FILE <path> from the command-line arguments.
// 2. Parse a JSON benchmark case or an array of cases from the selected input.
// 3. Call run_benchmark() for each case to validate it, prepare its matrices, and measure the requested routine.
// 4. Print each result as a JSON object; arrays include the input and continue after case failures.
// 5. Return success only if every case succeeded and accepted at least one sample.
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
		const auto requests = nlohmann::json::parse(*input);
		const bool multiple_cases = requests.is_array();
		const auto run_case = [](const nlohmann::json& request) {
			const auto result = run_benchmark(request);
			const bool success = result.success && result.time.n > 0;
			nlohmann::json output {
				{ "success", success },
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
			if(!success) output["error"] = "measurement failed";
			return output;
		};
		const auto write_result = [](const nlohmann::json& output) {
			std::cout << output.dump(4) << std::endl;
			if(!std::cout) throw std::runtime_error("Failed to write benchmark results");
			return output.at("success").get<bool>() ? EXIT_SUCCESS : EXIT_FAILURE;
		};
		if(!multiple_cases) return write_result(run_case(requests));
		if(requests.empty()) throw std::invalid_argument("Expected at least one benchmark case");
		auto exit_status = EXIT_SUCCESS;
		for(std::size_t i = 0; i < requests.size(); ++i) {
			nlohmann::json output;
			try {
				output = run_case(requests[i]);
			} catch(const std::exception& error) {
				output = { { "success", false }, { "error", error.what() } };
			}
			output["input"] = requests[i];
			if(write_result(output) != EXIT_SUCCESS) {
				std::cerr << "bench_public_api: input[" << i << "]: " << output.at("error").get<std::string>() << '\n';
				exit_status = EXIT_FAILURE;
			}
		}
		return exit_status;
	} catch(const std::exception& error) {
		std::cerr << "bench_public_api: " << error.what() << '\n';
		return EXIT_FAILURE;
	}
}
