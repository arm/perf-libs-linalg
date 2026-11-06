/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)
 */

#ifndef PERFLIBS_PUBLIC_BENCH_BENCHMARK_HPP
#define PERFLIBS_PUBLIC_BENCH_BENCHMARK_HPP

#include "measurement.hpp"

#include <nlohmann/json_fwd.hpp>

namespace perflibs::linalg::public_bench {

measurement_result run_benchmark(const nlohmann::json& input);

} // namespace perflibs::linalg::public_bench

#endif
