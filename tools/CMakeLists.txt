# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

if(LINALG_BUILD_BENCHMARKS)
  add_subdirectory(benchmark_common)
  add_subdirectory(problem_context_bench)
  add_subdirectory(bench_public_api)
endif()
