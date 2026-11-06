# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

include("${PROJECT_SOURCE_DIR}/cmake/dependencies/json.cmake")

add_library(public_api_cases STATIC src/benchmark.cpp)
target_link_libraries(public_api_cases
  PUBLIC benchmark_common nlohmann_json::nlohmann_json
  PRIVATE pl_linalg build_options
)
if(WIN32)
  # Expose the CRT complex types used by blas.h in C++17 and later.
  target_compile_definitions(public_api_cases PRIVATE _CRT_USE_C_COMPLEX_H)
endif()

add_executable(bench_public_api src/main.cpp)
target_link_libraries(bench_public_api PRIVATE public_api_cases build_options)
