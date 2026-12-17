# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

include("${PROJECT_SOURCE_DIR}/cmake/dependencies/json.cmake")

set(LINALG_BENCH_BLAS_LIBRARY "" CACHE FILEPATH
  "BLAS library to benchmark; empty uses pl_linalg")
set(LINALG_BENCH_BLAS_INTEGER_MODEL "" CACHE STRING
  "Selected BLAS library's integer ABI: lp64 or ilp64; empty uses LINALG_INTEGER_MODEL")
set_property(CACHE LINALG_BENCH_BLAS_INTEGER_MODEL PROPERTY STRINGS "" lp64 ilp64)
set(LINALG_BENCH_BLAS_DEPENDENCIES "" CACHE STRING
  "Additional link libraries required by the selected BLAS library")

if(NOT LINALG_BENCH_BLAS_LIBRARY STREQUAL "")
  if(NOT EXISTS "${LINALG_BENCH_BLAS_LIBRARY}" OR
     IS_DIRECTORY "${LINALG_BENCH_BLAS_LIBRARY}")
    message(FATAL_ERROR "LINALG_BENCH_BLAS_LIBRARY must name an existing library file")
  endif()

  # bench_public_api uses LINALG_INTEGER_MODEL for its BLAS integer arguments.
  # Require the declared external BLAS integer model to match.
  # If LINALG_BENCH_BLAS_INTEGER_MODEL is empty, assume a match.
  # This check does not inspect the library's actual integer ABI.
  if(NOT LINALG_BENCH_BLAS_INTEGER_MODEL STREQUAL "" AND
     NOT LINALG_BENCH_BLAS_INTEGER_MODEL STREQUAL LINALG_INTEGER_MODEL)
    message(FATAL_ERROR
      "LINALG_BENCH_BLAS_INTEGER_MODEL must match LINALG_INTEGER_MODEL (${LINALG_INTEGER_MODEL}); use lp64 or ilp64")
  endif()

  # UNKNOWN also accepts Windows import libraries, which can share the .lib suffix with static libraries.
  add_library(bench_imported_blas UNKNOWN IMPORTED)
  set_target_properties(bench_imported_blas PROPERTIES
    IMPORTED_LOCATION "${LINALG_BENCH_BLAS_LIBRARY}"
    INTERFACE_LINK_LIBRARIES "${LINALG_BENCH_BLAS_DEPENDENCIES}"
  )
  set(bench_blas bench_imported_blas)
else()
  set(bench_blas pl_linalg)
endif()

add_library(public_api_cases STATIC src/benchmark.cpp)
target_include_directories(public_api_cases PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(public_api_cases
  PUBLIC benchmark_common nlohmann_json::nlohmann_json
  PRIVATE ${bench_blas} build_options
)
if(WIN32)
  # Expose the CRT complex types used by blas.h in C++17 and later.
  target_compile_definitions(public_api_cases PRIVATE _CRT_USE_C_COMPLEX_H)
endif()

add_executable(bench_public_api src/main.cpp)
target_link_libraries(bench_public_api PRIVATE public_api_cases build_options)
target_link_options(bench_public_api PRIVATE ${LINALG_LINK_OPTIONS})
