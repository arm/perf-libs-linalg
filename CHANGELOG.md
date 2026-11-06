# Changelog

All notable changes to `perf-libs-linalg` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Add GETRFNP and GETRFNPI for full and partial LU factorization without pivoting.
- Add SPFFRT2 and SPFFRTX for partial LDL^T factorization without pivoting in packed storage.
- Add CBLAS interface and tests.
- Add option `LINALG_LAPACK_FALLBACK` to enable full LAPACK and LAPACKE support.
- Add double-precision interleaved-batch BLAS and factorization routines.
- Add build support for Android.
- Add detection for Arm AGI CPU and Neoverse N4.
- Add `problem_context_bench` for benchmarking individual strategies.
- Add `bench_public_api` for benchmarking the routines exposed by the library's public API.
- Support runtime tuning overrides through JSON.
- Add optional AddressSanitizer builds.
- Add `LINALG_REQUEST_MAX_THREADS` to always request the current maximum OpenMP team size.
- Add pkg-config file generation.

### Performance

- Reduce build times and library size.
- Improve instruction scheduling in the SVE complex GEMM kernels.
- Improve FP32 GEMM matrix packing performance.
- Improve SVE transposed GEMV performance with strided output.
- Improve IMATADD, OMATADD, IMATCOPY and OMATCOPY performance.
- Improve Neon performance for CROT and ZROT.
- Enable SVE kernels for DOT, CROT, ZROT and WAXPBY.
- Reduce temporary workspace for SYRK and HERK.
- Enable SME2 path for CGEMM.

### Fixed

- Fix a data race in parallel QR factorization.
- Fix non-real diagonal entries in complex QR factorization.
- Fix complex Householder overflow/underflow with older libc++.
- Return a valid workspace size for ORGQR and UNGQR on empty matrices.
- Fix excessive memory use in parallel GEMM.
- Fix incorrect results in parallel WAXPBY.
- Fix integer overflow in ILP64 ROTM.
- Prevent spurious parameter errors in TRSV.
- Respect thread throttling in parallel POTRF.
- Preserve system-specific tuning in nested GEMM calls.
- Allow XERBLA overrides on macOS and Windows.

## [26.07]

This is the initial release of `perf-libs-linalg`.

### Added

- A full BLAS interface and selected LAPACK routines for AArch64 systems.
- Build support for Linux, macOS, and Windows on AArch64 systems.
- Support for LP64 and ILP64 integer models, and serial and OpenMP threading
  models.
