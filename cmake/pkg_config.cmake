# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

# Generate pkg-config metadata for the selected PLL build config

# Absolute directories do not follow cmake --install --prefix.
# Require relative destinations so that libraries, headers and metadata move together.
foreach(install_dir IN ITEMS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)
  if(IS_ABSOLUTE "${${install_dir}}")
    message(FATAL_ERROR "Relocatable pkg-config metadata requires ${install_dir} to be
    relative to CMAKE_INSTALL_PREFIX. Got: '${${install_dir}}'")
  endif()
endforeach()

# Store library and header directories relative to the installation prefix.
# The `.pc` file reconstructs the locations from its own directory.
# So the installed package can be moved without regenerating the metadata.
file(RELATIVE_PATH PLL_PC_LIBDIR
  "${CMAKE_INSTALL_PREFIX}" "${CMAKE_INSTALL_FULL_LIBDIR}")
file(RELATIVE_PATH PLL_PC_INCLUDEDIR
  "${CMAKE_INSTALL_PREFIX}" "${CMAKE_INSTALL_FULL_INCLUDEDIR}")

# Reject directories outside of the installation prefix.
# As moving the installation would not move those libraries or headers with it.
foreach(install_path IN ITEMS "${PLL_PC_LIBDIR}" "${PLL_PC_INCLUDEDIR}")
  if(IS_ABSOLUTE "${install_path}" OR "${install_path}" MATCHES "^\\.\\.(/|$)")
    message(FATAL_ERROR "Relocatable pkg-config metadata requires library and header
    directories to be inside the installation prefix. Got: '${install_path}'")
  endif()
endforeach()

# Get the path from the installed `.pc` directory back to the prefix.
file(RELATIVE_PATH PLL_PC_PREFIX_RELATIVE
  "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")

# Make the public headers use the same integer width as the installed library.
# LP64 uses default 32-bit integers, ILP64 uses INTEGER64.
# The `.pc.in` template includes this flag in Cflags for consumers.
set(PLL_PC_ABI_CFLAGS "")
if(LINALG_INTEGER_MODEL STREQUAL "ilp64")
  set(PLL_PC_ABI_CFLAGS "-DINTEGER64")
endif()

# The consumer's compiler will select the OpenMP runtime.
set(PLL_PC_OPENMP_FLAGS "")
if(LINALG_THREADING_MODEL STREQUAL "openmp")
  set(PLL_PC_OPENMP_FLAGS "-fopenmp")
endif()

# Identify the C++ standard library without recording paths.
set(PLL_PC_PRIVATE_LIBS "")
# MSVC-compatible toolchains record runtime library dependencies in object files.
# Other toolchains need a C++ library flag for C consumers.
if(NOT MSVC)
  # Load CMake's C++ symbol checks.
  include(CheckCXXSymbolExists)
  # Identify which standard library was used from its headers.
  check_cxx_symbol_exists(__GLIBCXX__ iostream PLL_USES_LIBSTDCXX)
  check_cxx_symbol_exists(_LIBCPP_VERSION iostream PLL_USES_LIBCXX)
  # Select the standard library used to build PLL.
  if(PLL_USES_LIBSTDCXX)
    set(PLL_PC_PRIVATE_LIBS "-lstdc++")
  elseif(PLL_USES_LIBCXX)
    set(PLL_PC_PRIVATE_LIBS "-lc++")
  else()
    message(FATAL_ERROR
      "Cannot identify the C++ standard library for pkg-config metadata")
  endif()
endif()

# The LAPACK fallback's timing routines call CPU_TIME, which requires the
# Fortran compiler's runtime.
# Export library names, without recording compiler installation directories.
if(LINALG_LAPACK_FALLBACK AND NOT MSVC)
  foreach(library IN LISTS CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES)
    if(library MATCHES "[/\\\\]")
      message(FATAL_ERROR
        "Fortran implicit link dependency '${library}' contains a path."
        "Cannot export it in relocatable pkg-config file.")
    elseif(library MATCHES "^-")
      string(APPEND PLL_PC_PRIVATE_LIBS " ${library}")
    else()
      string(APPEND PLL_PC_PRIVATE_LIBS " -l${library}")
    endif()
  endforeach()
endif()

# PLL's static archive can reference math functions, like complex-magnitude
# functions used by complex ROTG. C consumers must link these dependencies
# explicitly. Linking the C++ runtime alone does not solve these references.
if(NOT MSVC)
  include(CheckLibraryExists)
  check_library_exists(m cabs "" PLL_HAS_LIBM)
  if(PLL_HAS_LIBM)
    # Add libm to Libs.private when the configured toolchain provides it, so
    # pkg-config --static includes `-lm` for platforms which need it.
    string(APPEND PLL_PC_PRIVATE_LIBS " -lm")
  endif()
endif()

# Both static and shared consumers need to link the ASan runtime.
set(PLL_PC_LINK_FLAGS "")
if(LINALG_SANITIZER STREQUAL "address")
  set(PLL_PC_LINK_FLAGS "-fsanitize=address")
endif()

message(STATUS "PLL platform: ${CMAKE_SYSTEM_NAME}")
message(STATUS "PLL threading: ${LINALG_THREADING_MODEL}")
message(STATUS "PLL pkg-config private libraries: ${PLL_PC_PRIVATE_LIBS}")

# Escape spaces and tabs in the directory suffixes inserted into the template.
# pkgconf's escaping of pcfiledir does not cover the CMake generated values.
string(REPLACE " " "\\ " PLL_PC_LIBDIR "${PLL_PC_LIBDIR}")
string(REPLACE "\t" "\\\t" PLL_PC_LIBDIR "${PLL_PC_LIBDIR}")
string(REPLACE " " "\\ " PLL_PC_INCLUDEDIR "${PLL_PC_INCLUDEDIR}")
string(REPLACE "\t" "\\\t" PLL_PC_INCLUDEDIR "${PLL_PC_INCLUDEDIR}")

# Generate the .pc file in the build directory with these values above.
# Substitute `@VARIABLE@` placeholders only (`@ONLY`).
# ${...} expressions should be resolved by pkg-config only.
configure_file(
  "${CMAKE_CURRENT_LIST_DIR}/perf-libs-linalg.pc.in"
  "${PROJECT_BINARY_DIR}/perf-libs-linalg.pc"
  @ONLY
)

# Install the metadata under the library directory, e.g. under `lib/pkgconfig`.
# Use a relative destination so `cmake --install --prefix` can override this prefix.
install(FILES "${PROJECT_BINARY_DIR}/perf-libs-linalg.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
