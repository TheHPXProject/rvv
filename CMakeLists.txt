# Copyright (c) 2022 Srinivas Yadav
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0 AND MIT
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#
# Parts are adapted from https://github.com/TheHPXProject/sve, under the MIT
# License. (See file LICENSE_MIT.txt or https://opensource.org/license/mit)

cmake_minimum_required(VERSION 3.19)

project(
  RVV
  VERSION 0.2.0
  LANGUAGES CXX
)

include(GNUInstallDirs)
include(CTest)

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  set(IS_TOPLEVEL_PROJECT TRUE)
else()
  set(IS_TOPLEVEL_PROJECT FALSE)
endif()

option(RVV_BUILD_TESTING "Build and run RVV tests" ${IS_TOPLEVEL_PROJECT})
option(RVV_INSTALL_LIBRARY
       "Enable installing of RVV library into default locations"
       ${IS_TOPLEVEL_PROJECT}
)

# The code is compiled for one vector length, the one of the hardware. There is
# no default: code compiled for another length doesn't run correctly.
set(RVV_LENGTH
    ""
    CACHE
      STRING
      "Vector length in bits (128, 256, 512, 1024, ...); empty if the compiler flags select it (-mrvv-vector-bits=zvl with -march or -mcpu)"
)
set(RVV_ARCH
    "rv64gcv"
    CACHE
      STRING
      "Instruction set used with RVV_LENGTH, zvl<RVV_LENGTH>b is added to it (except for xtheadvector, RVV 0.7.1)"
)

add_library(rvv INTERFACE)
add_library(RVV::rvv ALIAS rvv)

target_include_directories(
  rvv INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_features(rvv INTERFACE cxx_std_20)

if(RVV_LENGTH)
  # RVV 0.7.1 has no zvl extensions, the compiler assumes 128 bits
  if(RVV_ARCH MATCHES "xtheadvector")
    if(NOT RVV_LENGTH EQUAL 128)
      message(
        FATAL_ERROR
          "RVV 0.7.1 (${RVV_ARCH}) is supported for RVV_LENGTH=128 only, not ${RVV_LENGTH}"
      )
    endif()
    set(rvv_march ${RVV_ARCH})
  else()
    set(rvv_march ${RVV_ARCH}_zvl${RVV_LENGTH}b)
  endif()

  message(STATUS "Using rvv length: ${RVV_LENGTH} (${RVV_ARCH})")
  target_compile_definitions(rvv INTERFACE RVV_LEN=${RVV_LENGTH})
  target_compile_options(
    rvv INTERFACE "-march=${rvv_march}" "-mrvv-vector-bits=zvl"
  )
else()
  message(STATUS "Using the rvv length selected by the compiler flags")
endif()

if(BUILD_TESTING AND RVV_BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()

if(RVV_INSTALL_LIBRARY)
  install(
    TARGETS rvv
    EXPORT RVV_Targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )

  include(CMakePackageConfigHelpers)
  write_basic_package_version_file(
    "RVVConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )

  configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/RVVConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/RVVConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/rvv/cmake
  )

  install(
    EXPORT RVV_Targets
    FILE RVVTargets.cmake
    NAMESPACE RVV::
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/rvv/cmake
  )

  install(FILES "${PROJECT_BINARY_DIR}/RVVConfig.cmake"
                "${PROJECT_BINARY_DIR}/RVVConfigVersion.cmake"
          DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/rvv/cmake
  )

  install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/rvv
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )
endif()
