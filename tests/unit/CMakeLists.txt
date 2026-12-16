# Copyright (c) 2022 Srinivas Yadav
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

set(unit_tests
    load_store
    operators
    math
    mask
    reduce
    scan
    index_series
    permute
    compress
)

foreach(unit_test ${unit_tests})
  set(target ${unit_test}_unit_test)
  add_executable(${target} ${unit_test}.cpp)
  target_link_libraries(${target} PRIVATE rvv)
  target_compile_options(${target} PRIVATE -Wall -Wextra)
  # (runs with CMAKE_CROSSCOMPILING_EMULATOR when cross-compiling)
  add_test(NAME ${target} COMMAND ${target})
endforeach()
