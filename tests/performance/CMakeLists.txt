# Copyright (c) 2022 Srinivas Yadav
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0 AND MIT
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#
# Parts are adapted from https://github.com/TheHPXProject/sve, under the MIT
# License. (See file LICENSE_MIT.txt or https://opensource.org/license/mit)

set(perf_tests fft)

foreach(perf_test ${perf_tests})
  set(target ${perf_test}_perf_test)
  add_executable(${target} ${perf_test}.cpp)
  target_link_libraries(${target} PRIVATE rvv)
  # the scalar version must stay scalar to compare with it
  target_compile_options(${target} PRIVATE -O3 -fno-tree-vectorize)
  add_test(NAME ${target} COMMAND ${target})
endforeach()
