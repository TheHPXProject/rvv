# Copyright (c) 2022 Srinivas Yadav
# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0 AND MIT
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
#
# Parts are adapted from https://github.com/TheHPXProject/sve, under the MIT
# License. (See file LICENSE_MIT.txt or https://opensource.org/license/mit)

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
    no_fp_contract
)

foreach(unit_test ${unit_tests})
  set(target ${unit_test}_unit_test)
  add_executable(${target} ${unit_test}.cpp)
  target_link_libraries(${target} PRIVATE rvv)
  target_compile_options(${target} PRIVATE -Wall -Wextra)
  # (runs with CMAKE_CROSSCOMPILING_EMULATOR when cross-compiling)
  add_test(NAME ${target} COMMAND ${target})
endforeach()

# RVV_NO_FP_CONTRACT is meant to be used together with this flag
target_compile_definitions(
  no_fp_contract_unit_test PRIVATE RVV_NO_FP_CONTRACT
)
target_compile_options(no_fp_contract_unit_test PRIVATE -ffp-contract=off)
