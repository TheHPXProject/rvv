# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# A project using an installed RVV library, built by the CI.

cmake_minimum_required(VERSION 3.19)

project(RVVInstallTest LANGUAGES CXX)

include(CTest)
find_package(RVV REQUIRED)

add_executable(install_test install_test.cpp)
target_link_libraries(install_test PRIVATE RVV::rvv)
add_test(NAME install_test COMMAND install_test)
