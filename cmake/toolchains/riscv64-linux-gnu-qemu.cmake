# Copyright (c) 2026 TheHPXProject
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Cross-compile with GCC for RISC-V Linux and run the programs with QEMU's user
# mode emulation, as on Debian and Ubuntu with the packages
# g++-14-riscv64-linux-gnu and qemu-user.
#
# RVV_GCC_VERSION selects the compiler, RVV_LENGTH (needed) is the vector length
# of the emulated CPU as well.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(RVV_GCC_VERSION
    "14"
    CACHE STRING "Version of the cross compiler"
)

set(CMAKE_C_COMPILER riscv64-linux-gnu-gcc-${RVV_GCC_VERSION})
set(CMAKE_CXX_COMPILER riscv64-linux-gnu-g++-${RVV_GCC_VERSION})

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)

# make the settings available to the checks of the compiler, too
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES RVV_GCC_VERSION)

set(CMAKE_CROSSCOMPILING_EMULATOR qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu
                                  rv64,v=true,vext_spec=v1.0,vlen=${RVV_LENGTH}
)
