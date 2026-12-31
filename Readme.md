<!--
Copyright (c) 2026 TheHPXProject

SPDX-License-Identifier: BSL-1.0
Distributed under the Boost Software License, Version 1.0. (See accompanying
file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
-->

# rvv::experimental::simd: a header-only library for the RISC-V vector extension

This library provides data-parallel types with the interface of
`std::experimental::simd` for RISC-V processors with the vector extension
(RVV 1.0). It is the RISC-V counterpart of
[sve](https://github.com/TheHPXProject/sve), and is meant to be used by
[HPX](https://github.com/TheHPXProject/hpx) for its `simd` and `par_simd`
execution policies. It doesn't depend on HPX.

```cpp
#include <rvv/rvv.hpp>

namespace ex = rvv::experimental;

float dot(float const* a, float const* b, std::size_t n)    // n % size() == 0
{
    using pack = ex::simd<float>;

    pack sum(0.0f);
    for (std::size_t i = 0; i != n; i += pack::size())
        sum = fma(pack(a + i, ex::element_aligned),
            pack(b + i, ex::element_aligned), sum);
    return reduce(sum);
}
```

## Requirements

- A C++20 compiler with the RVV intrinsics and the `riscv_rvv_vector_bits`
  attribute. The library is tested with GCC 14.2.
- A vector length known at compile time. The types hold vector registers as
  members, which is possible for a fixed length only. **The length has to be the
  one of the processor**: code compiled for another length doesn't work.

The compiler gets the length from `-mrvv-vector-bits=zvl` and from `-march` or
`-mcpu`, for instance:

| Processor | Flags |
|-----------|-------|
| 128 bits | `-march=rv64gcv -mrvv-vector-bits=zvl` |
| 256 bits | `-march=rv64gcv_zvl256b -mrvv-vector-bits=zvl` |
| SiFive X280 (512 bits) | `-mcpu=sifive-x280 -mrvv-vector-bits=zvl` |
| RVV 0.7.1 (128 bits), see below | `-march=rv64gc_xtheadvector -mrvv-vector-bits=zvl` |

### RVV 0.7.1

Some processors, for instance those with XuanTie C920 cores, implement the draft
0.7.1 of the vector extension, which isn't compatible with RVV 1.0: a program has
to be compiled for one of the two. GCC has the draft as the extension
`xtheadvector`, and provides the same intrinsics for it. The library uses it if
`-march` contains it; with CMake set `RVV_ARCH=rv64gc_xtheadvector` and
`RVV_LENGTH=128`. The interface is the same.

- **Use GCC 15.3.** GCC 14.2 and 16.2 reject code of the library for it.
- Reading and setting single lanes of a mask, and converting masks from and to
  integers, needs a few more instructions than with RVV 1.0.
- The CI doesn't cover it, as current versions of QEMU don't emulate the draft.
  The tests were run on processors with it.

## Using the library

The CMake target is `RVV::rvv`. If `RVV_LENGTH` is set it passes the flags on,
otherwise your own flags have to select the length:

```cmake
include(FetchContent)
set(RVV_LENGTH 512)
fetchcontent_declare(
  rvv
  GIT_REPOSITORY https://github.com/TheHPXProject/rvv.git
  GIT_TAG v0.1.0
)
fetchcontent_makeavailable(rvv)

target_link_libraries(my_program PRIVATE RVV::rvv)
```

An installed library is found with `find_package(RVV)`; it keeps the length it
was configured with.

| CMake variable | Default | |
|----------------|---------|-|
| `RVV_LENGTH` | empty | vector length in bits, empty: the compiler flags select it |
| `RVV_ARCH` | `rv64gcv` | instruction set used together with `RVV_LENGTH` |
| `RVV_BUILD_TESTING` | `ON` if this is the main project | build the tests |
| `RVV_INSTALL_LIBRARY` | `ON` if this is the main project | install the library |

## What it provides

- `simd<T, Abi>` and `simd_mask<T, Abi>` for the integer, character, and
  floating point types of up to 64 bits, with the operators, loads and stores,
  reductions, and mathematical functions of `std::experimental::simd`.
- `simd_abi::native`: one register. `simd_abi::fixed_size<T, N>`: a group of up to
  eight registers (LMUL 1, 2, 4, or 8), with at most 64 lanes. With 128 bit
  registers this limits 64 bit types to 16 lanes.
- Operations beyond the standard, as in the sve library: `choose`,
  `mask_assign`, `compress`, `compress_store`, `splice`, `inclusive_scan`,
  `exclusive_scan`, `index_series`, `gather`, `reverse`, `interleave_even`,
  `interleave_odd`, `select_even`, `select_odd`, `lower_half`, `upper_half`,
  `swap_adjacent`, and `blend_adjacent`.

GCC turns `x * y + z` into one fused instruction for packs, as it does for
scalars. `-ffp-contract=off` prevents that for scalars, but not for packs: GCC
14.1 to 14.4, 15.1 to 15.3, 16.1, and 16.2 fuse operations on vectors of a fixed
length regardless of the flag
([bug 126932](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=126932), fixed on the
release branches in September 2026). With these versions and this flag the
results of packs and scalars can differ in the last bits.

Define `RVV_NO_FP_CONTRACT` together with `-ffp-contract=off` to prevent it for
packs as well: `+`, `-`, and `*` use intrinsics then, which GCC doesn't fuse.
Every fused operation becomes two instructions. Define it for the whole program,
and not without the flag, as the scalars are still fused then. It has no effect
on loops that GCC vectorizes itself.

The `where()` expressions of `std::experimental::simd` aren't provided, use
`choose` or `mask_assign`.

## Building and running the tests

On a RISC-V machine:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRVV_LENGTH=512
cmake --build build
ctest --test-dir build
```

On another Linux machine, cross-compiled and run with QEMU, which emulates every
vector length. This is what the CI does for 128, 256, 512, and 1024 bits; on
Ubuntu 24.04 it needs nothing but these packages:

```sh
sudo apt-get install cmake g++-14-riscv64-linux-gnu ninja-build qemu-user
cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DRVV_LENGTH=512 \
    -DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/toolchains/riscv64-linux-gnu-qemu.cmake
cmake --build build
ctest --test-dir build
```

Besides QEMU, the tests were run on the SiFive X280 cores (512 bits) of a
Tenstorrent Blackhole p150a card.

## License

Distributed under the
[Boost Software License, Version 1.0](http://www.boost.org/LICENSE_1_0.txt).

Parts of the library are adapted from [sve](https://github.com/TheHPXProject/sve),
Copyright (c) 2022 Srinivas Yadav, under the [MIT License](LICENSE_MIT.txt). The
files with adapted code say so at their top.
