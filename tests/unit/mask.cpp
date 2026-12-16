//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Masks: logical operations, single lanes, reductions, conversion to bits.

#include "utility.hpp"

#include <sstream>
#include <string>

template <typename V>
void test_masks()
{
    using mask = typename V::mask_type;
    constexpr std::size_t size = V::size();

    check_mask(mask(), [](std::size_t) { return false; });
    check_mask(mask(true), [](std::size_t) { return true; });

    std::uint64_t const p = 0x0123456789abcdef;
    std::uint64_t const q = 0xa5a5f00f3cc35a5a;
    auto const bit = [](std::uint64_t bits, std::size_t i) {
        return ((bits >> i) & 1) != 0;
    };

    mask const x = mask::from_ullong(p);
    mask const y = mask::from_ullong(q);
    check_mask(x, [&](std::size_t i) { return bit(p, i); });
    check_mask(!x, [&](std::size_t i) { return !bit(p, i); });
    check_mask(x && y, [&](std::size_t i) { return bit(p & q, i); });
    check_mask(x || y, [&](std::size_t i) { return bit(p | q, i); });
    check_mask(x & y, [&](std::size_t i) { return bit(p & q, i); });
    check_mask(x | y, [&](std::size_t i) { return bit(p | q, i); });
    check_mask(x ^ y, [&](std::size_t i) { return bit(p ^ q, i); });
    check_mask(x == y, [&](std::size_t i) { return !bit(p ^ q, i); });
    check_mask(x != y, [&](std::size_t i) { return bit(p ^ q, i); });

    mask z = x;
    z &= y;
    check_mask(z, [&](std::size_t i) { return bit(p & q, i); });
    z |= x;
    check_mask(z, [&](std::size_t i) { return bit(p, i); });
    z ^= y;
    check_mask(z, [&](std::size_t i) { return bit(p ^ q, i); });

    for (std::size_t k = 0; k != size; ++k)
    {
        mask w = x;
        w.set(k, !x[k]);
        check_mask(w, [&](std::size_t i) { return bit(p, i) != (i == k); });
    }
}

void test_output()
{
    std::ostringstream os;
    os << ex::fixed_size_simd<std::int8_t, 4>::iota();
    CHECK_EQ(os.str(), std::string("( 0 1 2 3 )"));

    os.str("");
    os << ex::fixed_size_simd<int, 4>::mask_type::from_ullong(5);
    CHECK_EQ(os.str(), std::string("( 1 0 1 0 )"));
}

int main()
{
    for_each_type([]<typename V>() { test_masks<V>(); });
    test_output();
    return report();
}
