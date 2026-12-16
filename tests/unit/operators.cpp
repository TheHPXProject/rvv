//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Arithmetic, bitwise operators, comparisons, and selecting lanes with a mask.

#include "utility.hpp"

template <typename V>
void test_operators(lanes_type<V> const& a, lanes_type<V> const& b)
{
    using T = typename V::value_type;

    // (the operations on integers wrap around)
    using U = typename std::conditional_t<std::is_integral_v<T>,
        std::type_identity<std::uint64_t>, std::type_identity<T>>::type;
    auto const u = [](T t) { return static_cast<U>(t); };

    V const x = load<V>(a);
    V const y = load<V>(b);

    check_lanes(+x, [&](std::size_t i) { return a[i]; });
    check_lanes(-y, [&](std::size_t i) { return -u(b[i]); });
    check_lanes(x + y, [&](std::size_t i) { return u(a[i]) + u(b[i]); });
    check_lanes(x - y, [&](std::size_t i) { return u(a[i]) - u(b[i]); });
    check_lanes(x * y, [&](std::size_t i) { return u(a[i]) * u(b[i]); });

    // (except the one quotient that overflows)
    if (std::is_floating_point_v<T> || a.back() >= T(-5))
        check_lanes(x / y, [&](std::size_t i) { return a[i] / b[i]; });

    V z = x;
    check_lanes(z++, [&](std::size_t i) { return a[i]; });
    check_lanes(z, [&](std::size_t i) { return u(a[i]) + U(1); });
    z = x;
    check_lanes(z--, [&](std::size_t i) { return a[i]; });
    check_lanes(z, [&](std::size_t i) { return u(a[i]) - U(1); });
    z = x;
    z += y;
    check_lanes(z, [&](std::size_t i) { return u(a[i]) + u(b[i]); });
    z = x;
    z -= y;
    check_lanes(z, [&](std::size_t i) { return u(a[i]) - u(b[i]); });
    z = x;
    z *= y;
    check_lanes(z, [&](std::size_t i) { return u(a[i]) * u(b[i]); });

    if constexpr (std::is_integral_v<T>)
    {
        check_lanes(x & y, [&](std::size_t i) { return a[i] & b[i]; });
        check_lanes(x | y, [&](std::size_t i) { return a[i] | b[i]; });
        check_lanes(x ^ y, [&](std::size_t i) { return a[i] ^ b[i]; });
        z = x;
        z ^= y;
        check_lanes(z, [&](std::size_t i) { return a[i] ^ b[i]; });
    }

    check_mask(x == y, [&](std::size_t i) { return a[i] == b[i]; });
    check_mask(x != y, [&](std::size_t i) { return a[i] != b[i]; });
    check_mask(x < y, [&](std::size_t i) { return a[i] < b[i]; });
    check_mask(x <= y, [&](std::size_t i) { return a[i] <= b[i]; });
    check_mask(x > y, [&](std::size_t i) { return a[i] > b[i]; });
    check_mask(x >= y, [&](std::size_t i) { return a[i] >= b[i]; });

    // lane selection
    auto const msk = x < y;
    check_lanes(ex::choose(msk, x, y),
        [&](std::size_t i) { return a[i] < b[i] ? a[i] : b[i]; });
    z = y;
    ex::mask_assign(msk, z, x);
    check_lanes(z, [&](std::size_t i) { return a[i] < b[i] ? a[i] : b[i]; });
}

int main()
{
    for_each_type([]<typename V>() {
        for (std::size_t seed = 0; seed != 4; ++seed)
        {
            lanes_type<V> a{};
            lanes_type<V> b{};
            make_lanes<V>(a, b, seed);
            test_operators<V>(a, b);
        }
    });
    return report();
}
