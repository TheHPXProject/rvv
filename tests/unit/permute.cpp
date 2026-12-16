//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Shuffles with fixed patterns.

#include "utility.hpp"

template <typename V>
void test_shuffles(lanes_type<V> const& a, lanes_type<V> const& b)
{
    constexpr std::size_t size = V::size();
    V const x = load<V>(a);
    V const y = load<V>(b);

    check_lanes(reverse(x), [&](std::size_t i) { return a[size - 1 - i]; });
    check_lanes(lower_half(x, y),
        [&](std::size_t i) { return i % 2 == 0 ? a[i / 2] : b[i / 2]; });

    if constexpr (size % 2 == 0)
    {
        constexpr std::size_t half = size / 2;
        check_lanes(upper_half(x, y), [&](std::size_t i) {
            return i % 2 == 0 ? a[half + i / 2] : b[half + i / 2];
        });
        check_lanes(interleave_even(x, y),
            [&](std::size_t i) { return i % 2 == 0 ? a[i] : b[i - 1]; });
        check_lanes(interleave_odd(x, y),
            [&](std::size_t i) { return i % 2 == 0 ? a[i + 1] : b[i]; });
        check_lanes(select_even(x, y), [&](std::size_t i) {
            return i < half ? a[2 * i] : b[2 * (i - half)];
        });
        check_lanes(select_odd(x, y), [&](std::size_t i) {
            return i < half ? a[2 * i + 1] : b[2 * (i - half) + 1];
        });
    }

    auto const test_group = [&]<std::size_t G>(
                                std::integral_constant<std::size_t, G>) {
        if constexpr (G < size && size % (2 * G) == 0)
        {
            check_lanes(ex::swap_adjacent<G>(x),
                [&](std::size_t i) { return a[i ^ G]; });
            check_lanes(ex::blend_adjacent<G>(x, y),
                [&](std::size_t i) { return (i & G) != 0 ? b[i] : a[i]; });
        }
    };
    test_group(std::integral_constant<std::size_t, 1>{});
    test_group(std::integral_constant<std::size_t, 2>{});
    test_group(std::integral_constant<std::size_t, 4>{});
    test_group(std::integral_constant<std::size_t, 8>{});
    test_group(std::integral_constant<std::size_t, 16>{});
    test_group(std::integral_constant<std::size_t, 32>{});
}

int main()
{
    for_each_type([]<typename V>() {
        // distinct values in all lanes of both packs
        lanes_type<V> a{};
        lanes_type<V> b{};
        using T = typename V::value_type;
        for (std::size_t i = 0; i != V::size(); ++i)
        {
            a[i] = static_cast<T>(i);
            b[i] = static_cast<T>(V::size() + i);
        }
        test_shuffles<V>(a, b);
    });
    return report();
}
