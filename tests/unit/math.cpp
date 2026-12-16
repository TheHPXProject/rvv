//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// min, max, abs, sqrt, fma, and copysign.

#include "utility.hpp"

template <typename V>
void test_math(lanes_type<V> const& a, lanes_type<V> const& b)
{
    using T = typename V::value_type;

    // (the operations on integers wrap around)
    using U = typename std::conditional_t<std::is_integral_v<T>,
        std::type_identity<std::uint64_t>, std::type_identity<T>>::type;
    auto const u = [](T t) { return static_cast<U>(t); };

    V const x = load<V>(a);
    V const y = load<V>(b);

    // the same results as the scalar functions, also for NaN and -0.0
    check_lanes((ex::min) (x, y),
        [&](std::size_t i) { return (std::min) (a[i], b[i]); });
    check_lanes((ex::max) (x, y),
        [&](std::size_t i) { return (std::max) (a[i], b[i]); });

    check_lanes(abs(x), [&](std::size_t i) {
        if constexpr (std::is_floating_point_v<T>)
            return std::abs(a[i]);
        else
            return a[i] < T(0) ? U(0) - u(a[i]) : u(a[i]);
    });
    if constexpr (std::is_floating_point_v<T>)
    {
        check_lanes(sqrt(y), [&](std::size_t i) { return std::sqrt(b[i]); });
        check_lanes(fma(x, y, y),
            [&](std::size_t i) { return std::fma(a[i], b[i], b[i]); });
        check_lanes(copysign(y, x),
            [&](std::size_t i) { return std::copysign(b[i], a[i]); });
    }
    else
    {
        check_lanes(fma(x, y, y),
            [&](std::size_t i) { return u(a[i]) * u(b[i]) + u(b[i]); });
    }
}

int main()
{
    for_each_type([]<typename V>() {
        for (std::size_t seed = 0; seed != 4; ++seed)
        {
            lanes_type<V> a{};
            lanes_type<V> b{};
            make_lanes<V>(a, b, seed);
            test_math<V>(a, b);
        }
    });
    return report();
}
