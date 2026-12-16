//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// inclusive_scan and exclusive_scan, also with operations other than addition
// and with an operation that isn't commutative.

#include "utility.hpp"

template <typename V, typename Op>
void test_scan(lanes_type<V> const& a, Op op, typename V::value_type init)
{
    using T = typename V::value_type;
    auto const scalar_op = [&](T l, T r) { return static_cast<T>(op(l, r)); };

    lanes_type<V> inclusive{};
    lanes_type<V> exclusive{};
    std::inclusive_scan(a.begin(), a.end(), inclusive.begin(), scalar_op);
    std::exclusive_scan(a.begin(), a.end(), exclusive.begin(), init, scalar_op);

    V const x = load<V>(a);
    check_lanes(
        inclusive_scan(x, op), [&](std::size_t i) { return inclusive[i]; });
    check_lanes(exclusive_scan(x, op, init),
        [&](std::size_t i) { return exclusive[i]; });
}

template <typename V>
void test_scans()
{
    using T = typename V::value_type;
    lanes_type<V> a{};
    for (std::size_t i = 0; i != V::size(); ++i)
        a[i] = static_cast<T>((i * 7) % 5);

    test_scan<V>(a, [](auto l, auto r) { return l + r; }, T(1));
    test_scan<V>(a, [](auto l, auto) { return l; }, T(3));
    test_scan<V>(a, [](auto, auto r) { return r; }, T(3));
    test_scan<V>(
        a,
        [](auto l, auto r) {
            using std::max;
            return max(l, r);
        },
        T(2));
    if constexpr (std::is_unsigned_v<T>)
        test_scan<V>(a, [](auto l, auto r) { return l ^ r; }, T(5));

    // the defaults: addition, zero
    lanes_type<V> sums{};
    std::exclusive_scan(a.begin(), a.end(), sums.begin(), T(0));
    check_lanes(
        exclusive_scan(load<V>(a)), [&](std::size_t i) { return sums[i]; });
}

int main()
{
    for_each_type([]<typename V>() { test_scans<V>(); });
    return report();
}
