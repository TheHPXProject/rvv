//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Reductions of a pack to a value.

#include "utility.hpp"

template <typename V>
void test_reductions(lanes_type<V> const& a)
{
    using T = typename V::value_type;

    // (small whole numbers: the sums are exact in any order)
    V const x = load<V>(a);
    T const sum = std::accumulate(a.begin(), a.end(), T(0),
        [](T l, T r) { return static_cast<T>(l + r); });
    CHECK(same<T>(x.sum(), sum));
    CHECK(same<T>(x.addv(), sum));
    CHECK(same<T>(ex::reduce(x), sum));
    CHECK(same<T>(ex::reduce(x, std::plus<T>{}), sum));
    CHECK(same<T>((x.min)(), *std::min_element(a.begin(), a.end())));
    CHECK(same<T>((x.max)(), *std::max_element(a.begin(), a.end())));

    auto const maximum = [](auto l, auto r) { return l < r ? r : l; };
    CHECK(
        same<T>(ex::reduce(x, maximum), *std::max_element(a.begin(), a.end())));

    // not 0, even though the reduction has no initial value
    V two(T(1));
    two.set(V::size() - 1, T(2));
    CHECK(same<T>(ex::reduce(two, std::multiplies<>{}), T(2)));
}

int main()
{
    for_each_type([]<typename V>() {
        lanes_type<V> a{};
        lanes_type<V> b{};
        make_lanes<V>(a, b, 0);
        test_reductions<V>(a);
    });
    return report();
}
