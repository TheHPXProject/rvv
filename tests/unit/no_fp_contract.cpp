//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// With RVV_NO_FP_CONTRACT multiplications and additions aren't fused, not even
// by the versions of GCC that ignore -ffp-contract=off for vectors.

#include "utility.hpp"

// f(x, y, z) is the same value for all lanes. Every call has operands of its
// own (volatile), as GCC fuses only products that are used once.
template <typename V, typename F>
void test_contract(F&& f, typename V::value_type const expected)
{
    using T = typename V::value_type;

    // (1 + e) * (1 - e) is 1 - e * e, which is rounded to 1. A fused operation
    // doesn't round it.
    T const e = std::numeric_limits<T>::epsilon();
    T volatile const a = T(1) + e;
    T volatile const b = T(1) - e;
    T volatile const c = T(1);
    check_lanes(f(V(a), V(b), V(c)), [&](std::size_t) { return expected; });
}

int main()
{
    for_each_floating_point_pack([]<typename V>() {
        using T = typename V::value_type;

        test_contract<V>([](V x, V y, V z) { return x * y - z; }, T(0));
        test_contract<V>([](V x, V y, V z) { return z - x * y; }, T(0));
        test_contract<V>([](V x, V y, V z) { return x * y + (-z); }, T(0));
        test_contract<V>(
            [](V x, V y, V z) {
                z -= x * y;
                return z;
            },
            T(0));
        test_contract<V>(
            [](V x, V y, V z) {
                V sum = -z;
                sum += x * y;
                return sum;
            },
            T(0));

        // fma() is always fused
        T const e = std::numeric_limits<T>::epsilon();
        test_contract<V>(
            [](V x, V y, V z) { return fma(x, y, -z); }, -e * e);
    });
    return report();
}
