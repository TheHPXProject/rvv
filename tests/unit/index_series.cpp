//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// index_series(base, step).

#include "utility.hpp"

int main()
{
    for_each_type([]<typename V>() {
        using T = typename V::value_type;
        using abi = typename V::abi_type;
        check_lanes(ex::index_series<T, abi>(T(5), T(2)),
            [](std::size_t i) { return static_cast<T>(5 + 2 * i); });
        check_lanes(ex::index_series<T, abi>(T(3), T(0)),
            [](std::size_t) { return T(3); });
    });
    return report();
}
