//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include <rvv/rvv.hpp>

int main()
{
    using pack = rvv::experimental::simd<float>;

    float const sum = reduce(pack(2.0f) * pack(3.0f));
    return sum == 6.0f * static_cast<float>(pack::size()) ? 0 : 1;
}
