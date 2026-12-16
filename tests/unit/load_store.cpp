//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Constructors, loads, stores, and access to single lanes.

#include "utility.hpp"

template <typename V>
void test_memory()
{
    using T = typename V::value_type;
    constexpr std::size_t size = V::size();

    static_assert(std::is_trivially_copyable_v<V>);
    static_assert(std::is_trivially_copyable_v<typename V::mask_type>);
    static_assert(ex::is_simd_v<V> && !ex::is_simd_mask_v<V>);
    static_assert(ex::is_simd_mask_v<typename V::mask_type>);
    static_assert(ex::is_abi_tag_v<typename V::abi_type>);
    static_assert(ex::memory_alignment_v<V> == std::bit_ceil(size * sizeof(T)));

    check_lanes(V(), [](std::size_t) { return T(0); });
    check_lanes(V(T(42)), [](std::size_t) { return T(42); });
    check_lanes(V::iota(), [](std::size_t i) { return static_cast<T>(i); });

    // loads and stores at any element, nothing around the lanes is written
    std::vector<T> source(size + 5);
    std::iota(source.begin(), source.end(), T(1));
    V const v(source.data() + 1, ex::element_aligned);
    check_lanes(v, [&](std::size_t i) { return source[i + 1]; });

    for (std::size_t count = 0; count <= size; ++count)
    {
        std::vector<T> dest(size + 2, T(99));
        if (count == size)
            v.copy_to(dest.data() + 1, ex::element_aligned);
        else
            v.partial_copy_to(dest.data() + 1, count);
        for (std::size_t i = 0; i != dest.size(); ++i)
        {
            CHECK(dest[i] == (i >= 1 && i <= count ? source[i] : T(99)));
        }
    }

    alignas(ex::memory_alignment_v<V>) T aligned[size];
    v.copy_to(aligned, ex::vector_aligned);
    check_lanes(V(aligned, ex::vector_aligned),
        [&](std::size_t i) { return source[i + 1]; });

    // a single lane
    CHECK(same<T>(v.first(), source[1]));
    CHECK(same<T>(v.last(), source[size]));
    for (std::size_t k = 0; k != size; ++k)
    {
        V w = v;
        w.set(k, T(77));
        check_lanes(
            w, [&](std::size_t i) { return i == k ? T(77) : source[i + 1]; });
    }
}

int main()
{
    for_each_type([]<typename V>() { test_memory<V>(); });
    return report();
}
