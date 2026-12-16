//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The tests compare each operation with the same one on the single lanes, for
// all element types, and for packs using a part of a vector register, a whole
// one, and groups of them.

#pragma once

#include <rvv/rvv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace ex = rvv::experimental;

inline int failures = 0;

// (not assert: the tests have to work in release builds)
#define CHECK(...)                                                             \
    do                                                                         \
    {                                                                          \
        if (!(__VA_ARGS__) && ++failures <= 20)                                \
        {                                                                      \
            std::cout << __FILE__ << ":" << __LINE__ << ": " << __func__       \
                      << ": failed: " << #__VA_ARGS__ << " ["                  \
                      << __PRETTY_FUNCTION__ << "]\n";                         \
        }                                                                      \
    } while (false)

#define CHECK_EQ(...) CHECK(equal(__VA_ARGS__))

template <typename T, typename U>
bool equal(T const& lhs, U const& rhs)
{
    return lhs == rhs;
}

template <typename V>
using lanes_type = std::array<typename V::value_type, V::size()>;

// the same value, where all NaNs are the same and -0.0 differs from +0.0
template <typename T>
bool same(T lhs, T rhs)
{
    if constexpr (std::is_floating_point_v<T>)
    {
        return (std::isnan(lhs) && std::isnan(rhs)) ||
            (lhs == rhs && std::signbit(lhs) == std::signbit(rhs));
    }
    else
    {
        return lhs == rhs;
    }
}

template <typename V>
V load(lanes_type<V> const& lanes)
{
    return V(lanes.data(), ex::element_aligned);
}

// lane i of v is f(i)
template <typename V, typename F>
void check_lanes(V const& v, F&& f)
{
    using T = typename V::value_type;
    lanes_type<V> lanes{};
    v.copy_to(lanes.data(), ex::element_aligned);
    for (std::size_t i = 0; i != V::size(); ++i)
    {
        CHECK(same(lanes[i], static_cast<T>(f(i))));
        CHECK(same(v[i], lanes[i]));
    }
}

template <typename Mask, typename F>
void check_mask(Mask const& msk, F&& f)
{
    int count = 0;
    int first = -1;
    int last = -1;
    std::uint64_t bits = 0;
    for (std::size_t i = 0; i != Mask::size(); ++i)
    {
        bool const expected = f(i);
        CHECK_EQ(msk[i], expected);
        if (expected)
        {
            bits |= std::uint64_t(1) << i;
            first = first < 0 ? static_cast<int>(i) : first;
            last = static_cast<int>(i);
            ++count;
        }
    }
    int const size = static_cast<int>(Mask::size());
    CHECK_EQ(msk.to_ullong(), bits);
    CHECK_EQ(popcount(msk), count);
    CHECK_EQ(find_first_set(msk), first);
    CHECK_EQ(find_last_set(msk), last);
    CHECK_EQ(all_of(msk), count == size);
    CHECK_EQ(any_of(msk), count != 0);
    CHECK_EQ(none_of(msk), count == 0);
    CHECK_EQ(some_of(msk), count != 0 && count != size);
}

// values for the lanes: small ones of both signs, with equal lanes in both
// packs, and the limits of the type
template <typename V>
void make_lanes(lanes_type<V>& a, lanes_type<V>& b, std::size_t const seed)
{
    using T = typename V::value_type;
    using limits = std::numeric_limits<T>;
    for (std::size_t i = 0; i != V::size(); ++i)
    {
        std::size_t const k = i * 7 + seed * 13;
        a[i] = static_cast<T>(static_cast<int>(k % 11) - 5);
        b[i] = static_cast<T>(static_cast<int>(k % 5) + 1);
        if (k % 9 == 0)
            b[i] = a[i] == T(0) ? T(1) : a[i];
    }
    if (seed == 1)
    {
        a[0] = (limits::max) ();
        a[V::size() - 1] = limits::lowest();
    }
    if constexpr (std::is_floating_point_v<T>)
    {
        if (seed == 2)
        {
            a[0] = limits::quiet_NaN();
            b[1] = limits::quiet_NaN();
            a[2] = -T(0);
            b[2] = T(0);
        }
        if (seed == 3)
        {
            a[2] = T(0);
            b[2] = -T(0);
            a[0] = limits::infinity();
        }
    }
}

// call f.operator()<V>() for the native pack of T and packs of fixed sizes
template <typename T, typename F>
void for_each_pack(F&& f)
{
    using native = ex::native_simd<T>;
    static_assert(native::size() ==
        (std::min) (std::size_t(64),
            static_cast<std::size_t>(__riscv_v_fixed_vlen) / 8 / sizeof(T)));
    if constexpr (native::size() >= 3)
        f.template operator()<native>();

    auto const fixed_size = [&]<std::size_t N>(
                                std::integral_constant<std::size_t, N>) {
        if constexpr (N <=
            static_cast<std::size_t>(ex::simd_abi::max_fixed_size<T>))
        {
            using pack = ex::fixed_size_simd<T, N>;
            static_assert(pack::size() == N);
            f.template operator()<pack>();
        }
    };
    fixed_size(std::integral_constant<std::size_t, 3>{});
    fixed_size(std::integral_constant<std::size_t, 4>{});
    fixed_size(std::integral_constant<std::size_t, 6>{});
    fixed_size(std::integral_constant<std::size_t, 8>{});
    fixed_size(std::integral_constant<std::size_t, 16>{});
    fixed_size(std::integral_constant<std::size_t, 32>{});
    fixed_size(std::integral_constant<std::size_t, 64>{});
}

template <typename F>
void for_each_integer_pack(F&& f)
{
    for_each_pack<std::int8_t>(f);
    for_each_pack<std::uint8_t>(f);
    for_each_pack<std::int16_t>(f);
    for_each_pack<std::uint16_t>(f);
    for_each_pack<std::int32_t>(f);
    for_each_pack<std::uint32_t>(f);
    for_each_pack<std::int64_t>(f);
    for_each_pack<std::uint64_t>(f);

    // types of the same representation as the ones above
    for_each_pack<char>(f);
    for_each_pack<char32_t>(f);
    for_each_pack<long long>(f);
    for_each_pack<unsigned long long>(f);
}

template <typename F>
void for_each_floating_point_pack(F&& f)
{
    for_each_pack<float>(f);
    for_each_pack<double>(f);
}

template <typename F>
void for_each_type(F&& f)
{
    for_each_integer_pack(f);
    for_each_floating_point_pack(f);
}

inline int report()
{
    if (failures != 0)
        std::cout << failures << " checks failed\n";
    return failures == 0 ? 0 : 1;
}
