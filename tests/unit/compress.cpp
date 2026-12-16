//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Moving the lanes selected by a mask: compress, compress_store, and splice.

#include "utility.hpp"

#include <random>

template <typename V>
void test_compress(std::uint64_t const pattern)
{
    using T = typename V::value_type;
    constexpr std::size_t size = V::size();

    lanes_type<V> a{};
    lanes_type<V> b{};
    std::vector<T> selected;
    std::vector<T> spliced;
    auto const msk = V::mask_type::from_ullong(pattern);
    int const first = find_first_set(msk);
    int const last = find_last_set(msk);
    for (std::size_t i = 0; i != size; ++i)
    {
        a[i] = static_cast<T>(i + 1);
        b[i] = static_cast<T>(i + 65);
        if (((pattern >> i) & 1) != 0)
            selected.push_back(a[i]);
        if (first >= 0 && static_cast<int>(i) >= first &&
            static_cast<int>(i) <= last)
        {
            spliced.push_back(a[i]);
        }
    }
    spliced.insert(spliced.end(), b.begin(), b.end());

    V const x = load<V>(a);
    check_lanes(compress(x, msk), [&](std::size_t i) {
        return i < selected.size() ? selected[i] : T(0);
    });
    check_lanes(
        splice(msk, x, load<V>(b)), [&](std::size_t i) { return spliced[i]; });

    // nothing after the selected lanes is written
    std::vector<T> dest(size + 1, T(99));
    CHECK_EQ(compress_store(x, msk, dest.data()), selected.size());
    for (std::size_t i = 0; i != dest.size(); ++i)
        CHECK(dest[i] == (i < selected.size() ? selected[i] : T(99)));
}

int main()
{
    for_each_type([]<typename V>() {
        test_compress<V>(0);
        test_compress<V>(~std::uint64_t(0));
        test_compress<V>(1);
        test_compress<V>(std::uint64_t(1) << (V::size() - 1));

        std::mt19937_64 gen(42);
        for (int i = 0; i != 20; ++i)
            test_compress<V>(gen());
    });
    return report();
}
