//  Copyright (c) 2022 Srinivas Yadav
//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0 AND MIT
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
//  Parts are adapted from https://github.com/TheHPXProject/sve, under the MIT
//  License. (See file LICENSE_MIT.txt or https://opensource.org/license/mit)

// A radix-2 Fourier transform, with scalars and with packs.

#include <rvv/rvv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <vector>

namespace ex = rvv::experimental;

template <typename T>
struct signal
{
    std::vector<T> re;
    std::vector<T> im;
};

// the factors of all stages, one stage after the other (1 + 2 + 4 + ...)
template <typename T>
signal<T> make_twiddles(std::size_t const n)
{
    signal<T> w;
    for (std::size_t half = 1; half < n; half *= 2)
    {
        for (std::size_t j = 0; j != half; ++j)
        {
            double const angle = -std::numbers::pi * static_cast<double>(j) /
                static_cast<double>(half);
            w.re.push_back(static_cast<T>(std::cos(angle)));
            w.im.push_back(static_cast<T>(std::sin(angle)));
        }
    }
    return w;
}

template <typename T>
void reorder(signal<T>& s)
{
    std::size_t const n = s.re.size();
    for (std::size_t i = 1, j = 0; i != n; ++i)
    {
        std::size_t bit = n / 2;
        for (; (j & bit) != 0; bit /= 2)
            j ^= bit;
        j ^= bit;
        if (i < j)
        {
            std::swap(s.re[i], s.re[j]);
            std::swap(s.im[i], s.im[j]);
        }
    }
}

// the butterflies of one block, with elements of type V
template <typename V, typename T>
void butterflies(T* re, T* im, T const* w_re, T const* w_im,
    std::size_t const half, std::size_t const step)
{
    auto const load = [](T const* p) {
        if constexpr (std::is_same_v<V, T>)
            return *p;
        else
            return V(p, ex::element_aligned);
    };
    auto const store = [](V const& v, T* p) {
        if constexpr (std::is_same_v<V, T>)
            *p = v;
        else
            v.copy_to(p, ex::element_aligned);
    };

    for (std::size_t j = 0; j != half; j += step)
    {
        V const wr = load(w_re + j);
        V const wi = load(w_im + j);
        V const ar = load(re + j);
        V const ai = load(im + j);
        V const br = load(re + half + j);
        V const bi = load(im + half + j);
        V const tr = br * wr - bi * wi;
        V const ti = br * wi + bi * wr;
        store(ar + tr, re + j);
        store(ai + ti, im + j);
        store(ar - tr, re + half + j);
        store(ai - ti, im + half + j);
    }
}

template <bool Packs, typename T>
void fft(signal<T>& s, signal<T> const& w)
{
    using pack = ex::native_simd<T>;

    std::size_t const n = s.re.size();
    reorder(s);
    for (std::size_t half = 1; half < n; half *= 2)
    {
        T const* const w_re = w.re.data() + (half - 1);
        T const* const w_im = w.im.data() + (half - 1);
        for (std::size_t i = 0; i != n; i += 2 * half)
        {
            T* const re = s.re.data() + i;
            T* const im = s.im.data() + i;
            if (Packs && half >= pack::size())
                butterflies<pack>(re, im, w_re, w_im, half, pack::size());
            else
                butterflies<T>(re, im, w_re, w_im, half, 1);
        }
    }
}

template <typename T>
bool test(char const* name, std::size_t const n)
{
    signal<T> input{std::vector<T>(n), std::vector<T>(n)};
    for (std::size_t i = 0; i != n; ++i)
        input.re[i] = static_cast<T>(std::sin(0.1 * static_cast<double>(i)));
    signal<T> const w = make_twiddles<T>(n);

    auto const measure = [&](auto transform, signal<T>& result) {
        double best = 1e30;
        for (int i = 0; i != 10; ++i)
        {
            result = input;
            auto const start = std::chrono::steady_clock::now();
            transform(result);
            std::chrono::duration<double, std::micro> const elapsed =
                std::chrono::steady_clock::now() - start;
            best = (std::min) (best, elapsed.count());
        }
        return best;
    };

    signal<T> scalar;
    signal<T> packs;
    double const t1 = measure([&](signal<T>& s) { fft<false>(s, w); }, scalar);
    double const t2 = measure([&](signal<T>& s) { fft<true>(s, w); }, packs);
    std::cout << name << ", " << n << " points: scalar " << t1
              << " us, packs of " << ex::native_simd<T>::size() << " " << t2
              << " us, speedup " << t1 / t2 << "\n";

    // (the compiler may fuse multiplications and additions differently)
    double const tolerance = std::is_same_v<T, float> ? 1e-2 : 1e-9;
    for (std::size_t i = 0; i != n; ++i)
    {
        if (std::abs(scalar.re[i] - packs.re[i]) > tolerance ||
            std::abs(scalar.im[i] - packs.im[i]) > tolerance)
        {
            std::cout << "different results for point " << i << "\n";
            return false;
        }
    }
    return true;
}

int main()
{
    bool ok = true;
    for (std::size_t const n : {1024, 65536})
    {
        ok = test<float>("float", n) && ok;
        ok = test<double>("double", n) && ok;
    }
    return ok ? 0 : 1;
}
