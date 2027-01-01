//  Copyright (c) 2022 Srinivas Yadav
//  Copyright (c) 2026 TheHPXProject
//
//  SPDX-License-Identifier: BSL-1.0 AND MIT
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
//
//  Parts are adapted from https://github.com/TheHPXProject/sve, under the MIT
//  License. (See file LICENSE_MIT.txt or https://opensource.org/license/mit)

// rvv::experimental::simd: the interface of std::experimental::simd (the
// Parallelism TS 2, without where()) for the RISC-V vector extension (RVV 1.0),
// on top of its C intrinsics.
//
// The vector length of RVV is chosen by the hardware, and its intrinsic types
// have no size known to the compiler. Packs need one: the code is compiled for
// one vector length (-mrvv-vector-bits=zvl, which makes the compiler define
// __riscv_v_fixed_vlen), and doesn't run correctly on hardware with another.
//
// RVV 0.7.1, the draft that some processors implement, is supported as well
// (-march=rv64gc_xtheadvector). Code for one doesn't run on the other.
//
// A pack is held in a group of 1, 2, 4, or 8 vector registers (LMUL), the
// smallest one its lanes fit into. Native packs fill one register, but have at
// most 64 lanes (the lanes of a mask are the bits of a std::uint64_t in
// to_ullong and from_ullong). Lanes of a register beyond the size of the pack
// have unspecified values, no operation looks at them.

#pragma once

#if !defined(__riscv_vector)
#error                                                                         \
    "rvv needs a compiler targeting the RISC-V vector extension (for instance -march=rv64gcv)"
#endif
#if !defined(__riscv_v_fixed_vlen)
#error                                                                         \
    "rvv needs a fixed vector length: compile with -mrvv-vector-bits=zvl and the vector length of the hardware in -march or -mcpu (for instance -march=rv64gcv_zvl512b)"
#endif

// The version of the library, the same as in CMakeLists.txt. 0.1.0 doesn't
// have these macros.
#define RVV_VERSION_MAJOR 0
#define RVV_VERSION_MINOR 2
#define RVV_VERSION_PATCH 0

#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <ostream>
#include <type_traits>
#include <utility>

#define RVV_FORCEINLINE inline __attribute__((always_inline))

namespace rvv::experimental {

    namespace detail {

#if defined(RVV_LEN)
        // (defined by the CMake target if RVV_LENGTH was given)
        static_assert(RVV_LEN == __riscv_v_fixed_vlen,
            "the compiler's flags select a vector length other than the one "
            "rvv "
            "was configured for (RVV_LENGTH)");
#endif

        // the length of a vector register, in bits
        inline constexpr std::size_t rvv_register_bits = __riscv_v_fixed_vlen;

        // the lanes of a mask have to fit into a std::uint64_t
        inline constexpr std::size_t rvv_max_lanes = 64;

        template <typename T>
        inline constexpr std::size_t rvv_native_lanes =
            (std::min) (rvv_max_lanes, rvv_register_bits / (8 * sizeof(T)));

        // at most eight registers are used as a group
        template <typename T>
        inline constexpr std::size_t rvv_max_fixed_lanes =
            (std::min) (rvv_max_lanes, 8 * rvv_register_bits / (8 * sizeof(T)));

        // the number of registers (LMUL) for the given number of lanes
        template <typename T>
        constexpr std::size_t rvv_group_size(std::size_t const lanes) noexcept
        {
            return std::bit_ceil(
                (8 * sizeof(T) * lanes + rvv_register_bits - 1) /
                rvv_register_bits);
        }

        // Use this for every vector length that isn't a constant. GCC 14.2 may
        // place the result of vcpop.m or vfirst.m in the register that held the
        // vector length of this same instruction. If the result is the vector
        // length of the next instruction, the vsetvl pass then takes the two
        // lengths for equal and leaves out the vsetvli between them: the
        // instruction runs with the old length (a store writes too many lanes).
        // It gets this right if another instruction has modified the register.
        RVV_FORCEINLINE std::size_t rvv_length(std::size_t vl) noexcept
        {
            if (!__builtin_constant_p(vl))
            {
                __asm__("" : "+r"(vl));
            }
            return vl;
        }

        // RVV 0.7.1 (the draft that for instance the XuanTie C920 cores have,
        // GCC calls it xtheadvector) differs from RVV 1.0 in three ways that
        // matter here:
        // - lane i of a mask is bit i * SEW / LMUL of the register, not bit i,
        // - the lanes after the vector length are set to zero, the intrinsics
        //   ending in _tu don't keep them,
        // - moving a lane to an integer register doesn't extend its sign.
#if defined(__riscv_xtheadvector)
        inline constexpr bool rvv_draft_0_7 = true;
        static_assert(rvv_register_bits == 128,
            "rvv supports RVV 0.7.1 for registers of 128 bits only");
#else
        inline constexpr bool rvv_draft_0_7 = false;
#endif

        ////////////////////////////////////////////////////////////////////////
        // The type the intrinsics use for lanes of type T: there are distinct
        // types of the same representation (long and long long, char and signed
        // char, ...), but intrinsics for the fixed width types only.
        template <std::size_t Size, bool Signed>
        struct rvv_integer;

        template <>
        struct rvv_integer<1, true>
        {
            using type = std::int8_t;
        };
        template <>
        struct rvv_integer<1, false>
        {
            using type = std::uint8_t;
        };
        template <>
        struct rvv_integer<2, true>
        {
            using type = std::int16_t;
        };
        template <>
        struct rvv_integer<2, false>
        {
            using type = std::uint16_t;
        };
        template <>
        struct rvv_integer<4, true>
        {
            using type = std::int32_t;
        };
        template <>
        struct rvv_integer<4, false>
        {
            using type = std::uint32_t;
        };
        template <>
        struct rvv_integer<8, true>
        {
            using type = std::int64_t;
        };
        template <>
        struct rvv_integer<8, false>
        {
            using type = std::uint64_t;
        };

        template <typename T>
        struct rvv_element : rvv_integer<sizeof(T), std::is_signed_v<T>>
        {
        };
        template <>
        struct rvv_element<float>
        {
            using type = float;
        };
        template <>
        struct rvv_element<double>
        {
            using type = double;
        };

        template <typename T>
        using rvv_element_t = typename rvv_element<T>::type;

        ////////////////////////////////////////////////////////////////////////
        // A mask register from and to an integer that has lane i in bit i,
        // Ratio is the number of register bits for each lane (SEW / LMUL)
#if defined(__riscv_xtheadvector)
        // the lowest Width bits of every group of Distance bits
        template <std::size_t Width, std::size_t Distance>
        inline constexpr std::uint64_t rvv_bit_groups = [] {
            std::uint64_t bits = 0;
            for (std::size_t i = 0; i < 64; i += Distance)
                bits |= (~std::uint64_t(0) >> (64 - Width)) << i;
            return bits;
        }();

        // bit i of the lowest 64 / Ratio bits moves to bit i * Ratio
        template <std::size_t Ratio, std::size_t Width = 32 / Ratio>
        constexpr std::uint64_t rvv_spread_bits(
            std::uint64_t const bits) noexcept
        {
            if constexpr (Width == 0)
                return bits;
            else
                return rvv_spread_bits<Ratio, Width / 2>(
                    (bits | (bits << (Width * (Ratio - 1)))) &
                    rvv_bit_groups<Width, Width * Ratio>);
        }

        // bit i * Ratio moves to bit i, the bits between them have to be zero
        template <std::size_t Ratio, std::size_t Width = 1>
        constexpr std::uint64_t rvv_compact_bits(
            std::uint64_t const bits) noexcept
        {
            if constexpr (Width * Ratio == 64)
                return bits;
            else
                return rvv_compact_bits<Ratio, 2 * Width>(
                    (bits | (bits >> (Width * (Ratio - 1)))) &
                    rvv_bit_groups<2 * Width, 2 * Width * Ratio>);
        }

        // the register has two parts of 64 bits, each with 64 / Ratio lanes
        // (the lower part has all lanes of a pack if Ratio is one)
        template <std::size_t Ratio>
        RVV_FORCEINLINE vuint64m1_t rvv_mask_from_bits(
            std::uint64_t const bits) noexcept
        {
            constexpr std::size_t lanes = 64 / Ratio;
            constexpr std::uint64_t part = ~std::uint64_t(0) >> (64 - lanes);
            std::uint64_t upper = 0;
            if constexpr (lanes != 64)
                upper = (bits >> lanes) & part;
            return __riscv_vslide1up_vx_u64m1(
                __riscv_vmv_s_x_u64m1(rvv_spread_bits<Ratio>(upper), 1),
                rvv_spread_bits<Ratio>(bits & part), 2);
        }

        template <std::size_t Ratio>
        RVV_FORCEINLINE std::uint64_t rvv_mask_to_bits(
            vuint64m1_t const msk) noexcept
        {
            constexpr std::size_t lanes = 64 / Ratio;
            constexpr std::uint64_t used = rvv_bit_groups<1, Ratio>;
            std::uint64_t bits =
                rvv_compact_bits<Ratio>(__riscv_vmv_x_s_u64m1_u64(msk) & used);
            if constexpr (lanes != 64)
            {
                std::uint64_t const upper = __riscv_vmv_x_s_u64m1_u64(
                    __riscv_vslidedown_vx_u64m1(msk, 1, 2));
                bits |= rvv_compact_bits<Ratio>(upper & used) << lanes;
            }
            return bits;
        }
#else
        template <std::size_t Ratio>
        RVV_FORCEINLINE vuint64m1_t rvv_mask_from_bits(
            std::uint64_t const bits) noexcept
        {
            return __riscv_vmv_s_x_u64m1(bits, 1);
        }

        template <std::size_t Ratio>
        RVV_FORCEINLINE std::uint64_t rvv_mask_to_bits(
            vuint64m1_t const msk) noexcept
        {
            return __riscv_vmv_x_s_u64m1_u64(msk);
        }
#endif

        ////////////////////////////////////////////////////////////////////////
        // The register types and those intrinsics that aren't overloaded on
        // their arguments: rvv_registers<Element, LMUL> for lanes,
        // rvv_mask_registers<Ratio> for masks (one bit for each lane, Ratio is
        // the number of register bits for each lane, SEW / LMUL).
        template <typename Element, std::size_t Lmul>
        struct rvv_registers;

        template <std::size_t Ratio>
        struct rvv_mask_registers;

#define RVV_FIXED_BITS(bits) __attribute__((riscv_rvv_vector_bits(bits)))

#define RVV_REGISTERS(element, vector, suffix, sew, lmul, broadcast_)          \
    template <>                                                                \
    struct rvv_registers<element, lmul>                                        \
    {                                                                          \
        typedef vector##m##lmul##_t type RVV_FIXED_BITS(                       \
            __riscv_v_fixed_vlen* lmul);                                       \
                                                                               \
        static RVV_FORCEINLINE type load(                                      \
            element const* ptr, std::size_t const vl) noexcept                 \
        {                                                                      \
            return __riscv_vle##sew##_v_##suffix##m##lmul(ptr, vl);            \
        }                                                                      \
        static RVV_FORCEINLINE void store(                                     \
            element* ptr, type const value, std::size_t const vl) noexcept     \
        {                                                                      \
            __riscv_vse##sew##_v_##suffix##m##lmul(ptr, value, vl);            \
        }                                                                      \
        static RVV_FORCEINLINE type broadcast(                                 \
            element const value, std::size_t const vl) noexcept                \
        {                                                                      \
            return __riscv_##broadcast_##_##suffix##m##lmul(value, vl);        \
        }                                                                      \
    };                                                                         \
    /**/

#define RVV_INTEGER_REGISTERS(sew, lmul)                                       \
    RVV_REGISTERS(std::int##sew##_t, vint##sew, i##sew, sew, lmul, vmv_v_x)    \
    RVV_REGISTERS(std::uint##sew##_t, vuint##sew, u##sew, sew, lmul, vmv_v_x)  \
                                                                               \
    /* the lane indices 0, 1, ... */                                           \
    template <>                                                                \
    struct rvv_lane_indices<sew, lmul>                                         \
    {                                                                          \
        static RVV_FORCEINLINE auto call(std::size_t const vl) noexcept        \
        {                                                                      \
            return __riscv_vid_v_u##sew##m##lmul(vl);                          \
        }                                                                      \
        static RVV_FORCEINLINE auto to_signed(                                 \
            vuint##sew##m##lmul##_t const value) noexcept                      \
        {                                                                      \
            return __riscv_vreinterpret_v_u##sew##m##lmul##_i##sew##m##lmul(   \
                value);                                                        \
        }                                                                      \
    };                                                                         \
    /**/

#define RVV_LMULS(macro, ...)                                                  \
    macro(__VA_ARGS__, 1) macro(__VA_ARGS__, 2) macro(__VA_ARGS__, 4)          \
        macro(__VA_ARGS__, 8) /**/

#define RVV_FLOAT_REGISTERS(lmul)                                              \
    RVV_REGISTERS(float, vfloat32, f32, 32, lmul, vfmv_v_f)                    \
    RVV_REGISTERS(double, vfloat64, f64, 64, lmul, vfmv_v_f)                   \
    /**/

#define RVV_MASK_REGISTERS(ratio)                                              \
    template <>                                                                \
    struct rvv_mask_registers<ratio>                                           \
    {                                                                          \
        typedef vbool##ratio##_t type RVV_FIXED_BITS(                          \
            __riscv_v_fixed_vlen / ratio);                                     \
                                                                               \
        /* bit i of the integer is lane i of the mask */                       \
        static RVV_FORCEINLINE type from_bits(                                 \
            std::uint64_t const bits) noexcept                                 \
        {                                                                      \
            return __riscv_vreinterpret_v_u64m1_b##ratio(                      \
                rvv_mask_from_bits<ratio>(bits));                              \
        }                                                                      \
        static RVV_FORCEINLINE std::uint64_t to_bits(type const msk) noexcept  \
        {                                                                      \
            return rvv_mask_to_bits<ratio>(                                    \
                __riscv_vreinterpret_v_b##ratio##_u64m1(msk));                 \
        }                                                                      \
        static RVV_FORCEINLINE type broadcast(                                 \
            bool const value, std::size_t const vl) noexcept                   \
        {                                                                      \
            if (value)                                                         \
                return __riscv_vmset_m_b##ratio(vl);                           \
            return __riscv_vmclr_m_b##ratio(vl);                               \
        }                                                                      \
    };                                                                         \
    /**/

        template <std::size_t Sew, std::size_t Lmul>
        struct rvv_lane_indices;

        RVV_LMULS(RVV_INTEGER_REGISTERS, 8)
        RVV_LMULS(RVV_INTEGER_REGISTERS, 16)
        RVV_LMULS(RVV_INTEGER_REGISTERS, 32)
        RVV_LMULS(RVV_INTEGER_REGISTERS, 64)

        RVV_FLOAT_REGISTERS(1)
        RVV_FLOAT_REGISTERS(2)
        RVV_FLOAT_REGISTERS(4)
        RVV_FLOAT_REGISTERS(8)

        RVV_MASK_REGISTERS(1)
        RVV_MASK_REGISTERS(2)
        RVV_MASK_REGISTERS(4)
        RVV_MASK_REGISTERS(8)
        RVV_MASK_REGISTERS(16)
        RVV_MASK_REGISTERS(32)
        RVV_MASK_REGISTERS(64)

#undef RVV_MASK_REGISTERS
#undef RVV_FLOAT_REGISTERS
#undef RVV_LMULS
#undef RVV_INTEGER_REGISTERS
#undef RVV_REGISTERS
#undef RVV_FIXED_BITS

        // the first lane of a register group
        template <typename Vector>
        RVV_FORCEINLINE auto rvv_first_lane(Vector const value) noexcept
        {
            if constexpr (requires { __riscv_vfmv_f(value); })
                return __riscv_vfmv_f(value);
            else
            {
                auto lane = __riscv_vmv_x(value);
                if constexpr (rvv_draft_0_7)
                {
                    // the compiler takes the sign for extended, make it forget
                    // what it knows about the register
                    __asm__("" : "+r"(lane));
                }
                return lane;
            }
        }

        // the bits 0, ..., lanes - 1 whose index has the bit group set
        constexpr std::uint64_t rvv_group_bits(
            std::size_t const group, std::size_t const lanes) noexcept
        {
            std::uint64_t bits = 0;
            for (std::size_t i = 0; i != lanes; ++i)
            {
                if ((i & group) != 0)
                    bits |= std::uint64_t(1) << i;
            }
            return bits;
        }
    }    // namespace detail

    namespace simd_abi {

        struct rvv_abi
        {
        };

        template <std::size_t N>
        struct fixed_size_rvv_abi
        {
        };

        // 64 lanes, less if these don't fit into eight registers
        template <typename T>
        inline constexpr int max_fixed_size =
            static_cast<int>(detail::rvv_max_fixed_lanes<T>);

        template <typename T>
        using compatible = rvv_abi;

        template <typename T>
        using native = rvv_abi;

        template <typename T, std::size_t N>
        using fixed_size = fixed_size_rvv_abi<N>;
    }    // namespace simd_abi

    struct element_aligned_tag
    {
    };
    struct vector_aligned_tag
    {
    };
    template <std::size_t>
    struct overaligned_tag
    {
    };

    inline constexpr element_aligned_tag element_aligned{};
    inline constexpr vector_aligned_tag vector_aligned{};

    template <std::size_t N>
    inline constexpr overaligned_tag<N> overaligned{};

    // ----------------------------------------------------------------------
    // traits [simd.traits]
    // ----------------------------------------------------------------------
    template <typename T>
    struct is_abi_tag : std::false_type
    {
    };
    template <>
    struct is_abi_tag<simd_abi::rvv_abi> : std::true_type
    {
    };
    template <std::size_t N>
    struct is_abi_tag<simd_abi::fixed_size_rvv_abi<N>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_abi_tag_v = is_abi_tag<T>::value;

    template <typename T>
    struct is_simd_flag_type : std::false_type
    {
    };
    template <>
    struct is_simd_flag_type<element_aligned_tag> : std::true_type
    {
    };
    template <>
    struct is_simd_flag_type<vector_aligned_tag> : std::true_type
    {
    };
    template <std::size_t N>
    struct is_simd_flag_type<overaligned_tag<N>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_flag_type_v = is_simd_flag_type<T>::value;

    template <typename T, typename Abi = simd_abi::compatible<T>>
    struct simd_size
    {
        static constexpr std::size_t value = detail::rvv_native_lanes<T>;
    };
    template <typename T, std::size_t N>
    struct simd_size<T, simd_abi::fixed_size_rvv_abi<N>>
    {
        static constexpr std::size_t value = N;
    };
    template <typename T, typename Abi = simd_abi::compatible<T>>
    inline constexpr std::size_t simd_size_v = simd_size<T, Abi>::value;

    template <typename T, class U = typename T::value_type>
    struct memory_alignment
    {
        static constexpr std::size_t value =
            std::bit_ceil(sizeof(U) * simd_size_v<U, typename T::abi_type>);
    };
    template <typename T, class U = typename T::value_type>
    inline constexpr std::size_t memory_alignment_v =
        memory_alignment<T, U>::value;

    // ----------------------------------------------------------------------
    // class template simd [simd.class]
    // ----------------------------------------------------------------------
    template <typename T, typename Abi = simd_abi::compatible<T>>
    class simd;
    template <typename T>
    using native_simd = simd<T, simd_abi::native<T>>;
    template <typename T, std::size_t N>
    using fixed_size_simd = simd<T, simd_abi::fixed_size<T, N>>;

    // ----------------------------------------------------------------------
    // class template simd_mask [simd.mask.class]
    // ----------------------------------------------------------------------
    template <typename T, typename Abi = simd_abi::compatible<T>>
    class simd_mask;
    template <typename T>
    using native_simd_mask = simd_mask<T, simd_abi::native<T>>;

    template <typename T>
    struct is_simd : std::false_type
    {
    };
    template <typename T, typename Abi>
    struct is_simd<simd<T, Abi>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_v = is_simd<T>::value;

    template <typename T>
    struct is_simd_mask : std::false_type
    {
    };
    template <typename T, typename Abi>
    struct is_simd_mask<simd_mask<T, Abi>> : std::true_type
    {
    };
    template <typename T>
    inline constexpr bool is_simd_mask_v = is_simd_mask<T>::value;

    namespace detail {

        // the registers used for the packs (and their masks) of type T
        template <typename T, typename Abi>
        struct rvv_pack_traits
        {
            static constexpr std::size_t size = simd_size_v<T, Abi>;
            static_assert(size != 0 && size <= rvv_max_fixed_lanes<T>,
                "simd<T>: the number of lanes must not be zero, and must not "
                "be larger than max_fixed_size<T>");

            static constexpr std::size_t lmul = rvv_group_size<T>(size);

            using element = rvv_element_t<T>;
            using registers = rvv_registers<element, lmul>;
            using mask_registers = rvv_mask_registers<8 * sizeof(T) / lmul>;
        };
    }    // namespace detail

    ////////////////////////////////////////////////////////////////////////////
    template <typename T, typename Abi>
    class simd_mask
    {
        using registers =
            typename detail::rvv_pack_traits<T, Abi>::mask_registers;

    public:
        using value_type = bool;
        using simd_type = simd<T, Abi>;
        using abi_type = Abi;

        // the mask register, implementation specific
        using native_type = typename registers::type;

        static constexpr std::size_t size() noexcept
        {
            return simd_size_v<T, Abi>;
        }

        // ----------------------------------------------------------------------
        //  constructors
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE simd_mask(bool val = false) noexcept
          : mask(registers::broadcast(val, size()))
        {
        }

        // (a function: the registers of masks with different numbers of lanes
        // can have the same type)
        static RVV_FORCEINLINE simd_mask from_native(
            native_type const val) noexcept
        {
            return simd_mask(val, native_tag{});
        }

        RVV_FORCEINLINE native_type native() const noexcept
        {
            return mask;
        }

        // ----------------------------------------------------------------------
        //  conversion from and to the bits of an integer, bit i is lane i
        // ----------------------------------------------------------------------
        static RVV_FORCEINLINE simd_mask from_ullong(
            std::uint64_t const bits) noexcept
        {
            return from_native(registers::from_bits(bits));
        }

        RVV_FORCEINLINE std::uint64_t to_ullong() const noexcept
        {
            return registers::to_bits(mask) &
                (~std::uint64_t(0) >> (64 - size()));
        }

        // ----------------------------------------------------------------------
        //  get and set
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE bool get(std::size_t const idx) const noexcept
        {
            assert(idx < size());
            return ((registers::to_bits(mask) >> idx) & 1) != 0;
        }

        RVV_FORCEINLINE bool operator[](std::size_t const idx) const noexcept
        {
            return get(idx);
        }

        RVV_FORCEINLINE void set(std::size_t const idx, bool const val) noexcept
        {
            assert(idx < size());
            std::uint64_t const bit = std::uint64_t(1) << idx;
            std::uint64_t const bits = registers::to_bits(mask);
            mask = registers::from_bits(val ? (bits | bit) : (bits & ~bit));
        }

        // ----------------------------------------------------------------------
        // ostream overload
        // ----------------------------------------------------------------------
        friend std::ostream& operator<<(std::ostream& os, simd_mask const& x)
        {
            os << "( ";
            for (std::size_t i = 0; i != size(); ++i)
            {
                os << x[i] << ' ';
            }
            os << ")";
            return os;
        }

        // ----------------------------------------------------------------------
        //  unary operators
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE simd_mask operator!() const noexcept
        {
            return from_native(__riscv_vmnot(mask, size()));
        }

        // ----------------------------------------------------------------------
        //  binary operators
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE simd_mask operator&&(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return from_native(__riscv_vmand(x.mask, y.mask, size()));
        }

        friend RVV_FORCEINLINE simd_mask operator||(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return from_native(__riscv_vmor(x.mask, y.mask, size()));
        }

        friend RVV_FORCEINLINE simd_mask operator&(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return x && y;
        }

        friend RVV_FORCEINLINE simd_mask operator|(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return x || y;
        }

        friend RVV_FORCEINLINE simd_mask operator^(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return from_native(__riscv_vmxor(x.mask, y.mask, size()));
        }

        // ----------------------------------------------------------------------
        // simd_mask compound assignment [simd.mask.cassign]
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE simd_mask& operator&=(
            simd_mask& x, simd_mask const& y) noexcept
        {
            return x = x & y;
        }

        friend RVV_FORCEINLINE simd_mask& operator|=(
            simd_mask& x, simd_mask const& y) noexcept
        {
            return x = x | y;
        }

        friend RVV_FORCEINLINE simd_mask& operator^=(
            simd_mask& x, simd_mask const& y) noexcept
        {
            return x = x ^ y;
        }

        // ----------------------------------------------------------------------
        // simd_mask compares [simd.mask.comparison], lane by lane
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE simd_mask operator==(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return from_native(__riscv_vmxnor(x.mask, y.mask, size()));
        }

        friend RVV_FORCEINLINE simd_mask operator!=(
            simd_mask const& x, simd_mask const& y) noexcept
        {
            return x ^ y;
        }

        // ----------------------------------------------------------------------
        //  algorithms
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE int popcount() const noexcept
        {
            return static_cast<int>(__riscv_vcpop(mask, size()));
        }

        RVV_FORCEINLINE bool all_of() const noexcept
        {
            return (!*this).none_of();
        }

        RVV_FORCEINLINE bool any_of() const noexcept
        {
            return find_first_set() >= 0;
        }

        RVV_FORCEINLINE bool none_of() const noexcept
        {
            return find_first_set() < 0;
        }

        RVV_FORCEINLINE bool some_of() const noexcept
        {
            int const count = popcount();
            return count > 0 && count < static_cast<int>(size());
        }

        // the first (last) lane that is true, -1 if there is none
        RVV_FORCEINLINE int find_first_set() const noexcept
        {
            return static_cast<int>(__riscv_vfirst(mask, size()));
        }

        RVV_FORCEINLINE int find_last_set() const noexcept
        {
            return 63 - std::countl_zero(to_ullong());
        }

    private:
        struct native_tag
        {
        };

        RVV_FORCEINLINE simd_mask(native_type const val, native_tag) noexcept
          : mask(val)
        {
        }

        native_type mask;
    };

    ////////////////////////////////////////////////////////////////////////////
    template <typename T, typename Abi>
    class simd
    {
        // the types of the lanes of RVV (long double has none)
        static_assert(std::is_arithmetic_v<T> &&
                !std::is_same_v<std::remove_cv_t<T>, bool> && sizeof(T) <= 8,
            "simd<T>: T must be an arithmetic type other than bool and long "
            "double");

        using pack_traits = detail::rvv_pack_traits<T, Abi>;
        using registers = typename pack_traits::registers;
        using element = typename pack_traits::element;

        using indices_type =
            detail::rvv_lane_indices<8 * sizeof(T), pack_traits::lmul>;

        static constexpr bool is_floating_point = std::is_floating_point_v<T>;

        // +, -, and * use the operators of the compiler's vector types instead
        // of intrinsics: GCC fuses x * y + z into one instruction for these, as
        // it does for scalars (-ffp-contract). Integers are unsigned here, so
        // that they wrap around. All lanes of the registers are computed, also
        // those beyond the size of the pack.
        using arithmetic_element =
            typename std::conditional_t<is_floating_point,
                std::type_identity<element>,
                detail::rvv_integer<sizeof(T), false>>::type;
        using arithmetic_type __attribute__((vector_size(pack_traits::lmul *
            __riscv_v_fixed_vlen / 8))) = arithmetic_element;

        static RVV_FORCEINLINE arithmetic_type arithmetic(
            simd const& x) noexcept
        {
            return reinterpret_cast<arithmetic_type>(x.vec);
        }

        // GCC doesn't fuse intrinsics. Its releases up to 14.4, 15.3, and 16.2
        // ignore -ffp-contract=off for the operators (GCC bug 126932).
#if defined(RVV_NO_FP_CONTRACT)
        static constexpr bool use_intrinsics = is_floating_point;
#else
        static constexpr bool use_intrinsics = false;
#endif

    public:
        using value_type = T;
        using abi_type = Abi;
        using mask_type = simd_mask<T, Abi>;

        // the group of vector registers, implementation specific
        using native_type = typename registers::type;

        static constexpr std::size_t size() noexcept
        {
            return simd_size_v<T, Abi>;
        }

        // ----------------------------------------------------------------------
        //  constructors
        // ----------------------------------------------------------------------
        template <typename U, typename Flag>
        RVV_FORCEINLINE simd(U* ptr, Flag flag) noexcept
        {
            copy_from(ptr, flag);
        }

        RVV_FORCEINLINE simd(T const val = {}) noexcept
          : vec(registers::broadcast(static_cast<element>(val), size()))
        {
        }

        static RVV_FORCEINLINE simd from_native(native_type const val) noexcept
        {
            return simd(val, native_tag{});
        }

        RVV_FORCEINLINE native_type native() const noexcept
        {
            return vec;
        }

        // the lane indices 0, 1, ..., size() - 1
        static RVV_FORCEINLINE simd iota() noexcept
        {
            auto const indices = lane_indices();
            if constexpr (is_floating_point)
                return from_native(__riscv_vfcvt_f(indices, size()));
            else if constexpr (std::is_unsigned_v<T>)
                return from_native(indices);
            else
                return from_native(indices_type::to_signed(indices));
        }

        // ----------------------------------------------------------------------
        //  load and store (the hardware needs aligned elements only)
        // ----------------------------------------------------------------------
        template <typename U, typename Flag>
        RVV_FORCEINLINE void copy_from(U const* ptr, Flag) noexcept
        {
            static_assert(std::is_same_v<std::remove_cvref_t<U>, T>,
                "pointer should be same type as value_type");
            static_assert(is_simd_flag_type_v<Flag>,
                "use element_aligned or vector_aligned tag");

            // (the compilers don't derive any aliasing information from the
            // type of the pointers passed to the intrinsics)
            vec =
                registers::load(reinterpret_cast<element const*>(ptr), size());
        }

        template <typename U, typename Flag>
        RVV_FORCEINLINE void copy_to(U* ptr, Flag) const noexcept
        {
            static_assert(std::is_same_v<std::remove_cvref_t<U>, T>,
                "pointer should be same type as value_type");
            static_assert(is_simd_flag_type_v<Flag>,
                "use element_aligned or vector_aligned tag");

            registers::store(reinterpret_cast<element*>(ptr), vec, size());
        }

        // store the first count lanes only
        RVV_FORCEINLINE void partial_copy_to(
            T* ptr, std::size_t const count) const noexcept
        {
            assert(count <= size());
            registers::store(reinterpret_cast<element*>(ptr), vec,
                detail::rvv_length(count));
        }

        // ----------------------------------------------------------------------
        //  get and set
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE T get(std::size_t const idx) const noexcept
        {
            assert(idx < size());
            return static_cast<T>(
                detail::rvv_first_lane(__riscv_vslidedown(vec, idx, size())));
        }

        RVV_FORCEINLINE T operator[](std::size_t const idx) const noexcept
        {
            return get(idx);
        }

        RVV_FORCEINLINE void set(std::size_t const idx, T const val) noexcept
        {
            assert(idx < size());

            if constexpr (detail::rvv_draft_0_7)
            {
                using index =
                    typename detail::rvv_integer<sizeof(T), false>::type;
                vec = __riscv_vmerge(vec,
                    registers::broadcast(static_cast<element>(val), size()),
                    __riscv_vmseq(
                        lane_indices(), static_cast<index>(idx), size()),
                    size());
            }
            else
            {
                // lane 0 of the second pack moves to lane idx, the lanes before
                // and after it keep their values
                vec = __riscv_vslideup_tu(vec,
                    registers::broadcast(static_cast<element>(val), 1), idx,
                    detail::rvv_length(idx + 1));
            }
        }

        // ----------------------------------------------------------------------
        // ostream overload
        // ----------------------------------------------------------------------
        friend std::ostream& operator<<(std::ostream& os, simd const& x)
        {
            using printable_type = std::conditional_t<sizeof(T) == 1,
                std::conditional_t<std::is_unsigned_v<T>, std::uint32_t,
                    std::int32_t>,
                element>;

            os << "( ";
            for (T const lane : x.to_array())
            {
                os << static_cast<printable_type>(lane) << ' ';
            }
            os << ")";
            return os;
        }

        // ----------------------------------------------------------------------
        //  First and last elements
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE T first() const noexcept
        {
            return static_cast<T>(detail::rvv_first_lane(vec));
        }

        RVV_FORCEINLINE T last() const noexcept
        {
            return get(size() - 1);
        }

        // ----------------------------------------------------------------------
        //  unary operators [simd.unary]
        // ----------------------------------------------------------------------
        RVV_FORCEINLINE simd& operator++() noexcept
        {
            return *this = *this + simd(T(1));
        }

        RVV_FORCEINLINE simd operator++(int) noexcept
        {
            simd const previous = *this;
            ++(*this);
            return previous;
        }

        RVV_FORCEINLINE simd& operator--() noexcept
        {
            return *this = *this - simd(T(1));
        }

        RVV_FORCEINLINE simd operator--(int) noexcept
        {
            simd const previous = *this;
            --(*this);
            return previous;
        }

        RVV_FORCEINLINE simd operator+() const noexcept
        {
            return *this;
        }

        RVV_FORCEINLINE simd operator-() const noexcept
        {
            if constexpr (is_floating_point)
                return from_native(__riscv_vfneg(vec, size()));
            else
                return from_native(__riscv_vrsub(vec, element(0), size()));
        }

        // ----------------------------------------------------------------------
        // binary operators [simd.binary]
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE simd operator+(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (use_intrinsics)
                return from_native(__riscv_vfadd(x.vec, y.vec, size()));
            else
                return from_native(reinterpret_cast<native_type>(
                    arithmetic(x) + arithmetic(y)));
        }

        friend RVV_FORCEINLINE simd operator-(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (use_intrinsics)
                return from_native(__riscv_vfsub(x.vec, y.vec, size()));
            else
                return from_native(reinterpret_cast<native_type>(
                    arithmetic(x) - arithmetic(y)));
        }

        friend RVV_FORCEINLINE simd operator*(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (use_intrinsics)
                return from_native(__riscv_vfmul(x.vec, y.vec, size()));
            else
                return from_native(reinterpret_cast<native_type>(
                    arithmetic(x) * arithmetic(y)));
        }

        friend RVV_FORCEINLINE simd operator/(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (is_floating_point)
                return from_native(__riscv_vfdiv(x.vec, y.vec, size()));
            else if constexpr (std::is_signed_v<T>)
                return from_native(__riscv_vdiv(x.vec, y.vec, size()));
            else
                return from_native(__riscv_vdivu(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE simd operator&(
            simd const& x, simd const& y) noexcept
        {
            static_assert(std::is_integral_v<T>,
                "operator& only works for integral types");
            return from_native(__riscv_vand(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE simd operator|(
            simd const& x, simd const& y) noexcept
        {
            static_assert(std::is_integral_v<T>,
                "operator| only works for integral types");
            return from_native(__riscv_vor(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE simd operator^(
            simd const& x, simd const& y) noexcept
        {
            static_assert(std::is_integral_v<T>,
                "operator^ only works for integral types");
            return from_native(__riscv_vxor(x.vec, y.vec, size()));
        }

        // ----------------------------------------------------------------------
        // compound assignment [simd.cassign]
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE simd& operator+=(simd& x, simd const& y) noexcept
        {
            return x = x + y;
        }

        friend RVV_FORCEINLINE simd& operator-=(simd& x, simd const& y) noexcept
        {
            return x = x - y;
        }

        friend RVV_FORCEINLINE simd& operator*=(simd& x, simd const& y) noexcept
        {
            return x = x * y;
        }

        friend RVV_FORCEINLINE simd& operator/=(simd& x, simd const& y) noexcept
        {
            return x = x / y;
        }

        friend RVV_FORCEINLINE simd& operator&=(simd& x, simd const& y) noexcept
        {
            return x = x & y;
        }

        friend RVV_FORCEINLINE simd& operator|=(simd& x, simd const& y) noexcept
        {
            return x = x | y;
        }

        friend RVV_FORCEINLINE simd& operator^=(simd& x, simd const& y) noexcept
        {
            return x = x ^ y;
        }

        // ----------------------------------------------------------------------
        // compares [simd.comparison]
        // ----------------------------------------------------------------------
        friend RVV_FORCEINLINE mask_type operator==(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (is_floating_point)
                return to_mask(__riscv_vmfeq(x.vec, y.vec, size()));
            else
                return to_mask(__riscv_vmseq(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE mask_type operator!=(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (is_floating_point)
                return to_mask(__riscv_vmfne(x.vec, y.vec, size()));
            else
                return to_mask(__riscv_vmsne(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE mask_type operator<(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (is_floating_point)
                return to_mask(__riscv_vmflt(x.vec, y.vec, size()));
            else if constexpr (std::is_signed_v<T>)
                return to_mask(__riscv_vmslt(x.vec, y.vec, size()));
            else
                return to_mask(__riscv_vmsltu(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE mask_type operator<=(
            simd const& x, simd const& y) noexcept
        {
            if constexpr (is_floating_point)
                return to_mask(__riscv_vmfle(x.vec, y.vec, size()));
            else if constexpr (std::is_signed_v<T>)
                return to_mask(__riscv_vmsle(x.vec, y.vec, size()));
            else
                return to_mask(__riscv_vmsleu(x.vec, y.vec, size()));
        }

        friend RVV_FORCEINLINE mask_type operator>(
            simd const& x, simd const& y) noexcept
        {
            return y < x;
        }

        friend RVV_FORCEINLINE mask_type operator>=(
            simd const& x, simd const& y) noexcept
        {
            return y <= x;
        }

        // ----------------------------------------------------------------------
        // reduction algorithms
        // ----------------------------------------------------------------------

        // (floating point lanes are added in an unspecified order)
        RVV_FORCEINLINE T sum() const noexcept
        {
            auto const zero = single::broadcast(element(0), 1);
            if constexpr (is_floating_point)
                return first_of(__riscv_vfredusum(vec, zero, size()));
            else
                return first_of(__riscv_vredsum(vec, zero, size()));
        }

        RVV_FORCEINLINE T addv() const noexcept
        {
            return sum();
        }

        RVV_FORCEINLINE T(min)() const noexcept
        {
            auto const init = single::broadcast(detail::rvv_first_lane(vec), 1);
            if constexpr (is_floating_point)
                return first_of(__riscv_vfredmin(vec, init, size()));
            else if constexpr (std::is_signed_v<T>)
                return first_of(__riscv_vredmin(vec, init, size()));
            else
                return first_of(__riscv_vredminu(vec, init, size()));
        }

        RVV_FORCEINLINE T(max)() const noexcept
        {
            auto const init = single::broadcast(detail::rvv_first_lane(vec), 1);
            if constexpr (is_floating_point)
                return first_of(__riscv_vfredmax(vec, init, size()));
            else if constexpr (std::is_signed_v<T>)
                return first_of(__riscv_vredmax(vec, init, size()));
            else
                return first_of(__riscv_vredmaxu(vec, init, size()));
        }

        // the lanes as an array
        RVV_FORCEINLINE std::array<T, simd_size_v<T, Abi>> to_array()
            const noexcept
        {
            std::array<T, simd_size_v<T, Abi>> lanes;
            copy_to(lanes.data(), element_aligned);
            return lanes;
        }

        // lane i of the result is lane indices[i] of this pack, indices is a
        // group of registers with unsigned integers of the size of T
        template <typename Indices>
        RVV_FORCEINLINE simd gather(Indices const indices) const noexcept
        {
            return from_native(__riscv_vrgather(vec, indices, size()));
        }

        // the lane indices as unsigned integers of the size of T
        static RVV_FORCEINLINE auto lane_indices() noexcept
        {
            return indices_type::call(size());
        }

    private:
        // a single register, the reductions return their result in one
        using single = detail::rvv_registers<element, 1>;

        struct native_tag
        {
        };

        RVV_FORCEINLINE simd(native_type const val, native_tag) noexcept
          : vec(val)
        {
        }

        template <typename Mask>
        static RVV_FORCEINLINE mask_type to_mask(Mask const msk) noexcept
        {
            return mask_type::from_native(msk);
        }

        template <typename Vector>
        static RVV_FORCEINLINE T first_of(Vector const value) noexcept
        {
            return static_cast<T>(detail::rvv_first_lane(value));
        }

        native_type vec;
    };

    // ----------------------------------------------------------------------
    // the reductions of a mask [simd.mask.reductions]
    // ----------------------------------------------------------------------
    template <typename T, typename Abi>
    RVV_FORCEINLINE bool all_of(simd_mask<T, Abi> const& m) noexcept
    {
        return m.all_of();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE bool any_of(simd_mask<T, Abi> const& m) noexcept
    {
        return m.any_of();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE bool none_of(simd_mask<T, Abi> const& m) noexcept
    {
        return m.none_of();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE bool some_of(simd_mask<T, Abi> const& m) noexcept
    {
        return m.some_of();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE int popcount(simd_mask<T, Abi> const& m) noexcept
    {
        return m.popcount();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE int find_first_set(simd_mask<T, Abi> const& m) noexcept
    {
        return m.find_first_set();
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE int find_last_set(simd_mask<T, Abi> const& m) noexcept
    {
        return m.find_last_set();
    }

    // ----------------------------------------------------------------------
    // selecting lanes with a mask
    // ----------------------------------------------------------------------
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> choose(simd_mask<T, Abi> const& msk,
        simd<T, Abi> const& t, simd<T, Abi> const& f) noexcept
    {
        return simd<T, Abi>::from_native(__riscv_vmerge(
            f.native(), t.native(), msk.native(), simd<T, Abi>::size()));
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE void mask_assign(simd_mask<T, Abi> const& msk,
        simd<T, Abi>& v, simd<T, Abi> const& val) noexcept
    {
        v = choose(msk, val, v);
    }

    // the lanes selected by the mask moved to the beginning in their order, the
    // lanes after them are zero
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> compress(
        simd<T, Abi> const& x, simd_mask<T, Abi> const& msk) noexcept
    {
        return simd<T, Abi>::from_native(
            __riscv_vcompress_tu(simd<T, Abi>(T(0)).native(), x.native(),
                msk.native(), simd<T, Abi>::size()));
    }

    // store the lanes selected by the mask one after the other, and nothing
    // after them, returns the number of lanes stored
    template <typename T, typename Abi>
    RVV_FORCEINLINE std::size_t compress_store(
        simd<T, Abi> const& x, simd_mask<T, Abi> const& msk, T* ptr) noexcept
    {
        std::size_t const count = static_cast<std::size_t>(msk.popcount());
        simd<T, Abi>::from_native(
            __riscv_vcompress(x.native(), msk.native(), simd<T, Abi>::size()))
            .partial_copy_to(ptr, count);
        return count;
    }

    // the lanes of x from the first to the last one selected by the mask moved
    // to the beginning, followed by the first lanes of y
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> splice(simd_mask<T, Abi> const& msk,
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        int const first = msk.find_first_set();
        if (first < 0)
            return y;

        std::size_t const count =
            static_cast<std::size_t>(msk.find_last_set() - first) + 1;
        auto const lanes = __riscv_vslidedown(
            x.native(), static_cast<std::size_t>(first), size);
        return simd<T, Abi>::from_native(
            __riscv_vslideup(lanes, y.native(), count, size));
    }

    // ----------------------------------------------------------------------
    // lane-wise functions [simd.alg], [simd.math]
    // ----------------------------------------------------------------------

    // The same results as std::min and std::max: the first argument if the
    // arguments are equal (-0.0 and +0.0) or unordered (NaN), which vfmin and
    // vfmax don't give.
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi>(min)(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        if constexpr (std::is_floating_point_v<T>)
            return choose(y < x, y, x);
        else if constexpr (std::is_signed_v<T>)
            return simd<T, Abi>::from_native(
                __riscv_vmin(x.native(), y.native(), size));
        else
            return simd<T, Abi>::from_native(
                __riscv_vminu(x.native(), y.native(), size));
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi>(max)(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        if constexpr (std::is_floating_point_v<T>)
            return choose(x < y, y, x);
        else if constexpr (std::is_signed_v<T>)
            return simd<T, Abi>::from_native(
                __riscv_vmax(x.native(), y.native(), size));
        else
            return simd<T, Abi>::from_native(
                __riscv_vmaxu(x.native(), y.native(), size));
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE std::pair<simd<T, Abi>, simd<T, Abi>> minmax(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        return {(min) (x, y), (max) (x, y)};
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> copysign(
        simd<T, Abi> const& value, simd<T, Abi> const& sign) noexcept
    {
        static_assert(std::is_floating_point_v<T>,
            "copysign only works for floating point types");
        return simd<T, Abi>::from_native(__riscv_vfsgnj(
            value.native(), sign.native(), simd<T, Abi>::size()));
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> sqrt(simd<T, Abi> const& x) noexcept
    {
        static_assert(std::is_floating_point_v<T>,
            "sqrt only works for floating point types");
        return simd<T, Abi>::from_native(
            __riscv_vfsqrt(x.native(), simd<T, Abi>::size()));
    }

    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> abs(simd<T, Abi> const& x) noexcept
    {
        if constexpr (std::is_floating_point_v<T>)
            return simd<T, Abi>::from_native(
                __riscv_vfabs(x.native(), simd<T, Abi>::size()));
        else if constexpr (std::is_signed_v<T>)
            return (max) (x, -x);
        else
            return x;
    }

    // a * b + z, rounded once
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> fma(simd<T, Abi> const& a,
        simd<T, Abi> const& b, simd<T, Abi> const& z) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        if constexpr (std::is_floating_point_v<T>)
            return simd<T, Abi>::from_native(
                __riscv_vfmacc(z.native(), a.native(), b.native(), size));
        else
            return simd<T, Abi>::from_native(
                __riscv_vmacc(z.native(), a.native(), b.native(), size));
    }

    // ----------------------------------------------------------------------
    // reduction [simd.reductions]: the operation has to be associative and
    // commutative. Sums use the hardware's reduction, other operations are
    // applied to the lanes one after the other.
    // ----------------------------------------------------------------------
    template <typename T, typename Abi, typename Op = std::plus<>>
    RVV_FORCEINLINE T reduce(simd<T, Abi> const& x, Op op = {})
    {
        if constexpr (std::is_same_v<Op, std::plus<>> ||
            std::is_same_v<Op, std::plus<T>>)
        {
            return x.sum();
        }
        else
        {
            auto const lanes = x.to_array();
            return std::accumulate(
                lanes.begin() + 1, lanes.end(), lanes.front(), op);
        }
    }

    // ----------------------------------------------------------------------
    // scans: the operation has to be associative, it is called with packs (as
    // op(preceding lanes, lanes))
    // ----------------------------------------------------------------------
    template <typename T, typename Abi, typename Op = std::plus<>>
    RVV_FORCEINLINE simd<T, Abi> inclusive_scan(
        simd<T, Abi> const& x, Op op = {})
    {
        using pack = simd<T, Abi>;
        constexpr std::size_t size = pack::size();

        // after the step for Shift, lane i combines the lanes
        // i - 2 * Shift + 1, ..., i
        auto const step = [&]<std::size_t Shift>(pack const& v,
                              std::integral_constant<std::size_t, Shift>) {
            constexpr std::uint64_t combined = ~std::uint64_t(0) << Shift;
            pack const shifted = pack::from_native(
                __riscv_vslideup(v.native(), v.native(), Shift, size));
            return choose(simd_mask<T, Abi>::from_ullong(combined),
                pack(op(shifted, v)), v);
        };

        return [&]<std::size_t... I>(pack v, std::index_sequence<I...>) {
            ((v = step(v,
                  std::integral_constant<std::size_t,
                      (std::size_t(1) << I)>{})),
                ...);
            return v;
        }(x, std::make_index_sequence<std::bit_width(size - 1)>{});
    }

    template <typename T, typename Abi, typename Op = std::plus<>>
    RVV_FORCEINLINE simd<T, Abi> exclusive_scan(
        simd<T, Abi> const& x, Op op = {}, std::type_identity_t<T> init = {})
    {
        // the lanes move up by one, init is the first one
        simd<T, Abi> shifted(init);
        shifted = simd<T, Abi>::from_native(__riscv_vslideup(
            shifted.native(), x.native(), 1, simd<T, Abi>::size()));
        return inclusive_scan(shifted, op);
    }

    // base, base + step, base + 2 * step, ...
    template <typename T, typename Abi = simd_abi::compatible<T>>
    RVV_FORCEINLINE simd<T, Abi> index_series(T base, T step) noexcept
    {
        return simd<T, Abi>::iota() * simd<T, Abi>(step) + simd<T, Abi>(base);
    }

    // ----------------------------------------------------------------------
    // shuffles with fixed patterns
    // ----------------------------------------------------------------------

    // the even lanes of x and y: x[0], y[0], x[2], y[2], ...
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> interleave_even(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        constexpr std::uint64_t odd_lanes = detail::rvv_group_bits(1, size);
        return simd<T, Abi>::from_native(__riscv_vslideup_mu(
            simd_mask<T, Abi>::from_ullong(odd_lanes).native(), x.native(),
            y.native(), 1, size));
    }

    // the odd lanes of x and y: x[1], y[1], x[3], y[3], ...
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> interleave_odd(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        static_assert(size % 2 == 0, "the number of lanes must be even");
        constexpr std::uint64_t even_lanes = ~detail::rvv_group_bits(1, size);
        return simd<T, Abi>::from_native(__riscv_vslidedown_mu(
            simd_mask<T, Abi>::from_ullong(even_lanes).native(), y.native(),
            x.native(), 1, size));
    }

    namespace detail {

        // the selected half of the lanes of x, then those of y
        template <typename T, typename Abi>
        RVV_FORCEINLINE simd<T, Abi> rvv_select_lanes(simd<T, Abi> const& x,
            simd<T, Abi> const& y, std::uint64_t const lanes) noexcept
        {
            constexpr std::size_t size = simd<T, Abi>::size();
            static_assert(size % 2 == 0, "the number of lanes must be even");
            auto const msk = simd_mask<T, Abi>::from_ullong(lanes);
            auto const lower =
                __riscv_vcompress(x.native(), msk.native(), size);
            auto const upper =
                __riscv_vcompress(y.native(), msk.native(), size);
            return simd<T, Abi>::from_native(
                __riscv_vslideup(lower, upper, size / 2, size));
        }
    }    // namespace detail

    // the even lanes of x, then the even lanes of y
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> select_even(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        return detail::rvv_select_lanes(
            x, y, ~detail::rvv_group_bits(1, simd<T, Abi>::size()));
    }

    // the odd lanes of x, then the odd lanes of y
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> select_odd(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        return detail::rvv_select_lanes(
            x, y, detail::rvv_group_bits(1, simd<T, Abi>::size()));
    }

    namespace detail {

        // x[First], y[First], x[First + 1], y[First + 1], ...
        template <std::size_t First, typename T, typename Abi>
        RVV_FORCEINLINE simd<T, Abi> rvv_interleave(
            simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
        {
            using pack = simd<T, Abi>;
            using index = typename rvv_integer<sizeof(T), false>::type;
            constexpr std::uint64_t odd_lanes = rvv_group_bits(1, pack::size());

            // First, First, First + 1, First + 1, ...
            auto indices = __riscv_vsrl(pack::lane_indices(), 1, pack::size());
            if constexpr (First != 0)
            {
                indices = __riscv_vadd(
                    indices, static_cast<index>(First), pack::size());
            }
            return choose(simd_mask<T, Abi>::from_ullong(odd_lanes),
                y.gather(indices), x.gather(indices));
        }
    }    // namespace detail

    // the lanes of the lower halves of x and y, alternately: x[0], y[0],
    // x[1], y[1], ...
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> lower_half(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        return detail::rvv_interleave<0>(x, y);
    }

    // the lanes of the upper halves of x and y, alternately
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> upper_half(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        static_assert(
            simd<T, Abi>::size() % 2 == 0, "the number of lanes must be even");
        return detail::rvv_interleave<simd<T, Abi>::size() / 2>(x, y);
    }

    // the lanes in reverse order
    template <typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> reverse(simd<T, Abi> const& x) noexcept
    {
        using pack = simd<T, Abi>;
        using index = typename detail::rvv_integer<sizeof(T), false>::type;

        return x.gather(__riscv_vrsub(pack::lane_indices(),
            static_cast<index>(pack::size() - 1), pack::size()));
    }

    // the adjacent groups of G lanes taken from x and y alternately: lane i
    // is lane i of y if i & G, of x otherwise (G is a power of two less than
    // the size, and the size a multiple of 2 * G)
    template <std::size_t G, typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> blend_adjacent(
        simd<T, Abi> const& x, simd<T, Abi> const& y) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        static_assert(std::has_single_bit(G) && G < size && size % (2 * G) == 0,
            "blend_adjacent: G must be a power of two less than the size "
            "that divides it into pairs of groups");

        constexpr std::uint64_t groups = detail::rvv_group_bits(G, size);
        return choose(simd_mask<T, Abi>::from_ullong(groups), y, x);
    }

    // the adjacent groups of G lanes swapped: lane i is lane i ^ G of x (G is
    // a power of two less than the size, and the size a multiple of 2 * G)
    template <std::size_t G, typename T, typename Abi>
    RVV_FORCEINLINE simd<T, Abi> swap_adjacent(simd<T, Abi> const& x) noexcept
    {
        constexpr std::size_t size = simd<T, Abi>::size();
        static_assert(std::has_single_bit(G) && G < size && size % (2 * G) == 0,
            "swap_adjacent: G must be a power of two less than the size "
            "that divides it into pairs of groups");

        // the upper group of each pair moves down, then the lower one up into
        // the lanes of the upper one (slides are faster than permutations with
        // arbitrary indices)
        constexpr std::uint64_t groups = detail::rvv_group_bits(G, size);
        auto const upper_groups = simd_mask<T, Abi>::from_ullong(groups);
        auto const down = __riscv_vslidedown(x.native(), G, size);
        return simd<T, Abi>::from_native(__riscv_vslideup_mu(
            upper_groups.native(), down, x.native(), G, size));
    }
}    // namespace rvv::experimental

#undef RVV_FORCEINLINE
