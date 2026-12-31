#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

namespace l01q {

/// Precomputed magic-number divisor for unsigned 32-bit division & modulo.
/// Uses Lemire's exact 64-bit reciprocal (c = ceil(2^64 / d)), which requires
/// a single 64x64->128 multiply with zero add-fixup for all u32 dividends.
struct MagicDiv32 {
    uint32_t divisor = 1;
    uint64_t multiplier = 0;
    uint8_t shift = 0;
    bool is_pow2 = false;

    static constexpr MagicDiv32 make(uint32_t d) {
        if (d == 0) {
            // Triggers a compile-time error in consteval context.
            throw "l01q::MagicDiv32: division by zero";
        }
        MagicDiv32 m{};
        m.divisor = d;
        if (std::has_single_bit(d)) {
            m.is_pow2 = true;
            m.shift = static_cast<uint8_t>(std::countr_zero(d));
            return m;
        }
        // c = floor((2^64 - 1) / d) + 1 = ceil(2^64 / d)
        m.multiplier = (UINT64_MAX / static_cast<uint64_t>(d)) + 1ULL;
        return m;
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr uint32_t div(uint32_t n) const noexcept {
        if (is_pow2) {
            return n >> shift;
        }
        __extension__ using u128 = unsigned __int128;
        return static_cast<uint32_t>((static_cast<u128>(n) * multiplier) >> 64);
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr uint32_t mod(uint32_t n) const noexcept {
        if (is_pow2) {
            return n & (divisor - 1U);
        }
        return n - div(n) * divisor;
    }
};

/// Precomputed magic-number divisor for unsigned 64-bit division & modulo.
/// Uses Granlund-Montgomery (Hacker's Delight, Ch. 10) multiply-add-shift.
struct MagicDiv64 {
    uint64_t divisor = 1;
    uint64_t multiplier = 0;
    uint8_t shift = 0;
    bool add_indicator = false;
    bool is_pow2 = false;

    static constexpr MagicDiv64 make(uint64_t d) {
        if (d == 0) {
            throw "l01q::MagicDiv64: division by zero";
        }
        MagicDiv64 m{};
        m.divisor = d;
        if (std::has_single_bit(d)) {
            m.is_pow2 = true;
            m.shift = static_cast<uint8_t>(std::countr_zero(d));
            return m;
        }

        // Hacker's Delight (2nd ed., Fig. 10-2) magicu for 64-bit unsigned integers.
        // Uses pure 64-bit arithmetic so it works for every d in [2, UINT64_MAX] without 128-bit shift UB.
        constexpr uint64_t two63 = 1ULL << 63;
        const uint64_t nc = static_cast<uint64_t>(-1ULL) - (static_cast<uint64_t>(-d) % d);
        uint32_t p = 63;
        uint64_t q1 = two63 / nc;
        uint64_t r1 = two63 - q1 * nc;
        uint64_t q2 = (two63 - 1ULL) / d;
        uint64_t r2 = (two63 - 1ULL) - q2 * d;

        uint64_t delta = 0;
        do {
            ++p;
            if (r1 >= nc - r1) {
                q1 = 2ULL * q1 + 1ULL;
                r1 = 2ULL * r1 - nc;
            } else {
                q1 = 2ULL * q1;
                r1 = 2ULL * r1;
            }
            if (r2 + 1ULL >= d - r2) {
                if (q2 >= two63 - 1ULL) {
                    m.add_indicator = true;
                }
                q2 = 2ULL * q2 + 1ULL;
                r2 = 2ULL * r2 + 1ULL - d;
            } else {
                if (q2 >= two63) {
                    m.add_indicator = true;
                }
                q2 = 2ULL * q2;
                r2 = 2ULL * r2 + 1ULL;
            }
            delta = d - 1ULL - r2;
        } while (p < 128 && (q1 < delta || (q1 == delta && r1 == 0)));

        m.multiplier = q2 + 1ULL;
        m.shift = static_cast<uint8_t>(p - 64);
        return m;
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr uint64_t div(uint64_t n) const noexcept {
        if (is_pow2) {
            return n >> shift;
        }
        __extension__ using u128 = unsigned __int128;
        const uint64_t q = static_cast<uint64_t>((static_cast<u128>(n) * multiplier) >> 64);
        if (add_indicator) {
            // Avoids overflow in (q + n) >> 1 by computing ((n - q) >> 1) + q
            return (((n - q) >> 1) + q) >> (shift - 1);
        }
        return q >> shift;
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr uint64_t mod(uint64_t n) const noexcept {
        if (is_pow2) {
            return n & (divisor - 1ULL);
        }
        return n - div(n) * divisor;
    }
};

/// Compile-time helper for direct C++ usage: l01q::fast_div<10>(x)
template <uint64_t D>
[[gnu::always_inline]] [[nodiscard]] constexpr uint64_t fast_div(uint64_t n) noexcept {
    constexpr auto m = MagicDiv64::make(D);
    return m.div(n);
}

template <uint64_t D>
[[gnu::always_inline]] [[nodiscard]] constexpr uint64_t fast_mod(uint64_t n) noexcept {
    constexpr auto m = MagicDiv64::make(D);
    return m.mod(n);
}

template <uint32_t D>
[[gnu::always_inline]] [[nodiscard]] constexpr uint32_t fast_div32(uint32_t n) noexcept {
    constexpr auto m = MagicDiv32::make(D);
    return m.div(n);
}

template <uint32_t D>
[[gnu::always_inline]] [[nodiscard]] constexpr uint32_t fast_mod32(uint32_t n) noexcept {
    constexpr auto m = MagicDiv32::make(D);
    return m.mod(n);
}

} // namespace l01q
