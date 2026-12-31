#pragma once

#include <cstdint>
#include <type_traits>

namespace l01q {

/// Branchless select: returns `a` if `cond != 0`, else `b`.
/// Uses bitwise masking at runtime (auto-vectorizable by GCC/Clang and immune to
/// if-conversion re-branching), with clean `?:` during `consteval`.
template <typename T>
requires std::is_integral_v<T>
[[gnu::always_inline]] [[nodiscard]] constexpr T select(bool cond, T a, T b) noexcept {
    if !consteval {
        using U = std::make_unsigned_t<T>;
        const U mask = static_cast<U>(0) - static_cast<U>(cond);
        return static_cast<T>(static_cast<U>(b) ^ ((static_cast<U>(a) ^ static_cast<U>(b)) & mask));
    }
    return cond ? a : b;
}

template <typename T>
requires std::is_integral_v<T>
[[gnu::always_inline]] [[nodiscard]] constexpr T min_bl(T a, T b) noexcept {
    return select(a < b, a, b);
}

template <typename T>
requires std::is_integral_v<T>
[[gnu::always_inline]] [[nodiscard]] constexpr T max_bl(T a, T b) noexcept {
    return select(a > b, a, b);
}

template <typename T>
requires std::is_integral_v<T>
[[gnu::always_inline]] [[nodiscard]] constexpr T clamp_bl(T x, T lo, T hi) noexcept {
    return min_bl(max_bl(x, lo), hi);
}

template <typename T>
requires std::is_signed_v<T>
[[gnu::always_inline]] [[nodiscard]] constexpr T abs_bl(T x) noexcept {
    using U = std::make_unsigned_t<T>;
    const U ux = static_cast<U>(x);
    const U mask = static_cast<U>(x >> (sizeof(T) * 8 - 1));
    return static_cast<T>((ux ^ mask) - mask);
}

} // namespace l01q
