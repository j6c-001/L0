#pragma once

#include <l0/hw.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l0::quant {

/// Hardware-aware SIMD vector of doubles (defaults to hw::LANES_F64: 4 on AVX2, 8 on AVX-512, 2 on NEON).
template <std::size_t Lanes = hw::LANES_F64>
struct alignas(hw::VEC_BYTES) SimdVec {
    std::array<double, Lanes> v{};

    [[nodiscard]] constexpr double& operator[](std::size_t i) noexcept { return v[i]; }
    [[nodiscard]] constexpr double operator[](std::size_t i) const noexcept { return v[i]; }
};

/// Scalar Estrin FMA polynomial fast_exp(x) (range reduction + degree-10 polynomial, < 1e-12 rel err).
[[gnu::always_inline]] inline double fast_exp(double x) noexcept {
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi  = 0.69314718036912381649;
    constexpr double kLn2Lo  = 1.90821492927058770002e-10;

    x = x > 709.0 ? 709.0 : (x < -708.0 ? -708.0 : x);

    const double kf = std::floor(x * kInvLn2 + 0.5);
    const int64_t k = static_cast<int64_t>(kf);
    const double r = (x - kf * kLn2Hi) - kf * kLn2Lo;

    constexpr double c0  = 1.0;
    constexpr double c1  = 1.0;
    constexpr double c2  = 0.5;
    constexpr double c3  = 1.0 / 6.0;
    constexpr double c4  = 1.0 / 24.0;
    constexpr double c5  = 1.0 / 120.0;
    constexpr double c6  = 1.0 / 720.0;
    constexpr double c7  = 1.0 / 5040.0;
    constexpr double c8  = 1.0 / 40320.0;
    constexpr double c9  = 1.0 / 362880.0;
    constexpr double c10 = 1.0 / 3628800.0;

    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    const double p01 = std::fma(c1, r, c0);
    const double p23 = std::fma(c3, r, c2);
    const double p45 = std::fma(c5, r, c4);
    const double p67 = std::fma(c7, r, c6);
    const double p89 = std::fma(c9, r, c8);
    const double p03 = std::fma(p23, r2, p01);
    const double p47 = std::fma(p67, r2, p45);
    const double p8a = std::fma(c10, r2, p89);
    const double p07 = std::fma(p47, r4, p03);
    const double poly = std::fma(p8a, r8, p07);

    const uint64_t scale_bits = static_cast<uint64_t>(k + 1023) << 52;
    return poly * std::bit_cast<double>(scale_bits);
}

/// Scalar Estrin FMA polynomial fast_log(x) for x > 0.
[[gnu::always_inline]] inline double fast_log(double x) noexcept {
    constexpr double kLn2 = 0.69314718055994530942;
    constexpr double kSqrtHalf = 0.70710678118654752440;

    const uint64_t bits = std::bit_cast<uint64_t>(x);
    int64_t e = static_cast<int64_t>((bits >> 52) & 0x7FFULL) - 1023;
    const uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = std::bit_cast<double>(m_bits);

    const bool big = m > (2.0 * kSqrtHalf);
    m = big ? (m * 0.5) : m;
    e += big ? 1 : 0;

    const double t = (m - 1.0) / (m + 1.0);
    const double t2 = t * t;
    const double t4 = t2 * t2;

    constexpr double a0 = 1.0;
    constexpr double a1 = 1.0 / 3.0;
    constexpr double a2 = 1.0 / 5.0;
    constexpr double a3 = 1.0 / 7.0;
    constexpr double a4 = 1.0 / 9.0;

    const double q01 = std::fma(a1, t2, a0);
    const double q23 = std::fma(a3, t2, a2);
    const double q03 = std::fma(q23, t4, q01);
    const double poly = std::fma(a4, t4 * t4, q03);

    return std::fma(static_cast<double>(e), kLn2, 2.0 * t * poly);
}

[[gnu::always_inline]] inline double fast_sqrt(double x) noexcept {
    return std::sqrt(x);
}

[[gnu::always_inline]] inline double fast_erfc(double x) noexcept {
    return std::erfc(x);
}

} // namespace l0::quant

#if __has_include(<l0/quant_extra.h>)
#include <l0/quant_extra.h>
#define L0_HAS_QUANT_EXTRA 1
#else
#define L0_HAS_QUANT_EXTRA 0
#endif

#if __has_include(<l0/quant_f32.h>)
#include <l0/quant_f32.h>
#define L0_HAS_QUANT_F32 1
#else
#define L0_HAS_QUANT_F32 0
#endif

#if __has_include(<l0/quant_f64.h>)
#include <l0/quant_f64.h>
#define L0_HAS_QUANT_F64 1
#else
#define L0_HAS_QUANT_F64 0
#endif

#if __has_include(<l0/quant_mc.h>)
#include <l0/quant_mc.h>
#define L0_HAS_QUANT_MC 1
#else
#define L0_HAS_QUANT_MC 0
#endif
