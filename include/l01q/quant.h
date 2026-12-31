#pragma once

#include <l01q/hw.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l01q::quant {

/// Hardware-aware SIMD vector of doubles (defaults to hw::LANES_F64: 4 on AVX2, 8 on AVX-512, 2 on NEON).
template <std::size_t Lanes = hw::LANES_F64>
struct alignas(hw::VEC_BYTES) SimdVec {
    std::array<double, Lanes> v{};

    [[nodiscard]] constexpr double& operator[](std::size_t i) noexcept { return v[i]; }
    [[nodiscard]] constexpr double operator[](std::size_t i) const noexcept { return v[i]; }
};

/// Hardware FMA when available; plain `a * b + c` otherwise (avoids slow software libm `fma()` on WASM/non-FMA).
[[gnu::always_inline]] inline double fma_fast(double a, double b, double c) noexcept {
#if defined(__FMA__) || defined(__FMA4__) || defined(__ARM_FEATURE_FMA)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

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
    const double p01 = fma_fast(c1, r, c0);
    const double p23 = fma_fast(c3, r, c2);
    const double p45 = fma_fast(c5, r, c4);
    const double p67 = fma_fast(c7, r, c6);
    const double p89 = fma_fast(c9, r, c8);
    const double p03 = fma_fast(p23, r2, p01);
    const double p47 = fma_fast(p67, r2, p45);
    const double p8a = fma_fast(c10, r2, p89);
    const double p07 = fma_fast(p47, r4, p03);
    const double poly = fma_fast(p8a, r8, p07);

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

    const double q01 = fma_fast(a1, t2, a0);
    const double q23 = fma_fast(a3, t2, a2);
    const double q03 = fma_fast(q23, t4, q01);
    const double poly = fma_fast(a4, t4 * t4, q03);

    return fma_fast(static_cast<double>(e), kLn2, 2.0 * t * poly);
}

[[gnu::always_inline]] inline double fast_sqrt(double x) noexcept {
    return std::sqrt(x);
}

[[gnu::always_inline]] inline double fast_erfc(double x) noexcept {
    return std::erfc(x);
}

/// Branchless minimax fast_acos(x) on [-1, 1] (< 2e-7 max error, zero libm acos calls).
[[gnu::always_inline]] inline double fast_acos(double x) noexcept {
    const double xc = x > 1.0 ? 1.0 : (x < -1.0 ? -1.0 : x);
    const double ax = xc < 0.0 ? -xc : xc;
    double p = -0.0012624911;
    p = fma_fast(p, ax,  0.0066700901);
    p = fma_fast(p, ax, -0.0170881256);
    p = fma_fast(p, ax,  0.0308918810);
    p = fma_fast(p, ax, -0.0501743046);
    p = fma_fast(p, ax,  0.0889789874);
    p = fma_fast(p, ax, -0.2145988016);
    p = fma_fast(p, ax,  1.5707963050);
    const double res = p * fast_sqrt(1.0 - ax);
    return (xc < 0.0) ? (3.14159265358979323846 - res) : res;
}

/// Branchless octant-reduced minimax fast_atan2(y, x) (< 2e-7 max error, zero libm atan2 calls).
[[gnu::always_inline]] inline double fast_atan2(double y, double x) noexcept {
    const double ax = x < 0.0 ? -x : x;
    const double ay = y < 0.0 ? -y : y;
    const double mn = ax < ay ? ax : ay;
    const double mx = ax > ay ? ax : ay;
    const double t  = mn / (mx > 1e-30 ? mx : 1e-30);
    const double t2 = t * t;
    double p =  0.0028662257;
    p = fma_fast(p, t2, -0.0161657367);
    p = fma_fast(p, t2,  0.0429096138);
    p = fma_fast(p, t2, -0.0752896400);
    p = fma_fast(p, t2,  0.1065626393);
    p = fma_fast(p, t2, -0.1420889944);
    p = fma_fast(p, t2,  0.1999355085);
    p = fma_fast(p, t2, -0.3333314528);
    p = fma_fast(p, t2,  1.0);
    double r = t * p;
    if (ay > ax) r = 1.57079632679489661923 - r;
    if (x < 0.0) r = 3.14159265358979323846 - r;
    return (y < 0.0) ? -r : r;
}

} // namespace l01q::quant

#if __has_include(<l01q/quant_extra.h>)
#include <l01q/quant_extra.h>
#define L01Q_HAS_QUANT_EXTRA 1
#else
#define L01Q_HAS_QUANT_EXTRA 0
#endif

#if __has_include(<l01q/quant_f32.h>)
#include <l01q/quant_f32.h>
#define L01Q_HAS_QUANT_F32 1
#else
#define L01Q_HAS_QUANT_F32 0
#endif

#if __has_include(<l01q/quant_f64.h>)
#include <l01q/quant_f64.h>
#define L01Q_HAS_QUANT_F64 1
#else
#define L01Q_HAS_QUANT_F64 0
#endif

#if __has_include(<l01q/quant_mc.h>)
#include <l01q/quant_mc.h>
#define L01Q_HAS_QUANT_MC 1
#else
#define L01Q_HAS_QUANT_MC 0
#endif
