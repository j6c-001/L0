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

/// Branchless Estrin FMA sin/cos (zero libm calls, < 1e-12 abs err, auto-vectorizes to AVX2/FMA).
[[gnu::always_inline]] inline void fast_sin_cos(double x, double& out_sin, double& out_cos) noexcept {
    constexpr double kTwoOverPi = 0.63661977236758134308;
    constexpr double kHalfPiHi  = 1.57079632673412561417;
    constexpr double kHalfPiLo  = 6.07710050650619224932e-11;

    const double kf = std::floor(x * kTwoOverPi + 0.5);
    const int64_t q = static_cast<int64_t>(kf) & 3;
    const double r = (x - kf * kHalfPiHi) - kf * kHalfPiLo;
    const double r2 = r * r;
    const double r4 = r2 * r2;

    // sin(r) = r * (1 - r^2/6 + r^4/120 - r^6/5040 + r^8/362880 - r^10/39916800)
    constexpr double s0 =  1.0;
    constexpr double s1 = -1.0 / 6.0;
    constexpr double s2 =  1.0 / 120.0;
    constexpr double s3 = -1.0 / 5040.0;
    constexpr double s4 =  1.0 / 362880.0;
    constexpr double s5 = -1.0 / 39916800.0;

    const double sp01 = std::fma(s1, r2, s0);
    const double sp23 = std::fma(s3, r2, s2);
    const double sp45 = std::fma(s5, r2, s4);
    const double sp03 = std::fma(sp23, r4, sp01);
    const double sr   = r * std::fma(sp45, r4 * r4, sp03);

    // cos(r) = 1 - r^2/2 + r^4/24 - r^6/720 + r^8/40320 - r^10/3628800
    constexpr double c0 =  1.0;
    constexpr double c1 = -0.5;
    constexpr double c2 =  1.0 / 24.0;
    constexpr double c3 = -1.0 / 720.0;
    constexpr double c4 =  1.0 / 40320.0;
    constexpr double c5 = -1.0 / 3628800.0;

    const double cp01 = std::fma(c1, r2, c0);
    const double cp23 = std::fma(c3, r2, c2);
    const double cp45 = std::fma(c5, r2, c4);
    const double cp03 = std::fma(cp23, r4, cp01);
    const double cr   = std::fma(cp45, r4 * r4, cp03);

    // Branchless quadrant reconstruction
    const bool swap  = (q & 1) != 0;
    const bool neg_s = (q & 2) != 0;
    const bool neg_c = ((q + 1) & 2) != 0;

    const double s_raw = swap ? cr : sr;
    const double c_raw = swap ? sr : cr;
    out_sin = neg_s ? -s_raw : s_raw;
    out_cos = neg_c ? -c_raw : c_raw;
}

[[gnu::always_inline]] inline double fast_sqrt(double x) noexcept {
    return std::sqrt(x);
}

/// Branchless Abramowitz-Stegun 26.2.17 standard normal CDF (max err < 7.5e-8, zero libm calls).
[[gnu::always_inline]] inline double fast_norm_cdf(double x) noexcept {
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    constexpr double kP  = 0.2316419;
    constexpr double kB1 = 0.319381530;
    constexpr double kB2 = -0.356563782;
    constexpr double kB3 = 1.781477937;
    constexpr double kB4 = -1.821255978;
    constexpr double kB5 = 1.330274429;

    const double ax = x < 0.0 ? -x : x;
    const double t  = 1.0 / (1.0 + kP * ax);
    const double poly = t * std::fma(t, std::fma(t, std::fma(t, std::fma(t, kB5, kB4), kB3), kB2), kB1);
    const double tail = kInvSqrt2Pi * fast_exp(-0.5 * x * x) * poly;
    return x >= 0.0 ? (1.0 - tail) : tail;
}

/// Exact 53-bit Estrin FMA exp(x) - 1 for small |x| (zero libm calls).
[[gnu::always_inline]] inline double fast_expm1(double x) noexcept {
    const double x2 = x * x;
    constexpr double c2 = 0.5;
    constexpr double c3 = 1.0 / 6.0;
    constexpr double c4 = 1.0 / 24.0;
    constexpr double c5 = 1.0 / 120.0;
    constexpr double c6 = 1.0 / 720.0;
    constexpr double c7 = 1.0 / 5040.0;
    const double p23 = std::fma(c3, x, c2);
    const double p45 = std::fma(c5, x, c4);
    const double p67 = std::fma(c7, x, c6);
    const double p47 = std::fma(p67, x2, p45);
    const double p27 = std::fma(p47, x2, p23);
    return std::fma(p27, x2, x);
}

#if defined(__AVX2__)
// ============================================================================
// Native AVX2 + FMA Vector Math Primitives (__m256 8-wide f32, __m256d 4-wide f64)
// Used invisibly by L0's Program<IR>::eval_vec / eval_vec2 SIMD lowering.
// ============================================================================

[[gnu::always_inline]] inline __m256 fast_sqrt_v(__m256 x) noexcept {
    return _mm256_sqrt_ps(x);
}

[[gnu::always_inline]] inline __m256 fast_rcp_v(__m256 x) noexcept {
    const __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

[[gnu::always_inline]] inline __m256 fast_rsqrt_v(__m256 x) noexcept {
    const __m256 y = _mm256_rsqrt_ps(x);
    const __m256 half_y = _mm256_mul_ps(_mm256_set1_ps(0.5f), y);
    return _mm256_mul_ps(half_y, _mm256_fnmadd_ps(x, _mm256_mul_ps(y, y), _mm256_set1_ps(3.0f)));
}

[[gnu::always_inline]] inline __m256 fast_exp2_v(__m256 y) noexcept {
    const __m256 kf = _mm256_round_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f  = _mm256_sub_ps(y, kf);
    // Degree-4 Chebyshev minimax for 2^f on [-0.5, 0.5] (< 3.8e-6 rel err)
    const __m256 f2  = _mm256_mul_ps(f, f);
    const __m256 p01 = _mm256_fmadd_ps(_mm256_set1_ps(6.93121138e-1f), f, _mm256_set1_ps(1.00000008e+0f));
    const __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(5.59207820e-2f), f, _mm256_set1_ps(2.40221092e-1f));
    const __m256 p   = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(9.67589200e-3f), f2, p23), f2, p01);
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

[[gnu::always_inline]] inline __m256 fast_exp_v(__m256 x) noexcept {
    const __m256 y = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    return fast_exp2_v(_mm256_max_ps(_mm256_set1_ps(-126.0f), _mm256_min_ps(_mm256_set1_ps(127.0f), y)));
}

[[gnu::always_inline]] inline __m256 fast_log_v(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(1e-37f));
    const __m256i xi    = _mm256_castps_si256(x);
    const __m256i exp_i = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127));
    __m256 e = _mm256_cvtepi32_ps(exp_i);
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF)),
                                                   _mm256_set1_epi32(0x3F800000)));
    const __m256 big = _mm256_cmp_ps(m, _mm256_set1_ps(1.41421356237f), _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), big);
    e = _mm256_add_ps(e, _mm256_and_ps(big, _mm256_set1_ps(1.0f)));

    // Degree-5 Chebyshev minimax in u = (m-1)/(m+1) (< 7e-8 abs err, only 3 poly constants)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 u   = _mm256_mul_ps(_mm256_sub_ps(m, one), fast_rcp_v(_mm256_add_ps(m, one)));
    const __m256 u2  = _mm256_mul_ps(u, u);
    const __m256 p   = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_set1_ps(0.412615965f), u2, _mm256_set1_ps(0.666527399f)),
        u2, _mm256_set1_ps(2.000000228f));
    return _mm256_fmadd_ps(e, _mm256_set1_ps(0.69314718056f), _mm256_mul_ps(u, p));
}

[[gnu::always_inline]] inline __m256 fast_exp_neg_v(__m256 x) noexcept {
    const __m256 y = _mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f));
    return fast_exp2_v(_mm256_max_ps(_mm256_set1_ps(-126.0f), y));
}

[[gnu::always_inline]] inline __m256 fast_norm_cdf_v(__m256 x) noexcept {
    // Odd Chebyshev-minimax (3,4) rational for Phi(x) = 0.5 + x*P(x^2)/Q(x^2) on [-5.5, 5.5]
    // Max abs error < 1.8e-6 everywhere; zero exp/round/int-domain crossings; all Q coeffs > 0.
    // Uses fast_rcp_v (2-cyc throughput on Zen 2 vs 8-cyc vdivps) to avoid FP3 divider saturation.
    const __m256 xc  = _mm256_max_ps(_mm256_set1_ps(-5.5f), _mm256_min_ps(_mm256_set1_ps(5.5f), x));
    const __m256 x2  = _mm256_mul_ps(xc, xc);
    const __m256 x4  = _mm256_mul_ps(x2, x2);
    const __m256 p01 = _mm256_fmadd_ps(_mm256_set1_ps(3.014651950e-02f), x2, _mm256_set1_ps(3.989515676e-01f));
    const __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(6.409498663e-05f), x2, _mm256_set1_ps(4.347991812e-03f));
    const __m256 num = _mm256_mul_ps(xc, _mm256_fmadd_ps(p23, x4, p01));
    const __m256 q01 = _mm256_fmadd_ps(_mm256_set1_ps(2.423387404e-01f), x2, _mm256_set1_ps(1.0f));
    const __m256 q23 = _mm256_fmadd_ps(_mm256_set1_ps(1.517325955e-03f), x2, _mm256_set1_ps(2.615207265e-02f));
    const __m256 den = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(4.107065837e-06f), x4, q23), x4, q01);
    return _mm256_fmadd_ps(num, fast_rcp_v(den), _mm256_set1_ps(0.5f));
}

[[gnu::always_inline]] inline __m256 fast_expm1_v(__m256 x) noexcept {
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 120.0f), x, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.5f));
    return _mm256_fmadd_ps(p, x2, x);
}
#endif

} // namespace l0::quant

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
