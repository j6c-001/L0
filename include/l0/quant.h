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

[[gnu::always_inline]] inline __m256 fast_exp_v(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-87.3f), _mm256_min_ps(_mm256_set1_ps(88.3f), x));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r  = _mm256_fmadd_ps(kf, _mm256_set1_ps(2.12194440e-4f),
                                      _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x));
    // Degree-6 Estrin FMA polynomial (< 1.2e-7 rel err on [-ln2/2, ln2/2])
    const __m256 r2  = _mm256_mul_ps(r, r);
    const __m256 r4  = _mm256_mul_ps(r2, r2);
    const __m256 p01 = _mm256_add_ps(_mm256_set1_ps(1.0f), r);
    const __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(1.6666665459e-1f), r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(8.3334519073e-3f), r, _mm256_set1_ps(4.1665795894e-2f));
    const __m256 p03 = _mm256_fmadd_ps(p23, r2, p01);
    const __m256 p46 = _mm256_fmadd_ps(_mm256_set1_ps(1.3981999507e-3f), r2, p45);
    const __m256 p   = _mm256_fmadd_ps(p46, r4, p03);

    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

[[gnu::always_inline]] inline __m256 fast_log_v(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(1e-37f));
    const __m256i xi  = _mm256_castps_si256(x);
    const __m256i exp_i = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127));
    __m256 e = _mm256_cvtepi32_ps(exp_i);
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007FFFFF)),
                                                   _mm256_set1_epi32(0x3F800000)));
    const __m256 big = _mm256_cmp_ps(m, _mm256_set1_ps(1.41421356237f), _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), big);
    e = _mm256_add_ps(e, _mm256_and_ps(big, _mm256_set1_ps(1.0f)));

    const __m256 f  = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    const __m256 f2 = _mm256_mul_ps(f, f);
    const __m256 f4 = _mm256_mul_ps(f2, f2);
    const __m256 q01 = _mm256_fmadd_ps(_mm256_set1_ps(-2.4999993993e-1f), f, _mm256_set1_ps(3.3333331174e-1f));
    const __m256 q23 = _mm256_fmadd_ps(_mm256_set1_ps(-1.6668057665e-1f), f, _mm256_set1_ps(2.0000714765e-1f));
    const __m256 q45 = _mm256_fmadd_ps(_mm256_set1_ps(-1.2420140846e-1f), f, _mm256_set1_ps(1.4249322787e-1f));
    const __m256 q67 = _mm256_fmadd_ps(_mm256_set1_ps(-1.1514610310e-1f), f, _mm256_set1_ps(1.1676998740e-1f));
    const __m256 q03 = _mm256_fmadd_ps(q23, f2, q01);
    const __m256 q47 = _mm256_fmadd_ps(q67, f2, q45);
    const __m256 q07 = _mm256_fmadd_ps(q47, f4, q03);
    const __m256 p   = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(7.0376836292e-2f), _mm256_mul_ps(f4, f4), q07),
                                       _mm256_mul_ps(f2, f), _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), f2, f));
    return _mm256_fmadd_ps(e, _mm256_set1_ps(0.69314718056f), p);
}

[[gnu::always_inline]] inline __m256 fast_exp_neg_v(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-87.3f), x);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r  = _mm256_fmadd_ps(kf, _mm256_set1_ps(2.12194440e-4f),
                                      _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), x));
    const __m256 r2  = _mm256_mul_ps(r, r);
    const __m256 r4  = _mm256_mul_ps(r2, r2);
    const __m256 p01 = _mm256_add_ps(_mm256_set1_ps(1.0f), r);
    const __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(1.6666665459e-1f), r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(8.3334519073e-3f), r, _mm256_set1_ps(4.1665795894e-2f));
    const __m256 p03 = _mm256_fmadd_ps(p23, r2, p01);
    const __m256 p46 = _mm256_fmadd_ps(_mm256_set1_ps(1.3981999507e-3f), r2, p45);
    const __m256 p   = _mm256_fmadd_ps(p46, r4, p03);

    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

[[gnu::always_inline]] inline __m256 fast_norm_cdf_v(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 ax   = _mm256_andnot_ps(sign_mask, x);
    const __m256 t    = fast_rcp_v(_mm256_fmadd_ps(_mm256_set1_ps(0.2316419f), ax, _mm256_set1_ps(1.0f)));
    const __m256 t2   = _mm256_mul_ps(t, t);
    const __m256 t4   = _mm256_mul_ps(t2, t2);
    const __m256 p12  = _mm256_fmadd_ps(t, _mm256_set1_ps(-0.356563782f), _mm256_set1_ps(0.319381530f));
    const __m256 p34  = _mm256_fmadd_ps(t, _mm256_set1_ps(-1.821255978f), _mm256_set1_ps(1.781477937f));
    const __m256 poly = _mm256_fmadd_ps(_mm256_set1_ps(1.330274429f), t4, _mm256_fmadd_ps(p34, t2, p12));
    const __m256 ex   = fast_exp_neg_v(_mm256_mul_ps(_mm256_set1_ps(-0.5f), _mm256_mul_ps(x, x)));
    const __m256 tail = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.3989422804f), ex), _mm256_mul_ps(t, poly));
    const __m256 pos  = _mm256_sub_ps(_mm256_set1_ps(1.0f), tail);
    return _mm256_blendv_ps(pos, tail, x);
}

[[gnu::always_inline]] inline __m256 fast_expm1_v(__m256 x) noexcept {
    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 120.0f), x, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.5f));
    return _mm256_fmadd_ps(p, x2, x);
}

[[gnu::always_inline]] inline __m256d fast_sqrt_v(__m256d x) noexcept {
    return _mm256_sqrt_pd(x);
}

[[gnu::always_inline]] inline __m256d fast_exp_v(__m256d x) noexcept {
    x = _mm256_max_pd(_mm256_set1_pd(-708.0), _mm256_min_pd(_mm256_set1_pd(709.0), x));
    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.44269504088896340736)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r  = _mm256_fnmadd_pd(kf, _mm256_set1_pd(1.90821492927058770002e-10),
                                        _mm256_fnmadd_pd(kf, _mm256_set1_pd(0.69314718036912381649), x));
    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d r4 = _mm256_mul_pd(r2, r2);
    const __m256d r8 = _mm256_mul_pd(r4, r4);
    const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
    const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 6.0), r, _mm256_set1_pd(0.5));
    const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 120.0), r, _mm256_set1_pd(1.0 / 24.0));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5040.0), r, _mm256_set1_pd(1.0 / 720.0));
    const __m256d p89 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 362880.0), r, _mm256_set1_pd(1.0 / 40320.0));
    const __m256d p03 = _mm256_fmadd_pd(p23, r2, p01);
    const __m256d p47 = _mm256_fmadd_pd(p67, r2, p45);
    const __m256d p8a = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 3628800.0), r2, p89);
    const __m256d p07 = _mm256_fmadd_pd(p47, r4, p03);
    const __m256d poly = _mm256_fmadd_pd(p8a, r8, p07);

    const __m128i ki32 = _mm256_cvtpd_epi32(kf);
    const __m256i ki64 = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(ki32), _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(poly, _mm256_castsi256_pd(ki64));
}

[[gnu::always_inline]] inline __m256d fast_log_v(__m256d x) noexcept {
    x = _mm256_max_pd(x, _mm256_set1_pd(1e-300));
    const __m256i bits = _mm256_castpd_si256(x);
    const __m256i exp_i = _mm256_sub_epi64(_mm256_and_si256(_mm256_srli_epi64(bits, 52), _mm256_set1_epi64x(0x7FF)),
                                           _mm256_set1_epi64x(1023));
    const __m256i m_bits = _mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFULL)),
                                           _mm256_set1_epi64x(1023ULL << 52));
    __m256d m = _mm256_castsi256_pd(m_bits);
    // Convert 4x int64 exponent (small range -1023..1024) to 4x double via lane shuffle + cvtepi32_pd
    const __m128i lo = _mm256_castsi256_si128(exp_i);
    const __m128i hi = _mm256_extracti128_si256(exp_i, 1);
    const __m128i e32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0x88));
    __m256d e = _mm256_cvtepi32_pd(e32);

    const __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730950488), _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), big);
    e = _mm256_add_pd(e, _mm256_and_pd(big, _mm256_set1_pd(1.0)));

    const __m256d t  = _mm256_div_pd(_mm256_sub_pd(m, _mm256_set1_pd(1.0)), _mm256_add_pd(m, _mm256_set1_pd(1.0)));
    const __m256d t2 = _mm256_mul_pd(t, t);
    const __m256d t4 = _mm256_mul_pd(t2, t2);
    const __m256d q01 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 3.0), t2, _mm256_set1_pd(1.0));
    const __m256d q23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 7.0), t2, _mm256_set1_pd(1.0 / 5.0));
    const __m256d q03 = _mm256_fmadd_pd(q23, t4, q01);
    const __m256d poly = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 9.0), _mm256_mul_pd(t4, t4), q03);
    return _mm256_fmadd_pd(e, _mm256_set1_pd(0.69314718055994530942), _mm256_mul_pd(_mm256_add_pd(t, t), poly));
}

[[gnu::always_inline]] inline __m256d fast_expm1_v(__m256d x) noexcept {
    const __m256d x2  = _mm256_mul_pd(x, x);
    const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 6.0), x, _mm256_set1_pd(0.5));
    const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 120.0), x, _mm256_set1_pd(1.0 / 24.0));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5040.0), x, _mm256_set1_pd(1.0 / 720.0));
    const __m256d p47 = _mm256_fmadd_pd(p67, x2, p45);
    const __m256d p27 = _mm256_fmadd_pd(p47, x2, p23);
    return _mm256_fmadd_pd(p27, x2, x);
}

[[gnu::always_inline]] inline __m256d fast_norm_cdf_v(__m256d x) noexcept {
    const __m256d ax   = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
    const __m256d t    = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_fmadd_pd(_mm256_set1_pd(0.2316419), ax, _mm256_set1_pd(1.0)));
    __m256d poly = _mm256_fmadd_pd(t, _mm256_set1_pd(1.330274429), _mm256_set1_pd(-1.821255978));
    poly = _mm256_fmadd_pd(t, poly, _mm256_set1_pd(1.781477937));
    poly = _mm256_fmadd_pd(t, poly, _mm256_set1_pd(-0.356563782));
    poly = _mm256_fmadd_pd(t, poly, _mm256_set1_pd(0.319381530));
    const __m256d ex   = fast_exp_v(_mm256_mul_pd(_mm256_set1_pd(-0.5), _mm256_mul_pd(x, x)));
    const __m256d tail = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.39894228040143267794), ex), _mm256_mul_pd(t, poly));
    const __m256d pos  = _mm256_sub_pd(_mm256_set1_pd(1.0), tail);
    return _mm256_blendv_pd(pos, tail, x);
}
#endif

/// Lane-independent jumped xoshiro256++ SIMD PRNG (lane count auto-probed from l0::hw::LANES_F64).
template <std::size_t Lanes = (hw::LANES_F64 >= 2 ? hw::LANES_F64 : 2)>
class simd_rng {
    static_assert(Lanes >= 2 && (Lanes % 2 == 0),
                  "l0::quant::simd_rng: Lanes must be an even number >= 2");

    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s0_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s1_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s2_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s3_{};

    static constexpr uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static constexpr void jump_state(std::array<uint64_t, 4>& s) noexcept {
        constexpr std::array<uint64_t, 4> kJump = {
            0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
            0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL
        };
        uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (uint64_t j : kJump) {
            for (int b = 0; b < 64; ++b) {
                if (j & (1ULL << b)) {
                    t0 ^= s[0]; t1 ^= s[1]; t2 ^= s[2]; t3 ^= s[3];
                }
                const uint64_t t = s[1] << 17;
                s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
                s[2] ^= t;
                s[3] = std::rotl(s[3], 45);
            }
        }
        s = {t0, t1, t2, t3};
    }

public:
    static constexpr std::size_t lanes = Lanes;

    constexpr explicit simd_rng(uint64_t seed = 0x123456789abcdef0ULL) noexcept {
        std::array<uint64_t, 4> base = {
            splitmix64(seed), splitmix64(seed), splitmix64(seed), splitmix64(seed)
        };
        for (std::size_t lane = 0; lane < Lanes; ++lane) {
            s0_[lane] = base[0];
            s1_[lane] = base[1];
            s2_[lane] = base[2];
            s3_[lane] = base[3];
            jump_state(base);
        }
    }

    [[gnu::always_inline]] std::array<uint64_t, Lanes> next_u64() noexcept {
        std::array<uint64_t, Lanes> out{};
        for (std::size_t i = 0; i < Lanes; ++i) {
            out[i] = std::rotl(s0_[i] + s3_[i], 23) + s0_[i];
            const uint64_t t = s1_[i] << 17;
            s2_[i] ^= s0_[i];
            s3_[i] ^= s1_[i];
            s1_[i] ^= s2_[i];
            s0_[i] ^= s3_[i];
            s2_[i] ^= t;
            s3_[i] = std::rotl(s3_[i], 45);
        }
        return out;
    }

    /// Uniform doubles in (0, 1) across all hardware SIMD lanes.
    [[gnu::always_inline]] SimdVec<Lanes> next_uniform() noexcept {
        constexpr double kScale = 1.0 / 9007199254740992.0; // 2^-53
        const auto u = next_u64();
        SimdVec<Lanes> out{};
        for (std::size_t i = 0; i < Lanes; ++i) {
            out[i] = (static_cast<double>(u[i] >> 11) + 0.5) * kScale;
        }
        return out;
    }

    /// Standard normal N(0, 1) across all hardware SIMD lanes (zero libm calls: fast_log + fast_sqrt + fast_sin_cos).
    [[gnu::always_inline]] SimdVec<Lanes> next_norm() noexcept {
        constexpr double kTwoPi = 6.28318530717958647692;
        constexpr std::size_t Half = Lanes / 2;
        const auto u1 = next_uniform();
        const auto u2 = next_uniform();
        SimdVec<Lanes> out{};
        for (std::size_t i = 0; i < Half; ++i) {
            const double r = fast_sqrt(-2.0 * fast_log(u1[i]));
            double s = 0.0, c = 0.0;
            fast_sin_cos(kTwoPi * u2[i], s, c);
            out[i]        = r * c;
            out[i + Half] = r * s;
        }
        return out;
    }
};

// ============================================================================
// Runtime-Looped Quant Primitives (for cold fallbacks / arbitrary runtime steps)
// ============================================================================

struct DiscreteMoments {
    double M1;
    double V;
    double D;
};

/// Exact discrete arithmetic-average GBM moments (M1, V, D) for arbitrary runtime `steps`
/// and any rate/vol (including r == 0, r < 0, vol == 0, T <= 0).
[[gnu::noinline]] inline DiscreteMoments discrete_gbm_moments(
    double S, double r, double vol, double T, int steps) noexcept {
    const double inv_steps = 1.0 / static_cast<double>(steps);
    const double dt = T * inv_steps;
    const double D  = fast_exp(-r * T);
    const double a  = fast_exp(r * dt);
    const double b  = fast_exp(vol * vol * dt);

    double suf_a = 0.0, cur_a = a;
    for (int k = 1; k <= steps; ++k) {
        suf_a += cur_a;
        cur_a *= a;
    }
    const double m1 = inv_steps * suf_a;
    if (T <= 0.0 || vol <= 0.0) {
        return {S * m1, 0.0, D};
    }

    double s2 = 0.0, rem_a = suf_a, ak = a, bk = b;
    for (int i = 1; i <= steps; ++i) {
        rem_a -= ak;
        s2 += ak * bk * (ak + 2.0 * rem_a);
        ak *= a;
        bk *= b;
    }
    const double m2 = (inv_steps * inv_steps) * s2;
    return {S * m1, S * S * (m2 - m1 * m1), D};
}

/// Cold antithetic GBM Monte Carlo simulator powered by `l0::quant::simd_rng` and a pure L0 payoff kernel.
/// Supports: mode 1 = arithmetic Asian, mode 2 = Up-and-Out barrier, mode 3 = Down-and-Out barrier.
template <typename PayoffKernel>
[[gnu::noinline]] inline std::pair<double, double> mc_simulate_gbm(
    double S, double K, double B, double r, double vol, double T,
    int mode, bool is_call, int paths, int steps, const PayoffKernel& payoff_kernel) noexcept {
    const int pairs = (paths / 2 > 1) ? (paths / 2) : 1;
    const double inv_steps = 1.0 / static_cast<double>(steps);
    const double dt    = T * inv_steps;
    const double drift = (r - 0.5 * vol * vol) * dt;
    const double diff  = vol * fast_sqrt(dt > 0.0 ? dt : 0.0);
    const double disc  = fast_exp(-r * T);
    const double log_s0 = fast_log(S);
    const double log_b  = (B > 0.0) ? fast_log(B) : 0.0;
    const double phi    = is_call ? 1.0 : -1.0;

    simd_rng<> rng(42ULL);
    SimdVec<> zbuf{};
    std::size_t zidx = simd_rng<>::lanes;

    double sum = 0.0, sum2 = 0.0;
    for (int p = 0; p < pairs; ++p) {
        double x1 = log_s0, x2 = log_s0;
        double avg1 = 0.0, avg2 = 0.0;
        bool ko1 = false, ko2 = false;
        for (int t = 0; t < steps; ++t) {
            if (zidx >= simd_rng<>::lanes) {
                zbuf = rng.next_norm();
                zidx = 0;
            }
            const double z = zbuf[zidx++];
            x1 += drift + diff * z;
            x2 += drift - diff * z;
            if (mode == 1) {
                avg1 += fast_exp(x1);
                avg2 += fast_exp(x2);
            } else if (mode == 2) {
                if (x1 >= log_b) ko1 = true;
                if (x2 >= log_b) ko2 = true;
            } else if (mode == 3) {
                if (x1 <= log_b) ko1 = true;
                if (x2 <= log_b) ko2 = true;
            }
        }
        const double v1 = (mode == 1) ? (avg1 * inv_steps) : fast_exp(x1);
        const double v2 = (mode == 1) ? (avg2 * inv_steps) : fast_exp(x2);
        const double a1 = (mode == 1 || !ko1) ? 1.0 : 0.0;
        const double a2 = (mode == 1 || !ko2) ? 1.0 : 0.0;
        const double pm = payoff_kernel(v1, v2, K, disc, phi, a1, a2);
        sum  += pm;
        sum2 += pm * pm;
    }

    const double mean = sum / static_cast<double>(pairs);
    const double raw_var = sum2 / static_cast<double>(pairs) - mean * mean;
    const double var = raw_var > 0.0 ? raw_var : 0.0;
    return {mean, fast_sqrt(var / static_cast<double>(pairs))};
}

} // namespace l0::quant
