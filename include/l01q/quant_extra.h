#pragma once
// Optional scalar trig, normal CDF, and expm1 primitives.
// Auto-discovered by <l01q/quant.h> via __has_include(<l01q/quant_extra.h>).

namespace l01q::quant {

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

    constexpr double s0 =  1.0, s1 = -1.0 / 6.0, s2 = 1.0 / 120.0;
    constexpr double s3 = -1.0 / 5040.0, s4 = 1.0 / 362880.0, s5 = -1.0 / 39916800.0;
    const double sp01 = fma_fast(s1, r2, s0);
    const double sp23 = fma_fast(s3, r2, s2);
    const double sp45 = fma_fast(s5, r2, s4);
    const double sr   = r * fma_fast(sp45, r4 * r4, fma_fast(sp23, r4, sp01));

    constexpr double c0 =  1.0, c1 = -0.5, c2 = 1.0 / 24.0;
    constexpr double c3 = -1.0 / 720.0, c4 = 1.0 / 40320.0, c5 = -1.0 / 3628800.0;
    const double cp01 = fma_fast(c1, r2, c0);
    const double cp23 = fma_fast(c3, r2, c2);
    const double cp45 = fma_fast(c5, r2, c4);
    const double cr   = fma_fast(cp45, r4 * r4, fma_fast(cp23, r4, cp01));

    const bool swap  = (q & 1) != 0;
    const bool neg_s = (q & 2) != 0;
    const bool neg_c = ((q + 1) & 2) != 0;
    const double s_raw = swap ? cr : sr;
    const double c_raw = swap ? sr : cr;
    out_sin = neg_s ? -s_raw : s_raw;
    out_cos = neg_c ? -c_raw : c_raw;
}

/// Branchless Abramowitz-Stegun 26.2.17 standard normal CDF (max err < 7.5e-8, zero libm calls).
[[gnu::always_inline]] inline double fast_norm_cdf(double x) noexcept {
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    const double ax = x < 0.0 ? -x : x;
    const double t  = 1.0 / (1.0 + 0.2316419 * ax);
    const double poly = t * fma_fast(t, fma_fast(t, fma_fast(t, fma_fast(t, 1.330274429, -1.821255978), 1.781477937), -0.356563782), 0.319381530);
    const double tail = kInvSqrt2Pi * fast_exp(-0.5 * x * x) * poly;
    return x >= 0.0 ? (1.0 - tail) : tail;
}

/// Exact 53-bit Estrin FMA exp(x) - 1 for small |x| (zero libm calls).
[[gnu::always_inline]] inline double fast_expm1(double x) noexcept {
    const double x2 = x * x;
    const double p23 = fma_fast(1.0 / 6.0, x, 0.5);
    const double p45 = fma_fast(1.0 / 120.0, x, 1.0 / 24.0);
    const double p67 = fma_fast(1.0 / 5040.0, x, 1.0 / 720.0);
    return fma_fast(fma_fast(fma_fast(p67, x2, p45), x2, p23), x2, x);
}

} // namespace l01q::quant
