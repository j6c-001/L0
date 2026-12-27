#pragma once
// Optional 4-wide AVX2 double-precision vector math primitives (`__m256d`).
// Auto-discovered by <l0/quant.h> via __has_include(<l0/quant_f64.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l0::quant {

[[gnu::always_inline]] inline __m256d fast_sqrt_v(__m256d x) noexcept {
    return _mm256_sqrt_pd(x);
}

// 1/sqrt(x) to ~35 bits (~4e-11 rel err) via 12-bit rsqrt_ps + 1 cubic refinement step (4 FMAs).
[[gnu::always_inline]] inline __m256d fast_rsqrt_v(__m256d x) noexcept {
    const __m256d one  = _mm256_set1_pd(1.0);
    const __m256d y0   = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(x)));
    const __m256d e    = _mm256_fnmadd_pd(x, _mm256_mul_pd(y0, y0), one);
    const __m256d poly = _mm256_fmadd_pd(e, _mm256_fmadd_pd(e, _mm256_set1_pd(0.375), _mm256_set1_pd(0.5)), one);
    return _mm256_mul_pd(y0, poly);
}

// Branchless degree-5 Chebyshev Estrin exp(x) accurate to ~4e-11 on x in [-0.20, 0].
[[gnu::always_inline]] inline __m256d fast_exp_small_v(__m256d x) noexcept {
    const __m256d x2  = _mm256_mul_pd(x, x);
    const __m256d p01 = _mm256_fmadd_pd(x, _mm256_set1_pd(0.99999998564769343), _mm256_set1_pd(0.9999999999601481));
    const __m256d p23 = _mm256_fmadd_pd(x, _mm256_set1_pd(0.16664869216983141), _mm256_set1_pd(0.49999916104830083));
    const __m256d p45 = _mm256_fmadd_pd(x, _mm256_set1_pd(0.0075430046357164802), _mm256_set1_pd(0.041491915971173889));
    return _mm256_fmadd_pd(x2, _mm256_fmadd_pd(x2, p45, p23), p01);
}

[[gnu::always_inline]] inline __m256d fast_exp_v(__m256d x) noexcept {
    x = _mm256_max_pd(_mm256_set1_pd(-708.0), _mm256_min_pd(_mm256_set1_pd(709.0), x));
    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.44269504088896340736)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r  = _mm256_fnmadd_pd(kf, _mm256_set1_pd(1.90821492927058770002e-10),
                                        _mm256_fnmadd_pd(kf, _mm256_set1_pd(0.69314718036912381649), x));
    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d r4 = _mm256_mul_pd(r2, r2);
    const __m256d p01 = _mm256_add_pd(_mm256_set1_pd(1.0), r);
    const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 6.0), r, _mm256_set1_pd(0.5));
    const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 120.0), r, _mm256_set1_pd(1.0 / 24.0));
    const __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5040.0), r, _mm256_set1_pd(1.0 / 720.0));
    const __m256d p03 = _mm256_fmadd_pd(p23, r2, p01);
    const __m256d p47 = _mm256_fmadd_pd(p67, r2, p45);
    const __m256d poly = _mm256_fmadd_pd(_mm256_fmadd_pd(_mm256_set1_pd(1.0 / 40320.0), r4, p47), r4, p03);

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
    return _mm256_fmadd_pd(_mm256_fmadd_pd(p45, x2, p23), x2, x);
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

} // namespace l0::quant
#endif
