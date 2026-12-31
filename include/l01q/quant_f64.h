#pragma once
// Optional 4-wide AVX2 double-precision vector math primitives (`__m256d`).
// Auto-discovered by <l01q/quant.h> via __has_include(<l01q/quant_f64.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l01q::quant {

[[gnu::always_inline]] inline __m256d fast_sqrt_v(__m256d x) noexcept {
    return _mm256_sqrt_pd(x);
}

// 1/sqrt(x) to ~35 bits (~1.2e-10 rel err) via 12-bit rsqrt_ps + 1 cubic refinement step.
[[gnu::always_inline]] inline __m256d fast_rsqrt_v(__m256d x) noexcept {
    const __m256d y0 = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(x)));
    const __m256d e  = _mm256_fnmadd_pd(x, _mm256_mul_pd(y0, y0), _mm256_set1_pd(1.0));
    const __m256d p  = _mm256_fmadd_pd(e, _mm256_set1_pd(0.375), _mm256_set1_pd(0.5));
    return _mm256_fmadd_pd(_mm256_mul_pd(y0, e), p, y0);
}

// Branchless degree-5 Chebyshev Horner exp(x) accurate to ~4e-11 on x in [-0.20, 0].
[[gnu::always_inline]] inline __m256d fast_exp_small_v(__m256d x) noexcept {
    __m256d p = _mm256_fmadd_pd(x, _mm256_set1_pd(0.0075430046357164802), _mm256_set1_pd(0.041491915971173889));
    p = _mm256_fmadd_pd(x, p, _mm256_set1_pd(0.16664869216983141));
    p = _mm256_fmadd_pd(x, p, _mm256_set1_pd(0.49999916104830083));
    p = _mm256_fmadd_pd(x, p, _mm256_set1_pd(0.99999998564769343));
    return _mm256_fmadd_pd(x, p, _mm256_set1_pd(0.9999999999601481));
}

// Branchless degree-5 Chebyshev Estrin exp(-x) accurate to ~4e-11 on x in [0, 0.20].
[[gnu::always_inline]] inline __m256d fast_exp_neg_small_v(__m256d x) noexcept {
    const __m256d x2 = _mm256_mul_pd(x, x);
    const __m256d p0 = _mm256_fmadd_pd(x, _mm256_set1_pd(-0.99999998564769343), _mm256_set1_pd(0.9999999999601481));
    const __m256d p1 = _mm256_fmadd_pd(x, _mm256_set1_pd(-0.16664869216983141), _mm256_set1_pd(0.49999916104830083));
    const __m256d p2 = _mm256_fmadd_pd(x, _mm256_set1_pd(-0.0075430046357164802), _mm256_set1_pd(0.041491915971173889));
    return _mm256_fmadd_pd(x2, _mm256_fmadd_pd(x2, p2, p1), p0);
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

[[gnu::always_inline]] inline __m256d fast_sincos_quad_v(__m256d x, int quad_offset) noexcept {
    const __m256d qf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(0.63661977236758134308)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(qf, _mm256_set1_pd(1.57079632679489655800), x);
    r = _mm256_fnmadd_pd(qf, _mm256_set1_pd(6.12323399573676603587e-17), r);
    const __m256d r2 = _mm256_mul_pd(r, r);

    __m256d sp = _mm256_fmadd_pd(_mm256_set1_pd(-1.0 / 39916800.0), r2, _mm256_set1_pd(1.0 / 362880.0));
    sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(-1.0 / 5040.0));
    sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd( 1.0 / 120.0));
    sp = _mm256_fmadd_pd(sp, r2, _mm256_set1_pd(-1.0 / 6.0));
    const __m256d sin_r = _mm256_fmadd_pd(_mm256_mul_pd(sp, r2), r, r);

    __m256d cp = _mm256_fmadd_pd(_mm256_set1_pd(-1.0 / 3628800.0), r2, _mm256_set1_pd(1.0 / 40320.0));
    cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(-1.0 / 720.0));
    cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd( 1.0 / 24.0));
    cp = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(-0.5));
    const __m256d cos_r = _mm256_fmadd_pd(cp, r2, _mm256_set1_pd(1.0));

    const __m128i qi32 = _mm_add_epi32(_mm256_cvtpd_epi32(qf), _mm_set1_epi32(quad_offset));
    const __m256i qi64 = _mm256_cvtepi32_epi64(qi32);
    const __m256d use_cos = _mm256_castsi256_pd(_mm256_slli_epi64(qi64, 63));
    const __m256d sign    = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_and_si256(qi64, _mm256_set1_epi64x(2)), 62));
    return _mm256_xor_pd(_mm256_blendv_pd(sin_r, cos_r, use_cos), sign);
}

[[gnu::always_inline]] inline __m256d fast_sin_v(__m256d x) noexcept { return fast_sincos_quad_v(x, 0); }
[[gnu::always_inline]] inline __m256d fast_cos_v(__m256d x) noexcept { return fast_sincos_quad_v(x, 1); }

[[gnu::always_inline]] inline __m256d fast_acos_v(__m256d x) noexcept {
    const __m256d xc = _mm256_max_pd(_mm256_set1_pd(-1.0), _mm256_min_pd(_mm256_set1_pd(1.0), x));
    const __m256d ax = _mm256_andnot_pd(_mm256_set1_pd(-0.0), xc);
    __m256d p = _mm256_set1_pd(-0.0012624911);
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd( 0.0066700901));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd(-0.0170881256));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd( 0.0308918810));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd(-0.0501743046));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd( 0.0889789874));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd(-0.2145988016));
    p = _mm256_fmadd_pd(p, ax, _mm256_set1_pd( 1.5707963050));
    const __m256d res = _mm256_mul_pd(p, _mm256_sqrt_pd(_mm256_sub_pd(_mm256_set1_pd(1.0), ax)));
    const __m256d neg = _mm256_cmp_pd(xc, _mm256_setzero_pd(), _CMP_LT_OQ);
    return _mm256_blendv_pd(res, _mm256_sub_pd(_mm256_set1_pd(3.14159265358979323846), res), neg);
}

[[gnu::always_inline]] inline __m256d fast_atan2_v(__m256d y, __m256d x) noexcept {
    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(sign_bit, x);
    const __m256d ay = _mm256_andnot_pd(sign_bit, y);
    const __m256d mn = _mm256_min_pd(ax, ay);
    const __m256d mx = _mm256_max_pd(ax, ay);
    const __m256d t  = _mm256_div_pd(mn, _mm256_max_pd(mx, _mm256_set1_pd(1e-30)));
    const __m256d t2 = _mm256_mul_pd(t, t);
    __m256d p = _mm256_set1_pd( 0.0028662257);
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(-0.0161657367));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd( 0.0429096138));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(-0.0752896400));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd( 0.1065626393));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(-0.1420889944));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd( 0.1999355085));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(-0.3333314528));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd( 1.0));
    __m256d r = _mm256_mul_pd(t, p);
    const __m256d swap_m = _mm256_cmp_pd(ay, ax, _CMP_GT_OQ);
    r = _mm256_blendv_pd(r, _mm256_sub_pd(_mm256_set1_pd(1.57079632679489661923), r), swap_m);
    const __m256d neg_x = _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_LT_OQ);
    r = _mm256_blendv_pd(r, _mm256_sub_pd(_mm256_set1_pd(3.14159265358979323846), r), neg_x);
    return _mm256_xor_pd(r, _mm256_and_pd(y, sign_bit));
}

} // namespace l01q::quant
#endif

#if __has_include(<l01q/quant_f64_extra.h>)
#include <l01q/quant_f64_extra.h>
#define L01Q_HAS_QUANT_F64_EXTRA 1
#else
#define L01Q_HAS_QUANT_F64_EXTRA 0
#endif
