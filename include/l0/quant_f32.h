#pragma once
// Optional 8-wide AVX2 float32 vector math primitives (`__m256`).
// Auto-discovered by <l0/quant.h> via __has_include(<l0/quant_f32.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l0::quant {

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

} // namespace l0::quant
#endif
