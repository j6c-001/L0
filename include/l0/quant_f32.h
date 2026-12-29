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

[[gnu::always_inline]] inline __m256 fast_sincos_quad_v(__m256 x, int quad_offset) noexcept {
    const __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.63661977236758134308f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite split of pi/2 for accurate range reduction
    __m256 r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(1.57079625129699707031f), x);
    r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(7.549789948768648e-8f), r);
    const __m256 r2 = _mm256_mul_ps(r, r);

    __m256 sp = _mm256_fmadd_ps(_mm256_set1_ps(-1.9515295891e-4f), r2, _mm256_set1_ps(8.3321608736e-3f));
    sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.6666654611e-1f));
    const __m256 sin_r = _mm256_fmadd_ps(_mm256_mul_ps(sp, r2), r, r);

    __m256 cp = _mm256_fmadd_ps(_mm256_set1_ps(2.4433157118e-5f), r2, _mm256_set1_ps(-1.3887316255e-3f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.1666645683e-2f));
    cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-0.5f));
    const __m256 cos_r = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(1.0f));

    const __m256i qi = _mm256_add_epi32(_mm256_cvtps_epi32(qf), _mm256_set1_epi32(quad_offset));
    const __m256 use_cos = _mm256_castsi256_ps(_mm256_slli_epi32(qi, 31));
    const __m256 sign    = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(qi, _mm256_set1_epi32(2)), 30));
    return _mm256_xor_ps(_mm256_blendv_ps(sin_r, cos_r, use_cos), sign);
}

[[gnu::always_inline]] inline __m256 fast_sin_v(__m256 x) noexcept { return fast_sincos_quad_v(x, 0); }
[[gnu::always_inline]] inline __m256 fast_cos_v(__m256 x) noexcept { return fast_sincos_quad_v(x, 1); }

[[gnu::always_inline]] inline __m256 fast_acos_v(__m256 x) noexcept {
    const __m256 xc = _mm256_max_ps(_mm256_set1_ps(-1.0f), _mm256_min_ps(_mm256_set1_ps(1.0f), x));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), xc);
    __m256 p = _mm256_set1_ps(-0.0012624911f);
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps( 0.0066700901f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps(-0.0170881256f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps( 0.0308918810f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps(-0.0501743046f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps( 0.0889789874f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps(-0.2145988016f));
    p = _mm256_fmadd_ps(p, ax, _mm256_set1_ps( 1.5707963050f));
    const __m256 res = _mm256_mul_ps(p, _mm256_sqrt_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), ax)));
    const __m256 neg = _mm256_cmp_ps(xc, _mm256_setzero_ps(), _CMP_LT_OQ);
    return _mm256_blendv_ps(res, _mm256_sub_ps(_mm256_set1_ps(3.14159265358979323846f), res), neg);
}

[[gnu::always_inline]] inline __m256 fast_atan2_v(__m256 y, __m256 x) noexcept {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    const __m256 ay = _mm256_andnot_ps(sign_bit, y);
    const __m256 mn = _mm256_min_ps(ax, ay);
    const __m256 mx = _mm256_max_ps(ax, ay);
    const __m256 t  = _mm256_div_ps(mn, _mm256_max_ps(mx, _mm256_set1_ps(1e-30f)));
    const __m256 t2 = _mm256_mul_ps(t, t);
    __m256 p = _mm256_set1_ps( 0.0028662257f);
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(-0.0161657367f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps( 0.0429096138f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(-0.0752896400f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps( 0.1065626393f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(-0.1420889944f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps( 0.1999355085f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps(-0.3333314528f));
    p = _mm256_fmadd_ps(p, t2, _mm256_set1_ps( 1.0f));
    __m256 r = _mm256_mul_ps(t, p);
    const __m256 swap_m = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(1.57079632679489661923f), r), swap_m);
    const __m256 neg_x = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(_mm256_set1_ps(3.14159265358979323846f), r), neg_x);
    return _mm256_xor_ps(r, _mm256_and_ps(y, sign_bit));
}

} // namespace l0::quant
#endif
