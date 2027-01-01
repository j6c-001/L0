#pragma once
// Optional 8-wide AVX2 float32 vector math primitives (`__m256`).
// Auto-discovered by <l01q/quant.h> via __has_include(<l01q/quant_f32.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l01q::quant {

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

} // namespace l01q::quant

#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>

namespace l01q::quant {

[[gnu::always_inline]] inline v128_t wasm_fmadd_f32x4(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_f32x4_add(wasm_f32x4_mul(a, b), c);
}

[[gnu::always_inline]] inline v128_t wasm_fnmadd_f32x4(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_f32x4_sub(c, wasm_f32x4_mul(a, b));
}

[[gnu::always_inline]] inline v128_t fast_sqrt_v(v128_t x) noexcept {
    return wasm_f32x4_sqrt(x);
}

[[gnu::always_inline]] inline v128_t fast_rcp_v(v128_t x) noexcept {
    return wasm_f32x4_div(wasm_f32x4_splat(1.0f), x);
}

[[gnu::always_inline]] inline v128_t fast_rsqrt_v(v128_t x) noexcept {
    return wasm_f32x4_div(wasm_f32x4_splat(1.0f), wasm_f32x4_sqrt(x));
}

[[gnu::always_inline]] inline v128_t fast_exp2_v(v128_t y) noexcept {
    const v128_t kf = wasm_f32x4_nearest(y);
    const v128_t f  = wasm_f32x4_sub(y, kf);
    const v128_t f2 = wasm_f32x4_mul(f, f);
    const v128_t p01 = wasm_fmadd_f32x4(wasm_f32x4_splat(6.93121138e-1f), f, wasm_f32x4_splat(1.00000008e+0f));
    const v128_t p23 = wasm_fmadd_f32x4(wasm_f32x4_splat(5.59207820e-2f), f, wasm_f32x4_splat(2.40221092e-1f));
    const v128_t p   = wasm_fmadd_f32x4(wasm_fmadd_f32x4(wasm_f32x4_splat(9.67589200e-3f), f2, p23), f2, p01);
    const v128_t ki  = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(kf), wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, ki);
}

[[gnu::always_inline]] inline v128_t fast_exp_v(v128_t x) noexcept {
    const v128_t y = wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504088896341f));
    return fast_exp2_v(wasm_f32x4_pmax(wasm_f32x4_splat(-126.0f), wasm_f32x4_pmin(wasm_f32x4_splat(127.0f), y)));
}

[[gnu::always_inline]] inline v128_t fast_log_v(v128_t x) noexcept {
    x = wasm_f32x4_pmax(x, wasm_f32x4_splat(1e-37f));
    const v128_t exp_i = wasm_i32x4_sub(wasm_u32x4_shr(x, 23), wasm_i32x4_splat(127));
    v128_t e = wasm_f32x4_convert_i32x4(exp_i);
    v128_t m = wasm_v128_or(wasm_v128_and(x, wasm_i32x4_splat(0x007FFFFF)),
                            wasm_i32x4_splat(0x3F800000));
    const v128_t big = wasm_f32x4_gt(m, wasm_f32x4_splat(1.41421356237f));
    m = wasm_v128_bitselect(wasm_f32x4_mul(m, wasm_f32x4_splat(0.5f)), m, big);
    e = wasm_f32x4_add(e, wasm_v128_and(big, wasm_f32x4_splat(1.0f)));

    const v128_t one = wasm_f32x4_splat(1.0f);
    const v128_t u   = wasm_f32x4_div(wasm_f32x4_sub(m, one), wasm_f32x4_add(m, one));
    const v128_t u2  = wasm_f32x4_mul(u, u);
    const v128_t p   = wasm_fmadd_f32x4(
        wasm_fmadd_f32x4(wasm_f32x4_splat(0.412615965f), u2, wasm_f32x4_splat(0.666527399f)),
        u2, wasm_f32x4_splat(2.000000228f));
    return wasm_fmadd_f32x4(e, wasm_f32x4_splat(0.69314718056f), wasm_f32x4_mul(u, p));
}

[[gnu::always_inline]] inline v128_t fast_exp_neg_v(v128_t x) noexcept {
    const v128_t y = wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504088896341f));
    return fast_exp2_v(wasm_f32x4_pmax(wasm_f32x4_splat(-126.0f), y));
}

[[gnu::always_inline]] inline v128_t fast_norm_cdf_v(v128_t x) noexcept {
    const v128_t xc  = wasm_f32x4_pmax(wasm_f32x4_splat(-5.5f), wasm_f32x4_pmin(wasm_f32x4_splat(5.5f), x));
    const v128_t x2  = wasm_f32x4_mul(xc, xc);
    const v128_t x4  = wasm_f32x4_mul(x2, x2);
    const v128_t p01 = wasm_fmadd_f32x4(wasm_f32x4_splat(3.014651950e-02f), x2, wasm_f32x4_splat(3.989515676e-01f));
    const v128_t p23 = wasm_fmadd_f32x4(wasm_f32x4_splat(6.409498663e-05f), x2, wasm_f32x4_splat(4.347991812e-03f));
    const v128_t num = wasm_f32x4_mul(xc, wasm_fmadd_f32x4(p23, x4, p01));
    const v128_t q01 = wasm_fmadd_f32x4(wasm_f32x4_splat(2.423387404e-01f), x2, wasm_f32x4_splat(1.0f));
    const v128_t q23 = wasm_fmadd_f32x4(wasm_f32x4_splat(1.517325955e-03f), x2, wasm_f32x4_splat(2.615207265e-02f));
    const v128_t den = wasm_fmadd_f32x4(wasm_fmadd_f32x4(wasm_f32x4_splat(4.107065837e-06f), x4, q23), x4, q01);
    return wasm_f32x4_add(wasm_f32x4_div(num, den), wasm_f32x4_splat(0.5f));
}

[[gnu::always_inline]] inline v128_t fast_expm1_v(v128_t x) noexcept {
    const v128_t x2 = wasm_f32x4_mul(x, x);
    v128_t p = wasm_fmadd_f32x4(wasm_f32x4_splat(1.0f / 120.0f), x, wasm_f32x4_splat(1.0f / 24.0f));
    p = wasm_fmadd_f32x4(p, x, wasm_f32x4_splat(1.0f / 6.0f));
    p = wasm_fmadd_f32x4(p, x, wasm_f32x4_splat(0.5f));
    return wasm_fmadd_f32x4(p, x2, x);
}

[[gnu::always_inline]] inline v128_t fast_sincos_quad_v(v128_t x, int quad_offset) noexcept {
    const v128_t qf = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(0.63661977236758134308f)));
    v128_t r = wasm_fnmadd_f32x4(qf, wasm_f32x4_splat(1.57079625129699707031f), x);
    r = wasm_fnmadd_f32x4(qf, wasm_f32x4_splat(7.549789948768648e-8f), r);
    const v128_t r2 = wasm_f32x4_mul(r, r);

    v128_t sp = wasm_fmadd_f32x4(wasm_f32x4_splat(-1.9515295891e-4f), r2, wasm_f32x4_splat(8.3321608736e-3f));
    sp = wasm_fmadd_f32x4(sp, r2, wasm_f32x4_splat(-1.6666654611e-1f));
    const v128_t sin_r = wasm_fmadd_f32x4(wasm_f32x4_mul(sp, r2), r, r);

    v128_t cp = wasm_fmadd_f32x4(wasm_f32x4_splat(2.4433157118e-5f), r2, wasm_f32x4_splat(-1.3887316255e-3f));
    cp = wasm_fmadd_f32x4(cp, r2, wasm_f32x4_splat(4.1666645683e-2f));
    cp = wasm_fmadd_f32x4(cp, r2, wasm_f32x4_splat(-0.5f));
    const v128_t cos_r = wasm_fmadd_f32x4(cp, r2, wasm_f32x4_splat(1.0f));

    const v128_t qi = wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(qf), wasm_i32x4_splat(quad_offset));
    const v128_t use_cos = wasm_i32x4_shr(wasm_i32x4_shl(qi, 31), 31);
    const v128_t sign    = wasm_i32x4_shl(wasm_v128_and(qi, wasm_i32x4_splat(2)), 30);
    return wasm_v128_xor(wasm_v128_bitselect(cos_r, sin_r, use_cos), sign);
}

[[gnu::always_inline]] inline v128_t fast_sin_v(v128_t x) noexcept { return fast_sincos_quad_v(x, 0); }
[[gnu::always_inline]] inline v128_t fast_cos_v(v128_t x) noexcept { return fast_sincos_quad_v(x, 1); }

[[gnu::always_inline]] inline v128_t fast_acos_v(v128_t x) noexcept {
    const v128_t xc = wasm_f32x4_pmax(wasm_f32x4_splat(-1.0f), wasm_f32x4_pmin(wasm_f32x4_splat(1.0f), x));
    const v128_t ax = wasm_f32x4_abs(xc);
    v128_t p = wasm_f32x4_splat(-0.0012624911f);
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat( 0.0066700901f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat(-0.0170881256f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat( 0.0308918810f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat(-0.0501743046f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat( 0.0889789874f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat(-0.2145988016f));
    p = wasm_fmadd_f32x4(p, ax, wasm_f32x4_splat( 1.5707963050f));
    const v128_t res = wasm_f32x4_mul(p, wasm_f32x4_sqrt(wasm_f32x4_sub(wasm_f32x4_splat(1.0f), ax)));
    const v128_t neg = wasm_f32x4_lt(xc, wasm_f32x4_splat(0.0f));
    return wasm_v128_bitselect(wasm_f32x4_sub(wasm_f32x4_splat(3.14159265358979323846f), res), res, neg);
}

[[gnu::always_inline]] inline v128_t fast_atan2_v(v128_t y, v128_t x) noexcept {
    const v128_t sign_bit = wasm_f32x4_splat(-0.0f);
    const v128_t ax = wasm_f32x4_abs(x);
    const v128_t ay = wasm_f32x4_abs(y);
    const v128_t mn = wasm_f32x4_pmin(ax, ay);
    const v128_t mx = wasm_f32x4_pmax(ax, ay);
    const v128_t t  = wasm_f32x4_div(mn, wasm_f32x4_pmax(mx, wasm_f32x4_splat(1e-30f)));
    const v128_t t2 = wasm_f32x4_mul(t, t);
    v128_t p = wasm_f32x4_splat( 0.0028662257f);
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat(-0.0161657367f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat( 0.0429096138f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat(-0.0752896400f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat( 0.1065626393f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat(-0.1420889944f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat( 0.1999355085f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat(-0.3333314528f));
    p = wasm_fmadd_f32x4(p, t2, wasm_f32x4_splat( 1.0f));
    v128_t r = wasm_f32x4_mul(t, p);
    const v128_t swap_m = wasm_f32x4_gt(ay, ax);
    r = wasm_v128_bitselect(wasm_f32x4_sub(wasm_f32x4_splat(1.57079632679489661923f), r), r, swap_m);
    const v128_t neg_x = wasm_f32x4_lt(x, wasm_f32x4_splat(0.0f));
    r = wasm_v128_bitselect(wasm_f32x4_sub(wasm_f32x4_splat(3.14159265358979323846f), r), r, neg_x);
    return wasm_v128_xor(r, wasm_v128_and(y, sign_bit));
}

} // namespace l01q::quant
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>

namespace l01q::quant {

[[gnu::always_inline]] inline float32x4_t neon_fmadd_f32x4(float32x4_t a, float32x4_t b, float32x4_t c) noexcept {
    return vfmaq_f32(c, a, b);
}

[[gnu::always_inline]] inline float32x4_t neon_fnmadd_f32x4(float32x4_t a, float32x4_t b, float32x4_t c) noexcept {
    return vfmsq_f32(c, a, b);
}

[[gnu::always_inline]] inline float32x4_t fast_sqrt_v(float32x4_t x) noexcept {
    return vsqrtq_f32(x);
}

[[gnu::always_inline]] inline float32x4_t fast_rcp_v(float32x4_t x) noexcept {
    return vdivq_f32(vdupq_n_f32(1.0f), x);
}

[[gnu::always_inline]] inline float32x4_t fast_rsqrt_v(float32x4_t x) noexcept {
    return vdivq_f32(vdupq_n_f32(1.0f), vsqrtq_f32(x));
}

[[gnu::always_inline]] inline float32x4_t fast_exp2_v(float32x4_t y) noexcept {
    const float32x4_t kf  = vrndnq_f32(y);
    const float32x4_t f   = vsubq_f32(y, kf);
    const float32x4_t f2  = vmulq_f32(f, f);
    const float32x4_t p01 = neon_fmadd_f32x4(vdupq_n_f32(6.93121138e-1f), f, vdupq_n_f32(1.00000008e+0f));
    const float32x4_t p23 = neon_fmadd_f32x4(vdupq_n_f32(5.59207820e-2f), f, vdupq_n_f32(2.40221092e-1f));
    const float32x4_t p   = neon_fmadd_f32x4(neon_fmadd_f32x4(vdupq_n_f32(9.67589200e-3f), f2, p23), f2, p01);
    const int32x4_t   ki  = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(kf), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ki));
}

[[gnu::always_inline]] inline float32x4_t fast_exp_v(float32x4_t x) noexcept {
    const float32x4_t y = vmulq_f32(x, vdupq_n_f32(1.44269504088896341f));
    return fast_exp2_v(vmaxq_f32(vdupq_n_f32(-126.0f), vminq_f32(vdupq_n_f32(127.0f), y)));
}

[[gnu::always_inline]] inline float32x4_t fast_log_v(float32x4_t x) noexcept {
    x = vmaxq_f32(x, vdupq_n_f32(1e-37f));
    const uint32x4_t xi    = vreinterpretq_u32_f32(x);
    const int32x4_t  exp_i = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(xi, 23)), vdupq_n_s32(127));
    float32x4_t e = vcvtq_f32_s32(exp_i);
    float32x4_t m = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(xi, vdupq_n_u32(0x007FFFFFu)),
                                                    vdupq_n_u32(0x3F800000u)));
    const uint32x4_t big = vcgtq_f32(m, vdupq_n_f32(1.41421356237f));
    m = vbslq_f32(big, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vaddq_f32(e, vreinterpretq_f32_u32(vandq_u32(big, vreinterpretq_u32_f32(vdupq_n_f32(1.0f)))));

    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t u   = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    const float32x4_t u2  = vmulq_f32(u, u);
    const float32x4_t p   = neon_fmadd_f32x4(
        neon_fmadd_f32x4(vdupq_n_f32(0.412615965f), u2, vdupq_n_f32(0.666527399f)),
        u2, vdupq_n_f32(2.000000228f));
    return neon_fmadd_f32x4(e, vdupq_n_f32(0.69314718056f), vmulq_f32(u, p));
}

[[gnu::always_inline]] inline float32x4_t fast_exp_neg_v(float32x4_t x) noexcept {
    const float32x4_t y = vmulq_f32(x, vdupq_n_f32(1.44269504088896341f));
    return fast_exp2_v(vmaxq_f32(vdupq_n_f32(-126.0f), y));
}

[[gnu::always_inline]] inline float32x4_t fast_norm_cdf_v(float32x4_t x) noexcept {
    const float32x4_t xc  = vmaxq_f32(vdupq_n_f32(-5.5f), vminq_f32(vdupq_n_f32(5.5f), x));
    const float32x4_t x2  = vmulq_f32(xc, xc);
    const float32x4_t x4  = vmulq_f32(x2, x2);
    const float32x4_t p01 = neon_fmadd_f32x4(vdupq_n_f32(3.014651950e-02f), x2, vdupq_n_f32(3.989515676e-01f));
    const float32x4_t p23 = neon_fmadd_f32x4(vdupq_n_f32(6.409498663e-05f), x2, vdupq_n_f32(4.347991812e-03f));
    const float32x4_t num = vmulq_f32(xc, neon_fmadd_f32x4(p23, x4, p01));
    const float32x4_t q01 = neon_fmadd_f32x4(vdupq_n_f32(2.423387404e-01f), x2, vdupq_n_f32(1.0f));
    const float32x4_t q23 = neon_fmadd_f32x4(vdupq_n_f32(1.517325955e-03f), x2, vdupq_n_f32(2.615207265e-02f));
    const float32x4_t den = neon_fmadd_f32x4(neon_fmadd_f32x4(vdupq_n_f32(4.107065837e-06f), x4, q23), x4, q01);
    return vaddq_f32(vdivq_f32(num, den), vdupq_n_f32(0.5f));
}

[[gnu::always_inline]] inline float32x4_t fast_expm1_v(float32x4_t x) noexcept {
    const float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t p = neon_fmadd_f32x4(vdupq_n_f32(1.0f / 120.0f), x, vdupq_n_f32(1.0f / 24.0f));
    p = neon_fmadd_f32x4(p, x, vdupq_n_f32(1.0f / 6.0f));
    p = neon_fmadd_f32x4(p, x, vdupq_n_f32(0.5f));
    return neon_fmadd_f32x4(p, x2, x);
}

[[gnu::always_inline]] inline float32x4_t fast_sincos_quad_v(float32x4_t x, int quad_offset) noexcept {
    const float32x4_t qf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(0.63661977236758134308f)));
    float32x4_t r = neon_fnmadd_f32x4(qf, vdupq_n_f32(1.57079625129699707031f), x);
    r = neon_fnmadd_f32x4(qf, vdupq_n_f32(7.549789948768648e-8f), r);
    const float32x4_t r2 = vmulq_f32(r, r);

    float32x4_t sp = neon_fmadd_f32x4(vdupq_n_f32(-1.9515295891e-4f), r2, vdupq_n_f32(8.3321608736e-3f));
    sp = neon_fmadd_f32x4(sp, r2, vdupq_n_f32(-1.6666654611e-1f));
    const float32x4_t sin_r = neon_fmadd_f32x4(vmulq_f32(sp, r2), r, r);

    float32x4_t cp = neon_fmadd_f32x4(vdupq_n_f32(2.4433157118e-5f), r2, vdupq_n_f32(-1.3887316255e-3f));
    cp = neon_fmadd_f32x4(cp, r2, vdupq_n_f32(4.1666645683e-2f));
    cp = neon_fmadd_f32x4(cp, r2, vdupq_n_f32(-0.5f));
    const float32x4_t cos_r = neon_fmadd_f32x4(cp, r2, vdupq_n_f32(1.0f));

    const int32x4_t  qi      = vaddq_s32(vcvtnq_s32_f32(qf), vdupq_n_s32(quad_offset));
    const uint32x4_t use_cos = vreinterpretq_u32_s32(vshrq_n_s32(vshlq_n_s32(qi, 31), 31));
    const uint32x4_t sign    = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u)), 30);
    const float32x4_t sel    = vbslq_f32(use_cos, cos_r, sin_r);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sel), sign));
}

[[gnu::always_inline]] inline float32x4_t fast_sin_v(float32x4_t x) noexcept { return fast_sincos_quad_v(x, 0); }
[[gnu::always_inline]] inline float32x4_t fast_cos_v(float32x4_t x) noexcept { return fast_sincos_quad_v(x, 1); }

[[gnu::always_inline]] inline float32x4_t fast_acos_v(float32x4_t x) noexcept {
    const float32x4_t xc = vmaxq_f32(vdupq_n_f32(-1.0f), vminq_f32(vdupq_n_f32(1.0f), x));
    const float32x4_t ax = vabsq_f32(xc);
    float32x4_t p = vdupq_n_f32(-0.0012624911f);
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32( 0.0066700901f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32(-0.0170881256f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32( 0.0308918810f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32(-0.0501743046f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32( 0.0889789874f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32(-0.2145988016f));
    p = neon_fmadd_f32x4(p, ax, vdupq_n_f32( 1.5707963050f));
    const float32x4_t res = vmulq_f32(p, vsqrtq_f32(vsubq_f32(vdupq_n_f32(1.0f), ax)));
    const uint32x4_t  neg = vcltq_f32(xc, vdupq_n_f32(0.0f));
    return vbslq_f32(neg, vsubq_f32(vdupq_n_f32(3.14159265358979323846f), res), res);
}

[[gnu::always_inline]] inline float32x4_t fast_atan2_v(float32x4_t y, float32x4_t x) noexcept {
    const uint32x4_t  sign_bit = vreinterpretq_u32_f32(vdupq_n_f32(-0.0f));
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t ay = vabsq_f32(y);
    const float32x4_t mn = vminq_f32(ax, ay);
    const float32x4_t mx = vmaxq_f32(ax, ay);
    const float32x4_t t  = vdivq_f32(mn, vmaxq_f32(mx, vdupq_n_f32(1e-30f)));
    const float32x4_t t2 = vmulq_f32(t, t);
    float32x4_t p = vdupq_n_f32( 0.0028662257f);
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32(-0.0161657367f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32( 0.0429096138f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32(-0.0752896400f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32( 0.1065626393f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32(-0.1420889944f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32( 0.1999355085f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32(-0.3333314528f));
    p = neon_fmadd_f32x4(p, t2, vdupq_n_f32( 1.0f));
    float32x4_t r = vmulq_f32(t, p);
    const uint32x4_t swap_m = vcgtq_f32(ay, ax);
    r = vbslq_f32(swap_m, vsubq_f32(vdupq_n_f32(1.57079632679489661923f), r), r);
    const uint32x4_t neg_x = vcltq_f32(x, vdupq_n_f32(0.0f));
    r = vbslq_f32(neg_x, vsubq_f32(vdupq_n_f32(3.14159265358979323846f), r), r);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r),
                                           vandq_u32(vreinterpretq_u32_f32(y), sign_bit)));
}

} // namespace l01q::quant
#endif
