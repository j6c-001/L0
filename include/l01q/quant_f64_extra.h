#pragma once
// Optional 4-wide AVX2 double-precision normal CDF & expm1 primitives.
// Auto-discovered by <l01q/quant_f64.h> via __has_include(<l01q/quant_f64_extra.h>).

#if defined(__AVX2__)
namespace l01q::quant {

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

} // namespace l01q::quant
#endif
