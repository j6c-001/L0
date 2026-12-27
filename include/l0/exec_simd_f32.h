#pragma once
// Optional 8-wide SimdF32 SimdOps specialization.
// Auto-discovered by <l0/exec_simd_f.h> via __has_include(<l0/exec_simd_f32.h>).

#if defined(__AVX2__) && L0_HAS_QUANT_F32
namespace l0::detail {

template <>
struct SimdOps<SimdF32> {
    using Scalar = float;
    static constexpr std::size_t kLanes = 8;
    [[gnu::always_inline]] static SimdF32 set1(double v) noexcept { return {_mm256_set1_ps(static_cast<float>(v))}; }
    [[gnu::always_inline]] static SimdF32 loadu(const float* p) noexcept { return {_mm256_loadu_ps(p)}; }
    [[gnu::always_inline]] static void storeu(float* p, SimdF32 a) noexcept { _mm256_storeu_ps(p, a.v); }
    [[gnu::always_inline]] static SimdF32 add(SimdF32 a, SimdF32 b) noexcept { return {_mm256_add_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 sub(SimdF32 a, SimdF32 b) noexcept { return {_mm256_sub_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mul(SimdF32 a, SimdF32 b) noexcept { return {_mm256_mul_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 div(SimdF32 a, SimdF32 b) noexcept { return {_mm256_div_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 neg(SimdF32 a) noexcept { return {_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f))}; }
    [[gnu::always_inline]] static SimdF32 abs(SimdF32 a) noexcept { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)}; }
    [[gnu::always_inline]] static SimdF32 vmin(SimdF32 a, SimdF32 b) noexcept { return {_mm256_min_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 vmax(SimdF32 a, SimdF32 b) noexcept { return {_mm256_max_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_eq(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_EQ_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ne(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_NEQ_UQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_lt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_le(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ge(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
    [[gnu::always_inline]] static SimdF32 mask_or(SimdF32 a, SimdF32 b) noexcept { return {_mm256_or_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_and(SimdF32 a, SimdF32 b) noexcept { return {_mm256_and_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_xor(SimdF32 a, SimdF32 b) noexcept { return {_mm256_xor_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_not(SimdF32 a) noexcept { return {_mm256_andnot_ps(a.v, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF32 a) noexcept { return _mm256_movemask_ps(a.v); }
    [[gnu::always_inline]] static SimdF32 select(SimdF32 m, SimdF32 a, SimdF32 b) noexcept { return {_mm256_blendv_ps(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp(SimdF32 a) noexcept { return {l0::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 flog(SimdF32 a) noexcept { return {l0::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsqrt(SimdF32 a) noexcept { return {l0::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fncdf(SimdF32 a) noexcept { return {l0::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexpm1(SimdF32 a) noexcept { return {l0::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frcp(SimdF32 a) noexcept { return {l0::quant::fast_rcp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frsqrt(SimdF32 a) noexcept { return {l0::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fqroot(SimdF32 a) noexcept { return {l0::quant::fast_sqrt_v(l0::quant::fast_sqrt_v(a.v))}; }
    [[gnu::always_inline]] static SimdF32 fexp_small(SimdF32 a) noexcept { return {l0::quant::fast_exp_v(a.v)}; }
};

} // namespace l0::detail
#endif
