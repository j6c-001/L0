#pragma once
// Optional 8-wide SimdF32 SimdOps specialization.
// Auto-discovered by <l01q/exec_simd_f.h> via __has_include(<l01q/exec_simd_f32.h>).

#if defined(__AVX2__) && L01Q_HAS_QUANT_F32
namespace l01q::detail {

template <>
struct SimdOps<SimdF32> {
    using Scalar = float;
    static constexpr std::size_t kLanes = 8;
    [[gnu::always_inline]] static SimdF32 set1(double v) noexcept { return {_mm256_set1_ps(static_cast<float>(v))}; }
    [[gnu::always_inline]] static SimdF32 set1_i(uint64_t v) noexcept { return {_mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int32_t>(v)))}; }
    [[gnu::always_inline]] static SimdF32 loadu(const float* p) noexcept { return {_mm256_loadu_ps(p)}; }
    [[gnu::always_inline]] static SimdF32 loadu_bits(const uint32_t* p) noexcept {
        return {_mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)))};
    }
    [[gnu::always_inline]] static void storeu(float* p, SimdF32 a) noexcept { _mm256_storeu_ps(p, a.v); }
    [[gnu::always_inline]] static void storeu_bits(uint32_t* p, SimdF32 a) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm256_castps_si256(a.v));
    }
    [[gnu::always_inline]] static SimdF32 add(SimdF32 a, SimdF32 b) noexcept { return {_mm256_add_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 sub(SimdF32 a, SimdF32 b) noexcept { return {_mm256_sub_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 add_i(SimdF32 a, SimdF32 b) noexcept {
        return {_mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(a.v), _mm256_castps_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF32 sub_i(SimdF32 a, SimdF32 b) noexcept {
        return {_mm256_castsi256_ps(_mm256_sub_epi32(_mm256_castps_si256(a.v), _mm256_castps_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF32 cmp_eq_i(SimdF32 a, SimdF32 b) noexcept {
        return {_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_castps_si256(a.v), _mm256_castps_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF32 cmp_ne_i(SimdF32 a, SimdF32 b) noexcept {
        const __m256i eq = _mm256_cmpeq_epi32(_mm256_castps_si256(a.v), _mm256_castps_si256(b.v));
        return {_mm256_castsi256_ps(_mm256_xor_si256(eq, _mm256_set1_epi32(-1)))};
    }
    [[gnu::always_inline]] static SimdF32 cmp_gt_i(SimdF32 a, SimdF32 b) noexcept {
        return {_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_castps_si256(a.v), _mm256_castps_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF32 cmp_lt_i(SimdF32 a, SimdF32 b) noexcept { return cmp_gt_i(b, a); }
    template <unsigned Shift, unsigned Width>
    [[gnu::always_inline]] static SimdF32 bit_extract(SimdF32 a) noexcept {
        constexpr uint32_t kMask = (Width >= 32) ? 0xFFFFFFFFu : ((1u << Width) - 1u);
        const __m256i shifted = _mm256_srli_epi32(_mm256_castps_si256(a.v), static_cast<int>(Shift));
        return {_mm256_castsi256_ps(_mm256_and_si256(shifted, _mm256_set1_epi32(static_cast<int32_t>(kMask))))};
    }
    [[gnu::always_inline]] static SimdF32 u_to_f(SimdF32 a) noexcept {
        return {_mm256_cvtepi32_ps(_mm256_castps_si256(a.v))};
    }
    [[gnu::always_inline]] static SimdF32 f_to_u(SimdF32 a) noexcept {
        return {_mm256_castsi256_ps(_mm256_cvttps_epi32(a.v))};
    }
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
    [[gnu::always_inline]] static SimdF32 cmp_nlt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_NLT_UQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_nle(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_NLE_UQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ngt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_NGT_UQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_nge(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_NGE_UQ)}; }
    template <uint64_t HiBits>
    [[gnu::always_inline]] static SimdF32 out_pos_range(SimdF32 a) noexcept {
        const __m256 hi = _mm256_set1_ps(static_cast<float>(std::bit_cast<double>(HiBits)));
        return {_mm256_or_ps(_mm256_cmp_ps(a.v, _mm256_setzero_ps(), _CMP_NGE_UQ),
                             _mm256_cmp_ps(a.v, hi, _CMP_NLE_UQ))};
    }
    template <uint16_t LoBiasedExp, uint64_t SpanBits>
    [[gnu::always_inline]] static SimdF32 out_exp_range(SimdF32 a) noexcept {
        const double lo_d = std::bit_cast<double>(static_cast<uint64_t>(LoBiasedExp) << 52);
        const double hi_d = std::bit_cast<double>((static_cast<uint64_t>(LoBiasedExp) << 52) + SpanBits);
        return {_mm256_or_ps(_mm256_cmp_ps(a.v, _mm256_set1_ps(static_cast<float>(lo_d)), _CMP_NGE_UQ),
                             _mm256_cmp_ps(a.v, _mm256_set1_ps(static_cast<float>(hi_d)), _CMP_NLE_UQ))};
    }
    [[gnu::always_inline]] static SimdF32 mask_or(SimdF32 a, SimdF32 b) noexcept { return {_mm256_or_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_and(SimdF32 a, SimdF32 b) noexcept { return {_mm256_and_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_xor(SimdF32 a, SimdF32 b) noexcept { return {_mm256_xor_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 andnot(SimdF32 m, SimdF32 x) noexcept { return {_mm256_andnot_ps(m.v, x.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_not(SimdF32 a) noexcept { return {_mm256_andnot_ps(a.v, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF32 a) noexcept { return _mm256_movemask_ps(a.v); }
    [[gnu::always_inline]] static SimdF32 select(SimdF32 m, SimdF32 a, SimdF32 b) noexcept { return {_mm256_blendv_ps(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 flog(SimdF32 a) noexcept { return {l01q::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsin(SimdF32 a) noexcept { return {l01q::quant::fast_sin_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fcos(SimdF32 a) noexcept { return {l01q::quant::fast_cos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 facos(SimdF32 a) noexcept { return {l01q::quant::fast_acos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fatan2(SimdF32 y, SimdF32 x) noexcept { return {l01q::quant::fast_atan2_v(y.v, x.v)}; }
    [[gnu::always_inline]] static SimdF32 fncdf(SimdF32 a) noexcept { return {l01q::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexpm1(SimdF32 a) noexcept { return {l01q::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frcp(SimdF32 a) noexcept { return {l01q::quant::fast_rcp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fqroot(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(l01q::quant::fast_sqrt_v(a.v))}; }
    [[gnu::always_inline]] static SimdF32 fexp_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp_neg_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f)))}; }
    [[gnu::always_inline]] static SimdF32 ffloor(SimdF32 a) noexcept { return {_mm256_floor_ps(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fceil(SimdF32 a) noexcept { return {_mm256_ceil_ps(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fround(SimdF32 a) noexcept { return {_mm256_round_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
    [[gnu::always_inline]] static SimdF32 ftrunc(SimdF32 a) noexcept { return {_mm256_round_ps(a.v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)}; }
};

} // namespace l01q::detail

#elif defined(__wasm_simd128__) && L01Q_HAS_QUANT_F32
namespace l01q::detail {

template <>
struct SimdOps<SimdF32> {
    using Scalar = float;
    static constexpr std::size_t kLanes = 4;
    [[gnu::always_inline]] static SimdF32 set1(double v) noexcept { return {wasm_f32x4_splat(static_cast<float>(v))}; }
    [[gnu::always_inline]] static SimdF32 set1_i(uint64_t v) noexcept { return {wasm_i32x4_splat(static_cast<int32_t>(v))}; }
    [[gnu::always_inline]] static SimdF32 loadu(const float* p) noexcept { return {wasm_v128_load(p)}; }
    [[gnu::always_inline]] static SimdF32 loadu_bits(const uint32_t* p) noexcept { return {wasm_v128_load(p)}; }
    [[gnu::always_inline]] static void storeu(float* p, SimdF32 a) noexcept { wasm_v128_store(p, a.v); }
    [[gnu::always_inline]] static void storeu_bits(uint32_t* p, SimdF32 a) noexcept { wasm_v128_store(p, a.v); }
    [[gnu::always_inline]] static SimdF32 add(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_add(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 sub(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_sub(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 add_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_add(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 sub_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_sub(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_eq_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_eq(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ne_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_ne(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_gt(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_lt_i(SimdF32 a, SimdF32 b) noexcept { return {wasm_i32x4_lt(a.v, b.v)}; }
    template <unsigned Shift, unsigned Width>
    [[gnu::always_inline]] static SimdF32 bit_extract(SimdF32 a) noexcept {
        constexpr uint32_t kMask = (Width >= 32) ? 0xFFFFFFFFu : ((1u << Width) - 1u);
        return {wasm_v128_and(wasm_u32x4_shr(a.v, Shift), wasm_i32x4_splat(static_cast<int32_t>(kMask)))};
    }
    [[gnu::always_inline]] static SimdF32 u_to_f(SimdF32 a) noexcept { return {wasm_f32x4_convert_i32x4(a.v)}; }
    [[gnu::always_inline]] static SimdF32 f_to_u(SimdF32 a) noexcept { return {wasm_i32x4_trunc_sat_f32x4(a.v)}; }
    [[gnu::always_inline]] static SimdF32 mul(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_mul(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 div(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_div(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 neg(SimdF32 a) noexcept { return {wasm_f32x4_neg(a.v)}; }
    [[gnu::always_inline]] static SimdF32 abs(SimdF32 a) noexcept { return {wasm_f32x4_abs(a.v)}; }
    [[gnu::always_inline]] static SimdF32 vmin(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_pmin(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 vmax(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_pmax(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_eq(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_eq(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ne(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_ne(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_lt(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_lt(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_le(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_le(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_gt(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ge(SimdF32 a, SimdF32 b) noexcept { return {wasm_f32x4_ge(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_nlt(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_not(wasm_f32x4_lt(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_nle(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_not(wasm_f32x4_le(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_ngt(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_not(wasm_f32x4_gt(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_nge(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_not(wasm_f32x4_ge(a.v, b.v))}; }
    template <uint64_t HiBits>
    [[gnu::always_inline]] static SimdF32 out_pos_range(SimdF32 a) noexcept {
        const v128_t hi = wasm_f32x4_splat(static_cast<float>(std::bit_cast<double>(HiBits)));
        return {wasm_v128_or(wasm_v128_not(wasm_f32x4_ge(a.v, wasm_f32x4_splat(0.0f))),
                             wasm_v128_not(wasm_f32x4_le(a.v, hi)))};
    }
    template <uint16_t LoBiasedExp, uint64_t SpanBits>
    [[gnu::always_inline]] static SimdF32 out_exp_range(SimdF32 a) noexcept {
        const double lo_d = std::bit_cast<double>(static_cast<uint64_t>(LoBiasedExp) << 52);
        const double hi_d = std::bit_cast<double>((static_cast<uint64_t>(LoBiasedExp) << 52) + SpanBits);
        return {wasm_v128_or(wasm_v128_not(wasm_f32x4_ge(a.v, wasm_f32x4_splat(static_cast<float>(lo_d)))),
                             wasm_v128_not(wasm_f32x4_le(a.v, wasm_f32x4_splat(static_cast<float>(hi_d)))))};
    }
    [[gnu::always_inline]] static SimdF32 mask_or(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_or(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_and(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_and(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_xor(SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_xor(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 andnot(SimdF32 m, SimdF32 x) noexcept { return {wasm_v128_andnot(x.v, m.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_not(SimdF32 a) noexcept { return {wasm_v128_not(a.v)}; }
    [[gnu::always_inline]] static int movemask(SimdF32 a) noexcept { return wasm_i32x4_bitmask(a.v); }
    [[gnu::always_inline]] static SimdF32 select(SimdF32 m, SimdF32 a, SimdF32 b) noexcept { return {wasm_v128_bitselect(a.v, b.v, m.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 flog(SimdF32 a) noexcept { return {l01q::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsin(SimdF32 a) noexcept { return {l01q::quant::fast_sin_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fcos(SimdF32 a) noexcept { return {l01q::quant::fast_cos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 facos(SimdF32 a) noexcept { return {l01q::quant::fast_acos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fatan2(SimdF32 y, SimdF32 x) noexcept { return {l01q::quant::fast_atan2_v(y.v, x.v)}; }
    [[gnu::always_inline]] static SimdF32 fncdf(SimdF32 a) noexcept { return {l01q::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexpm1(SimdF32 a) noexcept { return {l01q::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frcp(SimdF32 a) noexcept { return {l01q::quant::fast_rcp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fqroot(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(l01q::quant::fast_sqrt_v(a.v))}; }
    [[gnu::always_inline]] static SimdF32 fexp_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp_neg_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(wasm_f32x4_neg(a.v))}; }
    [[gnu::always_inline]] static SimdF32 ffloor(SimdF32 a) noexcept { return {wasm_f32x4_floor(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fceil(SimdF32 a) noexcept { return {wasm_f32x4_ceil(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fround(SimdF32 a) noexcept { return {wasm_f32x4_nearest(a.v)}; }
    [[gnu::always_inline]] static SimdF32 ftrunc(SimdF32 a) noexcept { return {wasm_f32x4_trunc(a.v)}; }
};

} // namespace l01q::detail
#elif defined(__ARM_NEON) && defined(__aarch64__) && L01Q_HAS_QUANT_F32
namespace l01q::detail {

template <>
struct SimdOps<SimdF32> {
    using Scalar = float;
    static constexpr std::size_t kLanes = 4;
    [[gnu::always_inline]] static SimdF32 set1(double v) noexcept { return {vdupq_n_f32(static_cast<float>(v))}; }
    [[gnu::always_inline]] static SimdF32 set1_i(uint64_t v) noexcept { return {vreinterpretq_f32_s32(vdupq_n_s32(static_cast<int32_t>(v)))}; }
    [[gnu::always_inline]] static SimdF32 loadu(const float* p) noexcept { return {vld1q_f32(p)}; }
    [[gnu::always_inline]] static SimdF32 loadu_bits(const uint32_t* p) noexcept { return {vreinterpretq_f32_u32(vld1q_u32(p))}; }
    [[gnu::always_inline]] static void storeu(float* p, SimdF32 a) noexcept { vst1q_f32(p, a.v); }
    [[gnu::always_inline]] static void storeu_bits(uint32_t* p, SimdF32 a) noexcept { vst1q_u32(p, vreinterpretq_u32_f32(a.v)); }
    [[gnu::always_inline]] static SimdF32 add(SimdF32 a, SimdF32 b) noexcept { return {vaddq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 sub(SimdF32 a, SimdF32 b) noexcept { return {vsubq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 add_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 sub_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_s32(vsubq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_eq_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vceqq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_ne_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vceqq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v))))}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcgtq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_lt_i(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcltq_s32(vreinterpretq_s32_f32(a.v), vreinterpretq_s32_f32(b.v)))}; }
    template <unsigned Shift, unsigned Width>
    [[gnu::always_inline]] static SimdF32 bit_extract(SimdF32 a) noexcept {
        constexpr uint32_t kMask = (Width >= 32) ? 0xFFFFFFFFu : ((1u << Width) - 1u);
        uint32x4_t u = vreinterpretq_u32_f32(a.v);
        if constexpr (Shift > 0) u = vshrq_n_u32(u, Shift);
        return {vreinterpretq_f32_u32(vandq_u32(u, vdupq_n_u32(kMask)))};
    }
    [[gnu::always_inline]] static SimdF32 u_to_f(SimdF32 a) noexcept { return {vcvtq_f32_s32(vreinterpretq_s32_f32(a.v))}; }
    [[gnu::always_inline]] static SimdF32 f_to_u(SimdF32 a) noexcept { return {vreinterpretq_f32_s32(vcvtq_s32_f32(a.v))}; }
    [[gnu::always_inline]] static SimdF32 mul(SimdF32 a, SimdF32 b) noexcept { return {vmulq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 div(SimdF32 a, SimdF32 b) noexcept { return {vdivq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 neg(SimdF32 a) noexcept { return {vnegq_f32(a.v)}; }
    [[gnu::always_inline]] static SimdF32 abs(SimdF32 a) noexcept { return {vabsq_f32(a.v)}; }
    [[gnu::always_inline]] static SimdF32 vmin(SimdF32 a, SimdF32 b) noexcept { return {vminq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 vmax(SimdF32 a, SimdF32 b) noexcept { return {vmaxq_f32(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 cmp_eq(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vceqq_f32(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_ne(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vceqq_f32(a.v, b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_lt(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcltq_f32(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_le(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcleq_f32(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcgtq_f32(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_ge(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vcgeq_f32(a.v, b.v))}; }
    [[gnu::always_inline]] static SimdF32 cmp_nlt(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vcltq_f32(a.v, b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_nle(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vcleq_f32(a.v, b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_ngt(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vcgtq_f32(a.v, b.v)))}; }
    [[gnu::always_inline]] static SimdF32 cmp_nge(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vcgeq_f32(a.v, b.v)))}; }
    template <uint64_t HiBits>
    [[gnu::always_inline]] static SimdF32 out_pos_range(SimdF32 a) noexcept {
        const float32x4_t hi = vdupq_n_f32(static_cast<float>(std::bit_cast<double>(HiBits)));
        return {vreinterpretq_f32_u32(vorrq_u32(vmvnq_u32(vcgeq_f32(a.v, vdupq_n_f32(0.0f))),
                                                vmvnq_u32(vcleq_f32(a.v, hi))))};
    }
    template <uint16_t LoBiasedExp, uint64_t SpanBits>
    [[gnu::always_inline]] static SimdF32 out_exp_range(SimdF32 a) noexcept {
        const double lo_d = std::bit_cast<double>(static_cast<uint64_t>(LoBiasedExp) << 52);
        const double hi_d = std::bit_cast<double>((static_cast<uint64_t>(LoBiasedExp) << 52) + SpanBits);
        return {vreinterpretq_f32_u32(vorrq_u32(vmvnq_u32(vcgeq_f32(a.v, vdupq_n_f32(static_cast<float>(lo_d)))),
                                                vmvnq_u32(vcleq_f32(a.v, vdupq_n_f32(static_cast<float>(hi_d))))))};
    }
    [[gnu::always_inline]] static SimdF32 mask_or(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 mask_and(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 mask_xor(SimdF32 a, SimdF32 b) noexcept { return {vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a.v), vreinterpretq_u32_f32(b.v)))}; }
    [[gnu::always_inline]] static SimdF32 andnot(SimdF32 m, SimdF32 x) noexcept { return {vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(x.v), vreinterpretq_u32_f32(m.v)))}; }
    [[gnu::always_inline]] static SimdF32 mask_not(SimdF32 a) noexcept { return {vreinterpretq_f32_u32(vmvnq_u32(vreinterpretq_u32_f32(a.v)))}; }
    [[gnu::always_inline]] static int movemask(SimdF32 a) noexcept {
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t sign = vshrq_n_u32(vreinterpretq_u32_f32(a.v), 31);
        return static_cast<int>(vaddvq_u32(vmulq_u32(sign, vld1q_u32(kBits))));
    }
    [[gnu::always_inline]] static SimdF32 select(SimdF32 m, SimdF32 a, SimdF32 b) noexcept { return {vbslq_f32(vreinterpretq_u32_f32(m.v), a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 flog(SimdF32 a) noexcept { return {l01q::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsin(SimdF32 a) noexcept { return {l01q::quant::fast_sin_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fcos(SimdF32 a) noexcept { return {l01q::quant::fast_cos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 facos(SimdF32 a) noexcept { return {l01q::quant::fast_acos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fatan2(SimdF32 y, SimdF32 x) noexcept { return {l01q::quant::fast_atan2_v(y.v, x.v)}; }
    [[gnu::always_inline]] static SimdF32 fncdf(SimdF32 a) noexcept { return {l01q::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexpm1(SimdF32 a) noexcept { return {l01q::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frcp(SimdF32 a) noexcept { return {l01q::quant::fast_rcp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frsqrt(SimdF32 a) noexcept { return {l01q::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fqroot(SimdF32 a) noexcept { return {l01q::quant::fast_sqrt_v(l01q::quant::fast_sqrt_v(a.v))}; }
    [[gnu::always_inline]] static SimdF32 fexp_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp_neg_small(SimdF32 a) noexcept { return {l01q::quant::fast_exp_v(vnegq_f32(a.v))}; }
    [[gnu::always_inline]] static SimdF32 ffloor(SimdF32 a) noexcept { return {vrndmq_f32(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fceil(SimdF32 a) noexcept { return {vrndpq_f32(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fround(SimdF32 a) noexcept { return {vrndnq_f32(a.v)}; }
    [[gnu::always_inline]] static SimdF32 ftrunc(SimdF32 a) noexcept { return {vrndq_f32(a.v)}; }
};

} // namespace l01q::detail
#endif
