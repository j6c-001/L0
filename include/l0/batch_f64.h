#pragma once
// Optional 4-wide SimdF64 ops and contiguous AoS<->SoA load/store helpers.
// Auto-discovered by <l0/batch.h> via __has_include(<l0/batch_f64.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l0 {

namespace detail {
template <>
struct SimdOps<SimdF64> {
    using Scalar = double;
    static constexpr std::size_t kLanes = 4;
    [[gnu::always_inline]] static SimdF64 set1(double v) noexcept { return {_mm256_set1_pd(v)}; }
    [[gnu::always_inline]] static SimdF64 loadu(const double* p) noexcept { return {_mm256_loadu_pd(p)}; }
    [[gnu::always_inline]] static void storeu(double* p, SimdF64 a) noexcept { _mm256_storeu_pd(p, a.v); }
    [[gnu::always_inline]] static SimdF64 add(SimdF64 a, SimdF64 b) noexcept { return {_mm256_add_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 sub(SimdF64 a, SimdF64 b) noexcept { return {_mm256_sub_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mul(SimdF64 a, SimdF64 b) noexcept { return {_mm256_mul_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 div(SimdF64 a, SimdF64 b) noexcept { return {_mm256_div_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 neg(SimdF64 a) noexcept { return {_mm256_xor_pd(a.v, _mm256_set1_pd(-0.0))}; }
    [[gnu::always_inline]] static SimdF64 abs(SimdF64 a) noexcept { return {_mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v)}; }
    [[gnu::always_inline]] static SimdF64 vmin(SimdF64 a, SimdF64 b) noexcept { return {_mm256_min_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 vmax(SimdF64 a, SimdF64 b) noexcept { return {_mm256_max_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 cmp_eq(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_EQ_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ne(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NEQ_UQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_lt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_le(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_gt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ge(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 mask_or(SimdF64 a, SimdF64 b) noexcept { return {_mm256_or_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_and(SimdF64 a, SimdF64 b) noexcept { return {_mm256_and_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_xor(SimdF64 a, SimdF64 b) noexcept { return {_mm256_xor_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_not(SimdF64 a) noexcept { return {_mm256_andnot_pd(a.v, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF64 a) noexcept { return _mm256_movemask_pd(a.v); }
    [[gnu::always_inline]] static SimdF64 select(SimdF64 m, SimdF64 a, SimdF64 b) noexcept { return {_mm256_blendv_pd(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF64 fexp(SimdF64 a) noexcept { return {l0::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 flog(SimdF64 a) noexcept { return {l0::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fsqrt(SimdF64 a) noexcept { return {l0::quant::fast_sqrt_v(a.v)}; }
#if L0_HAS_QUANT_F64_EXTRA
    [[gnu::always_inline]] static SimdF64 fncdf(SimdF64 a) noexcept { return {l0::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fexpm1(SimdF64 a) noexcept { return {l0::quant::fast_expm1_v(a.v)}; }
#endif
    [[gnu::always_inline]] static SimdF64 frcp(SimdF64 a) noexcept { return {_mm256_div_pd(_mm256_set1_pd(1.0), a.v)}; }
    [[gnu::always_inline]] static SimdF64 frsqrt(SimdF64 a) noexcept { return {l0::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fqroot(SimdF64 a) noexcept { return {_mm256_sqrt_pd(_mm256_sqrt_pd(a.v))}; }
    [[gnu::always_inline]] static SimdF64 fexp_small(SimdF64 a) noexcept { return {l0::quant::fast_exp_small_v(a.v)}; }
};
} // namespace detail

/// Contiguous 4-wide double load + 4x4 register transpose from 4 adjacent double fields.
template <typename T>
[[gnu::always_inline]] inline void load4_pd_block4(
    const T* __restrict arr, double T::*first_field,
    SimdF64& f0, SimdF64& f1, SimdF64& f2, SimdF64& f3) noexcept {
    const __m256d r0 = _mm256_loadu_pd(&(arr[0].*first_field));
    const __m256d r1 = _mm256_loadu_pd(&(arr[1].*first_field));
    const __m256d r2 = _mm256_loadu_pd(&(arr[2].*first_field));
    const __m256d r3 = _mm256_loadu_pd(&(arr[3].*first_field));
    const __m256d u0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d u1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d u2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d u3 = _mm256_unpackhi_pd(r2, r3);
    f0 = {_mm256_permute2f128_pd(u0, u2, 0x20)};
    f1 = {_mm256_permute2f128_pd(u1, u3, 0x20)};
    f2 = {_mm256_permute2f128_pd(u0, u2, 0x31)};
    f3 = {_mm256_permute2f128_pd(u1, u3, 0x31)};
}

/// Contiguous 4-wide double load of a single double field.
template <typename T>
[[gnu::always_inline]] inline SimdF64 load4_pd_field(
    const T* __restrict arr, double T::*field) noexcept {
    return {_mm256_setr_pd(arr[0].*field, arr[1].*field, arr[2].*field, arr[3].*field)};
}

/// Contiguous 4-wide load of `{double, bool}` adjacent pair (bool -> {+1.0, -1.0}).
template <typename T>
[[gnu::always_inline]] inline void load4_pd_double_and_sign(
    const T* __restrict arr, double T::*dfield, SimdF64& out_d, SimdF64& out_sign) noexcept {
    const __m128d tc0 = _mm_loadu_pd(&(arr[0].*dfield));
    const __m128d tc1 = _mm_loadu_pd(&(arr[1].*dfield));
    const __m128d tc2 = _mm_loadu_pd(&(arr[2].*dfield));
    const __m128d tc3 = _mm_loadu_pd(&(arr[3].*dfield));
    out_d = {_mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(tc0, tc1)),
                                  _mm_unpacklo_pd(tc2, tc3), 1)};
    const __m256i raw = _mm256_castpd_si256(_mm256_insertf128_pd(
        _mm256_castpd128_pd256(_mm_unpackhi_pd(tc0, tc1)),
        _mm_unpackhi_pd(tc2, tc3), 1));
    const __m256i one_i64 = _mm256_set1_epi64x(1);
    const __m256d mask = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(raw, one_i64), one_i64));
    out_sign = {_mm256_blendv_pd(_mm256_set1_pd(-1.0), _mm256_set1_pd(1.0), mask)};
}

/// Contiguous 4-wide store of `{double, bool}` 16-byte output structs.
template <typename OutT>
[[gnu::always_inline]] inline void store4_f64_bool(
    OutT* __restrict out, SimdF64 val, SimdF64 flag_f64) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l0::store4_f64_bool requires a 16-byte {double, bool} output struct");
    const __m256d nz = _mm256_cmp_pd(flag_f64.v, _mm256_setzero_pd(), _CMP_NEQ_OQ);
    const __m256d flag_bits = _mm256_and_pd(nz, _mm256_castsi256_pd(_mm256_set1_epi64x(1)));
    const __m256d lo_inter = _mm256_unpacklo_pd(val.v, flag_bits);
    const __m256d hi_inter = _mm256_unpackhi_pd(val.v, flag_bits);
    _mm256_storeu_pd(reinterpret_cast<double*>(out),     _mm256_permute2f128_pd(lo_inter, hi_inter, 0x20));
    _mm256_storeu_pd(reinterpret_cast<double*>(out + 2), _mm256_permute2f128_pd(lo_inter, hi_inter, 0x31));
}

} // namespace l0
#endif
