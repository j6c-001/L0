#pragma once
// Optional 4-wide SimdF64 ops and contiguous AoS<->SoA load/store helpers.
// Auto-discovered by <l01q/batch.h> via __has_include(<l01q/batch_f64.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l01q {

namespace detail {
template <>
struct SimdOps<SimdF64> {
    using Scalar = double;
    static constexpr std::size_t kLanes = 4;
    [[gnu::always_inline]] static SimdF64 set1(double v) noexcept { return {_mm256_set1_pd(v)}; }
    [[gnu::always_inline]] static SimdF64 set1_i(uint64_t v) noexcept { return {_mm256_castsi256_pd(_mm256_set1_epi64x(static_cast<int64_t>(v)))}; }
    [[gnu::always_inline]] static SimdF64 loadu(const double* p) noexcept { return {_mm256_loadu_pd(p)}; }
    [[gnu::always_inline]] static SimdF64 loadu_bits(const uint64_t* p) noexcept {
        return {_mm256_castsi256_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)))};
    }
    [[gnu::always_inline]] static void storeu(double* p, SimdF64 a) noexcept { _mm256_storeu_pd(p, a.v); }
    [[gnu::always_inline]] static void storeu_bits(uint64_t* p, SimdF64 a) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm256_castpd_si256(a.v));
    }
    [[gnu::always_inline]] static SimdF64 add(SimdF64 a, SimdF64 b) noexcept { return {_mm256_add_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 sub(SimdF64 a, SimdF64 b) noexcept { return {_mm256_sub_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 add_i(SimdF64 a, SimdF64 b) noexcept {
        return {_mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(a.v), _mm256_castpd_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF64 sub_i(SimdF64 a, SimdF64 b) noexcept {
        return {_mm256_castsi256_pd(_mm256_sub_epi64(_mm256_castpd_si256(a.v), _mm256_castpd_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF64 cmp_eq_i(SimdF64 a, SimdF64 b) noexcept {
        return {_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_castpd_si256(a.v), _mm256_castpd_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF64 cmp_ne_i(SimdF64 a, SimdF64 b) noexcept {
        const __m256i eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(a.v), _mm256_castpd_si256(b.v));
        return {_mm256_castsi256_pd(_mm256_xor_si256(eq, _mm256_set1_epi64x(-1)))};
    }
    [[gnu::always_inline]] static SimdF64 cmp_gt_i(SimdF64 a, SimdF64 b) noexcept {
        return {_mm256_castsi256_pd(_mm256_cmpgt_epi64(_mm256_castpd_si256(a.v), _mm256_castpd_si256(b.v)))};
    }
    [[gnu::always_inline]] static SimdF64 cmp_lt_i(SimdF64 a, SimdF64 b) noexcept { return cmp_gt_i(b, a); }
    template <unsigned Shift, unsigned Width>
    [[gnu::always_inline]] static SimdF64 bit_extract(SimdF64 a) noexcept {
        constexpr uint64_t kMask = (Width >= 64) ? ~0ULL : ((1ULL << Width) - 1ULL);
        const __m256i shifted = _mm256_srli_epi64(_mm256_castpd_si256(a.v), static_cast<int>(Shift));
        return {_mm256_castsi256_pd(_mm256_and_si256(shifted, _mm256_set1_epi64x(static_cast<int64_t>(kMask))))};
    }
    [[gnu::always_inline]] static SimdF64 u_to_f(SimdF64 a) noexcept {
        // Pack low 32-bit unsigned/non-negative lane values into 4x int32 -> 4x double
        const __m256i vi = _mm256_castpd_si256(a.v);
        const __m128i lo = _mm256_castsi256_si128(vi);
        const __m128i hi = _mm256_extracti128_si256(vi, 1);
        const __m128i packed = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(lo), _mm_castsi128_ps(hi), 0x88));
        return {_mm256_cvtepi32_pd(packed)};
    }
    [[gnu::always_inline]] static SimdF64 f_to_u(SimdF64 a) noexcept {
        return {_mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(a.v)))};
    }
    [[gnu::always_inline]] static SimdF64 mul(SimdF64 a, SimdF64 b) noexcept { return {_mm256_mul_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 div(SimdF64 a, SimdF64 b) noexcept { return {_mm256_div_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 neg(SimdF64 a) noexcept { return {_mm256_xor_pd(a.v, _mm256_set1_pd(-0.0))}; }
    [[gnu::always_inline]] static SimdF64 abs(SimdF64 a) noexcept {
        alignas(32) static constexpr uint64_t kAbsMask[4] = {
            0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL};
        return {_mm256_and_pd(a.v, _mm256_castsi256_pd(_mm256_load_si256(reinterpret_cast<const __m256i*>(kAbsMask))))};
    }
    [[gnu::always_inline]] static SimdF64 vmin(SimdF64 a, SimdF64 b) noexcept { return {_mm256_min_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 vmax(SimdF64 a, SimdF64 b) noexcept { return {_mm256_max_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 cmp_eq(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_EQ_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ne(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NEQ_UQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_lt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_le(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_gt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ge(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_nlt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NLT_UQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_nle(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NLE_UQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ngt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NGT_UQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_nge(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_NGE_UQ)}; }
    template <uint64_t HiBits>
    [[gnu::always_inline]] static SimdF64 out_pos_range(SimdF64 a) noexcept {
        alignas(32) static constexpr uint64_t kSign[4] = {
            0x8000000000000000ULL, 0x8000000000000000ULL, 0x8000000000000000ULL, 0x8000000000000000ULL};
        constexpr uint64_t kB = HiBits ^ 0x8000000000000000ULL;
        alignas(32) static constexpr uint64_t kLim[4] = {kB, kB, kB, kB};
        const __m256i x_u = _mm256_xor_si256(
            _mm256_castpd_si256(a.v), _mm256_load_si256(reinterpret_cast<const __m256i*>(kSign)));
        return {_mm256_castsi256_pd(_mm256_cmpgt_epi64(
            x_u, _mm256_load_si256(reinterpret_cast<const __m256i*>(kLim))))};
    }
    template <uint16_t LoBiasedExp, uint64_t SpanBits>
    [[gnu::always_inline]] static SimdF64 out_exp_range(SimdF64 a) noexcept {
        constexpr uint64_t kSub = (static_cast<uint64_t>(LoBiasedExp) << 52) + 0x8000000000000000ULL;
        constexpr uint64_t kLimVal = SpanBits ^ 0x8000000000000000ULL;
        alignas(32) static constexpr uint64_t kSubV[4] = {kSub, kSub, kSub, kSub};
        alignas(32) static constexpr uint64_t kLimV[4] = {kLimVal, kLimVal, kLimVal, kLimVal};
        const __m256i x_u = _mm256_sub_epi64(
            _mm256_castpd_si256(a.v), _mm256_load_si256(reinterpret_cast<const __m256i*>(kSubV)));
        return {_mm256_castsi256_pd(_mm256_cmpgt_epi64(
            x_u, _mm256_load_si256(reinterpret_cast<const __m256i*>(kLimV))))};
    }
    [[gnu::always_inline]] static SimdF64 mask_or(SimdF64 a, SimdF64 b) noexcept { return {_mm256_or_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_and(SimdF64 a, SimdF64 b) noexcept { return {_mm256_and_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_xor(SimdF64 a, SimdF64 b) noexcept { return {_mm256_xor_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 andnot(SimdF64 m, SimdF64 x) noexcept { return {_mm256_andnot_pd(m.v, x.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_not(SimdF64 a) noexcept { return {_mm256_andnot_pd(a.v, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF64 a) noexcept { return _mm256_movemask_pd(a.v); }
    [[gnu::always_inline]] static SimdF64 select(SimdF64 m, SimdF64 a, SimdF64 b) noexcept { return {_mm256_blendv_pd(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF64 fexp(SimdF64 a) noexcept { return {l01q::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 flog(SimdF64 a) noexcept { return {l01q::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fsqrt(SimdF64 a) noexcept { return {l01q::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fsin(SimdF64 a) noexcept { return {l01q::quant::fast_sin_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fcos(SimdF64 a) noexcept { return {l01q::quant::fast_cos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 facos(SimdF64 a) noexcept { return {l01q::quant::fast_acos_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fatan2(SimdF64 y, SimdF64 x) noexcept { return {l01q::quant::fast_atan2_v(y.v, x.v)}; }
#if L01Q_HAS_QUANT_F64_EXTRA
    [[gnu::always_inline]] static SimdF64 fncdf(SimdF64 a) noexcept { return {l01q::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fexpm1(SimdF64 a) noexcept { return {l01q::quant::fast_expm1_v(a.v)}; }
#endif
    [[gnu::always_inline]] static SimdF64 frcp(SimdF64 a) noexcept { return {_mm256_div_pd(_mm256_set1_pd(1.0), a.v)}; }
    [[gnu::always_inline]] static SimdF64 frsqrt(SimdF64 a) noexcept { return {l01q::quant::fast_rsqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fqroot(SimdF64 a) noexcept { return {_mm256_sqrt_pd(_mm256_sqrt_pd(a.v))}; }
    [[gnu::always_inline]] static SimdF64 ffloor(SimdF64 a) noexcept { return {_mm256_floor_pd(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fceil(SimdF64 a) noexcept { return {_mm256_ceil_pd(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fround(SimdF64 a) noexcept { return {_mm256_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
    [[gnu::always_inline]] static SimdF64 ftrunc(SimdF64 a) noexcept { return {_mm256_round_pd(a.v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)}; }
    [[gnu::always_inline]] static SimdF64 fexp_small(SimdF64 a) noexcept { return {l01q::quant::fast_exp_small_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fexp_neg_small(SimdF64 a) noexcept { return {l01q::quant::fast_exp_neg_small_v(a.v)}; }
};
} // namespace detail

/// Contiguous 4-wide double load + 4x4 register transpose (lane order [0, 2, 1, 3] for shuffle-free scatter).
template <typename T>
[[gnu::always_inline]] inline void load4_pd_block4(
    const T* __restrict arr, double T::*first_field,
    SimdF64& f0, SimdF64& f1, SimdF64& f2, SimdF64& f3) noexcept {
    const __m256d r0 = _mm256_loadu_pd(&(arr[0].*first_field));
    const __m256d r1 = _mm256_loadu_pd(&(arr[1].*first_field));
    const __m256d r2 = _mm256_loadu_pd(&(arr[2].*first_field));
    const __m256d r3 = _mm256_loadu_pd(&(arr[3].*first_field));
    const __m256d u0 = _mm256_unpacklo_pd(r0, r2);
    const __m256d u1 = _mm256_unpackhi_pd(r0, r2);
    const __m256d u2 = _mm256_unpacklo_pd(r1, r3);
    const __m256d u3 = _mm256_unpackhi_pd(r1, r3);
    f0 = {_mm256_permute2f128_pd(u0, u2, 0x20)};
    f1 = {_mm256_permute2f128_pd(u1, u3, 0x20)};
    f2 = {_mm256_permute2f128_pd(u0, u2, 0x31)};
    f3 = {_mm256_permute2f128_pd(u1, u3, 0x31)};
}

/// Contiguous 4-wide double load of a single double field (lane order [0, 2, 1, 3]).
template <typename T>
[[gnu::always_inline]] inline SimdF64 load4_pd_field(
    const T* __restrict arr, double T::*field) noexcept {
    return {_mm256_setr_pd(arr[0].*field, arr[2].*field, arr[1].*field, arr[3].*field)};
}

/// Contiguous 4-wide load of `{double, bool}` adjacent 16B pair (lane order [0, 2, 1, 3], bool in bit 63).
template <typename T>
[[gnu::always_inline]] inline void load4_pd_double_and_bool(
    const T* __restrict arr, double T::*dfield, bool T::*bfield,
    SimdF64& out_d, SimdF64& out_mask) noexcept {
    (void)bfield;
    const __m128d p0 = _mm_loadu_pd(&(arr[0].*dfield));
    const __m128d p1 = _mm_loadu_pd(&(arr[1].*dfield));
    const __m128d p2 = _mm_loadu_pd(&(arr[2].*dfield));
    const __m128d p3 = _mm_loadu_pd(&(arr[3].*dfield));
    const __m256d p01 = _mm256_insertf128_pd(_mm256_castpd128_pd256(p0), p1, 1);
    const __m256d p23 = _mm256_insertf128_pd(_mm256_castpd128_pd256(p2), p3, 1);
    out_d = {_mm256_unpacklo_pd(p01, p23)};
    out_mask = {_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(_mm256_unpackhi_pd(p01, p23)), 63))};
}

/// Contiguous 4-wide load of `{double, bool}` adjacent pair (lane order [0, 2, 1, 3], bool -> {+1.0, -1.0}).
template <typename T>
[[gnu::always_inline]] inline void load4_pd_double_and_sign(
    const T* __restrict arr, double T::*dfield, SimdF64& out_d, SimdF64& out_sign) noexcept {
    const __m128d p0 = _mm_loadu_pd(&(arr[0].*dfield));
    const __m128d p1 = _mm_loadu_pd(&(arr[1].*dfield));
    const __m128d p2 = _mm_loadu_pd(&(arr[2].*dfield));
    const __m128d p3 = _mm_loadu_pd(&(arr[3].*dfield));
    const __m256d p01 = _mm256_insertf128_pd(_mm256_castpd128_pd256(p0), p1, 1);
    const __m256d p23 = _mm256_insertf128_pd(_mm256_castpd128_pd256(p2), p3, 1);
    out_d = {_mm256_unpacklo_pd(p01, p23)};
    const __m256d mask = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(_mm256_unpackhi_pd(p01, p23)), 63));
    out_sign = {_mm256_blendv_pd(_mm256_set1_pd(-1.0), _mm256_set1_pd(1.0), mask)};
}

/// Contiguous 4-wide store of `{double, bool}` 16-byte output structs from lane order [0, 2, 1, 3].
template <typename OutT>
[[gnu::always_inline]] inline void store4_f64_bool(
    OutT* __restrict out, SimdF64 val, SimdF64 flag_f64) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l01q::store4_f64_bool requires a 16-byte {double, bool} output struct");
    const __m256d nz = _mm256_cmp_pd(flag_f64.v, _mm256_setzero_pd(), _CMP_NEQ_OQ);
    const __m256d flag_bits = _mm256_and_pd(nz, _mm256_castsi256_pd(_mm256_set1_epi64x(1)));
    _mm256_storeu_pd(reinterpret_cast<double*>(out),     _mm256_unpacklo_pd(val.v, flag_bits));
    _mm256_storeu_pd(reinterpret_cast<double*>(out + 2), _mm256_unpackhi_pd(val.v, flag_bits));
}

} // namespace l01q
#endif
