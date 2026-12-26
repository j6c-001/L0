#pragma once
// Optional 4-wide SimdF64 gather/scatter & 2-stage SimdF64->SimdF32 auto-split backend.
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
    [[gnu::always_inline]] static SimdF64 cmp_lt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_le(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_gt(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GT_OQ)}; }
    [[gnu::always_inline]] static SimdF64 cmp_ge(SimdF64 a, SimdF64 b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GE_OQ)}; }
    [[gnu::always_inline]] static SimdF64 mask_or(SimdF64 a, SimdF64 b) noexcept { return {_mm256_or_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_and(SimdF64 a, SimdF64 b) noexcept { return {_mm256_and_pd(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF64 mask_not(SimdF64 a) noexcept { return {_mm256_andnot_pd(a.v, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF64 a) noexcept { return _mm256_movemask_pd(a.v); }
    [[gnu::always_inline]] static SimdF64 select(SimdF64 m, SimdF64 a, SimdF64 b) noexcept { return {_mm256_blendv_pd(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF64 fexp(SimdF64 a) noexcept { return {l0::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 flog(SimdF64 a) noexcept { return {l0::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fsqrt(SimdF64 a) noexcept { return {l0::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fncdf(SimdF64 a) noexcept { return {l0::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 fexpm1(SimdF64 a) noexcept { return {l0::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF64 frcp(SimdF64 a) noexcept { return {_mm256_div_pd(_mm256_set1_pd(1.0), a.v)}; }
};
} // namespace detail

[[gnu::always_inline]] inline SimdF32 narrow_f64_to_f32(SimdF64 lo, SimdF64 hi) noexcept {
    return {_mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo.v)), _mm256_cvtpd_ps(hi.v), 1)};
}

[[gnu::always_inline]] inline SimdF32 narrow_mask_f64_to_f32(SimdF64 lo, SimdF64 hi) noexcept {
    const __m128 l0 = _mm_castpd_ps(_mm256_castpd256_pd128(lo.v));
    const __m128 l1 = _mm_castpd_ps(_mm256_extractf128_pd(lo.v, 1));
    const __m128 h0 = _mm_castpd_ps(_mm256_castpd256_pd128(hi.v));
    const __m128 h1 = _mm_castpd_ps(_mm256_extractf128_pd(hi.v, 1));
    return {_mm256_insertf128_ps(_mm256_castps128_ps256(_mm_shuffle_ps(l0, l1, 0x88)), _mm_shuffle_ps(h0, h1, 0x88), 1)};
}

template <typename T>
[[gnu::always_inline]] inline void gather4_pd_block4(
    const T* __restrict arr, const int* __restrict idx, double T::*first_field,
    SimdF64& f0, SimdF64& f1, SimdF64& f2, SimdF64& f3) noexcept {
    const __m256d r0 = _mm256_loadu_pd(&(arr[idx[0]].*first_field));
    const __m256d r1 = _mm256_loadu_pd(&(arr[idx[1]].*first_field));
    const __m256d r2 = _mm256_loadu_pd(&(arr[idx[2]].*first_field));
    const __m256d r3 = _mm256_loadu_pd(&(arr[idx[3]].*first_field));
    const __m256d u0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d u1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d u2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d u3 = _mm256_unpackhi_pd(r2, r3);
    f0 = {_mm256_permute2f128_pd(u0, u2, 0x20)};
    f1 = {_mm256_permute2f128_pd(u1, u3, 0x20)};
    f2 = {_mm256_permute2f128_pd(u0, u2, 0x31)};
    f3 = {_mm256_permute2f128_pd(u1, u3, 0x31)};
}

template <typename T>
[[gnu::always_inline]] inline SimdF64 gather4_pd_field(
    const T* __restrict arr, const int* __restrict idx, double T::*field) noexcept {
    return {_mm256_setr_pd(arr[idx[0]].*field, arr[idx[1]].*field,
                           arr[idx[2]].*field, arr[idx[3]].*field)};
}

template <typename OutT>
[[gnu::always_inline]] inline void scatter4_pair_pd(
    OutT* __restrict out, const int* __restrict idx, SimdF64 v0, SimdF64 v1) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l0::scatter4_pair_pd requires a 16-byte {double, double} output struct");
    const __m256d lo = _mm256_unpacklo_pd(v0.v, v1.v);
    const __m256d hi = _mm256_unpackhi_pd(v0.v, v1.v);
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[0]]), _mm256_castpd256_pd128(lo));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[1]]), _mm256_castpd256_pd128(hi));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[2]]), _mm256_extractf128_pd(lo, 1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[3]]), _mm256_extractf128_pd(hi, 1));
}

template <CompiledIR IR, std::size_t kStart, std::size_t kHotEnd,
          typename InT, typename OutT, typename InvokeFb, typename... Uniforms>
[[gnu::always_inline]] inline void run_indexed_split_f64_f32(
    const InT* __restrict in_arr, OutT* __restrict out_arr,
    int* __restrict idx, int n, InvokeFb& invoke_fb, Uniforms... uniforms) noexcept {
    constexpr std::size_t kRegs  = IR.reg_count > 0 ? IR.reg_count : 1;
    constexpr std::size_t kSplit = IR.split_pc;
    constexpr std::size_t kS1Len = kSplit - kStart;
    constexpr std::size_t kTail  = kHotEnd - kSplit;
    run_indexed<SimdF32>(
        idx, n,
        [&] [[gnu::always_inline]] (int, const int* blk) noexcept -> int {
            std::array<SimdF64, IR.live_split_count> lo_live;
            {
                std::array<SimdF64, kRegs> lo;
                StructLayout<InT>::template gather<SimdF64, IR>(in_arr, blk + 0, lo);
                std::size_t u = 0;
                ((lo[IR.uniform_param_regs[u++]] = detail::SimdOps<SimdF64>::set1(static_cast<double>(uniforms))), ...);
                detail::run_straight_line_simd_range<IR, kStart>(lo, std::make_index_sequence<kS1Len>{});
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((lo_live[Is] = lo[IR.live_split_regs[Is]]), ...);
                }(std::make_index_sequence<IR.live_split_count>{});
            }
            std::array<SimdF32, kRegs> f32;
            {
                std::array<SimdF64, kRegs> hi;
                StructLayout<InT>::template gather<SimdF64, IR>(in_arr, blk + 4, hi);
                std::size_t u = 0;
                ((hi[IR.uniform_param_regs[u++]] = detail::SimdOps<SimdF64>::set1(static_cast<double>(uniforms))), ...);
                detail::run_straight_line_simd_range<IR, kStart>(hi, std::make_index_sequence<kS1Len>{});
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    (([&]() {
                        constexpr uint16_t r = IR.live_split_regs[Is];
                        if constexpr (IR.live_split_is_mask[Is]) f32[r] = narrow_mask_f64_to_f32(lo_live[Is], hi[r]);
                        else                                     f32[r] = narrow_f64_to_f32(lo_live[Is], hi[r]);
                    }()), ...);
                }(std::make_index_sequence<IR.live_split_count>{});
            }
            detail::run_straight_line_simd_range<IR, kSplit>(f32, std::make_index_sequence<kTail>{});
            StructLayout<OutT>::template scatter<SimdF32, IR>(out_arr, blk, f32);
            if constexpr (IR.has_guard) return detail::SimdOps<SimdF32>::movemask(f32[IR.guard_reg]);
            else return 0;
        },
        invoke_fb);
}

} // namespace l0
#endif
