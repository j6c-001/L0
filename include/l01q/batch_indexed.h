#pragma once
// Optional indexed & bucketed SIMD batch execution (gather/scatter, SimdAuto, BucketDispatcher).
// Auto-discovered by <l01q/batch.h> via __has_include(<l01q/batch_indexed.h>).

#if defined(__AVX2__)
#include <immintrin.h>

namespace l01q {

namespace detail {
inline constexpr float kSignF32[2] = {-1.0f, 1.0f};
} // namespace detail

/// Pad idx[n .. n+7] with idx[n-1] so tail SIMD gathers are always in-bounds.
[[gnu::always_inline]] inline void pad_indices8(int* __restrict idx, int n) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(idx + n), _mm256_set1_epi32(idx[n - 1]));
}

[[gnu::always_inline]] inline SimdF32 zero_f32() noexcept {
    return {_mm256_setzero_ps()};
}

/// 8-wide float32 gather from 4 contiguous double fields starting at `T::*first_field`.
template <typename T>
[[gnu::always_inline]] inline void gather8_f32_block4(
    const T* __restrict arr, const int* __restrict idx, double T::*first_field,
    SimdF32& f0, SimdF32& f1, SimdF32& f2, SimdF32& f3) noexcept {
    const __m128 r0 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[0]].*first_field)));
    const __m128 r1 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[1]].*first_field)));
    const __m128 r2 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[2]].*first_field)));
    const __m128 r3 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[3]].*first_field)));
    const __m128 r4 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[4]].*first_field)));
    const __m128 r5 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[5]].*first_field)));
    const __m128 r6 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[6]].*first_field)));
    const __m128 r7 = _mm256_cvtpd_ps(_mm256_loadu_pd(&(arr[idx[7]].*first_field)));

    const __m256 a0 = _mm256_insertf128_ps(_mm256_castps128_ps256(r0), r4, 1);
    const __m256 a1 = _mm256_insertf128_ps(_mm256_castps128_ps256(r1), r5, 1);
    const __m256 a2 = _mm256_insertf128_ps(_mm256_castps128_ps256(r2), r6, 1);
    const __m256 a3 = _mm256_insertf128_ps(_mm256_castps128_ps256(r3), r7, 1);

    const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
    const __m256 t1 = _mm256_unpackhi_ps(a0, a1);
    const __m256 t2 = _mm256_unpacklo_ps(a2, a3);
    const __m256 t3 = _mm256_unpackhi_ps(a2, a3);

    f0 = {_mm256_shuffle_ps(t0, t2, 0x44)};
    f1 = {_mm256_shuffle_ps(t0, t2, 0xEE)};
    f2 = {_mm256_shuffle_ps(t1, t3, 0x44)};
    f3 = {_mm256_shuffle_ps(t1, t3, 0xEE)};
}

/// 8-wide float32 gather from 2 contiguous double fields starting at `T::*first_field`.
template <typename T>
[[gnu::always_inline]] inline void gather8_f32_block2(
    const T* __restrict arr, const int* __restrict idx, double T::*first_field,
    SimdF32& f0, SimdF32& f1) noexcept {
    const __m128 p0 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[0]].*first_field)));
    const __m128 p1 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[1]].*first_field)));
    const __m128 p2 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[2]].*first_field)));
    const __m128 p3 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[3]].*first_field)));
    const __m128 p4 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[4]].*first_field)));
    const __m128 p5 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[5]].*first_field)));
    const __m128 p6 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[6]].*first_field)));
    const __m128 p7 = _mm_cvtpd_ps(_mm_loadu_pd(&(arr[idx[7]].*first_field)));

    const __m128 lo0 = _mm_movelh_ps(p0, p1);
    const __m128 lo1 = _mm_movelh_ps(p2, p3);
    const __m128 hi0 = _mm_movelh_ps(p4, p5);
    const __m128 hi1 = _mm_movelh_ps(p6, p7);

    const __m256 a = _mm256_insertf128_ps(_mm256_castps128_ps256(lo0), hi0, 1);
    const __m256 b = _mm256_insertf128_ps(_mm256_castps128_ps256(lo1), hi1, 1);

    f0 = {_mm256_shuffle_ps(a, b, 0x88)};
    f1 = {_mm256_shuffle_ps(a, b, 0xDD)};
}

/// 8-wide float32 gather for a single double field `T::*field`.
template <typename T>
[[gnu::always_inline]] inline SimdF32 gather8_f32_field(
    const T* __restrict arr, const int* __restrict idx, double T::*field) noexcept {
    const __m256d a = _mm256_setr_pd(arr[idx[0]].*field, arr[idx[1]].*field,
                                     arr[idx[2]].*field, arr[idx[3]].*field);
    const __m256d b = _mm256_setr_pd(arr[idx[4]].*field, arr[idx[5]].*field,
                                     arr[idx[6]].*field, arr[idx[7]].*field);
    return {_mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(a)), _mm256_cvtpd_ps(b), 1)};
}

/// 8-wide float32 sign gather: maps `bool` field to {+1.0f, -1.0f}.
template <typename T>
[[gnu::always_inline]] inline SimdF32 gather8_f32_sign(
    const T* __restrict arr, const int* __restrict idx, bool T::*field) noexcept {
    return {_mm256_setr_ps(
        detail::kSignF32[arr[idx[0]].*field], detail::kSignF32[arr[idx[1]].*field],
        detail::kSignF32[arr[idx[2]].*field], detail::kSignF32[arr[idx[3]].*field],
        detail::kSignF32[arr[idx[4]].*field], detail::kSignF32[arr[idx[5]].*field],
        detail::kSignF32[arr[idx[6]].*field], detail::kSignF32[arr[idx[7]].*field])};
}

/// 8-wide scatter of two SimdF32 vectors into 8 contiguous `{double, double}` output structs.
template <typename OutT>
[[gnu::always_inline]] inline void scatter8_pair_pd(
    OutT* __restrict out, const int* __restrict idx, SimdF32 v0, SimdF32 v1) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l01q::scatter8_pair_pd requires a 16-byte {double, double} output struct");
    const __m256d p0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v0.v));
    const __m256d s0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v1.v));
    const __m256d p1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v0.v, 1));
    const __m256d s1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v1.v, 1));

    const __m256d lo0 = _mm256_unpacklo_pd(p0, s0);
    const __m256d hi0 = _mm256_unpackhi_pd(p0, s0);
    const __m256d lo1 = _mm256_unpacklo_pd(p1, s1);
    const __m256d hi1 = _mm256_unpackhi_pd(p1, s1);

    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[0]]), _mm256_castpd256_pd128(lo0));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[1]]), _mm256_castpd256_pd128(hi0));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[2]]), _mm256_extractf128_pd(lo0, 1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[3]]), _mm256_extractf128_pd(hi0, 1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[4]]), _mm256_castpd256_pd128(lo1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[5]]), _mm256_castpd256_pd128(hi1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[6]]), _mm256_extractf128_pd(lo1, 1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[7]]), _mm256_extractf128_pd(hi1, 1));
}

#if L01Q_HAS_BATCH_F64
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
                  "l01q::scatter4_pair_pd requires a 16-byte {double, double} output struct");
    const __m256d lo = _mm256_unpacklo_pd(v0.v, v1.v);
    const __m256d hi = _mm256_unpackhi_pd(v0.v, v1.v);
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[0]]), _mm256_castpd256_pd128(lo));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[1]]), _mm256_castpd256_pd128(hi));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[2]]), _mm256_extractf128_pd(lo, 1));
    _mm_storeu_pd(reinterpret_cast<double*>(&out[idx[3]]), _mm256_extractf128_pd(hi, 1));
}
#endif

/// Cold out-of-line per-lane fallback dispatcher.
template <typename FallbackFn>
[[gnu::noinline, gnu::cold]] void dispatch_masked_fallback(
    const int* __restrict blk, int rem, int bad_mask, FallbackFn& fallback_fn) noexcept {
    for (int j = 0; j < rem; ++j) {
        if (bad_mask & (1 << j)) fallback_fn(blk[j]);
    }
}

/// Generic indexed SIMD batch driver.
template <typename VecT, typename StepFn, typename FallbackFn>
[[gnu::always_inline]] inline void run_indexed(
    int* __restrict idx, int n, StepFn&& step_fn, FallbackFn&& fallback_fn) noexcept {
    constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
    pad_indices8(idx, n);
    for (int i = 0; i < n; i += kLanes) {
        const int bad_mask = step_fn(i, idx + i);
        if (__builtin_expect(bad_mask != 0, 0)) {
            dispatch_masked_fallback(idx + i, std::min(kLanes, n - i), bad_mask, fallback_fn);
        }
    }
}

#if L01Q_HAS_BATCH_F64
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
#endif

/// Bind up to 4 contiguous double fields if any of them are referenced in `IR.in_fields`.
template <CompiledIR IR, FixedString N0, FixedString N1, FixedString N2, FixedString N3,
          typename T, typename VecT, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_block4(
    const T* __restrict arr, const int* __restrict idx, double T::*first_field,
    std::array<VecT, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_hot_in_field(N0.view());
    constexpr int r1 = IR.find_hot_in_field(N1.view());
    constexpr int r2 = IR.find_hot_in_field(N2.view());
    constexpr int r3 = IR.find_hot_in_field(N3.view());
    if constexpr (r0 >= 0 || r1 >= 0 || r2 >= 0 || r3 >= 0) {
        VecT f0, f1, f2, f3;
        if constexpr (std::is_same_v<VecT, SimdF32>) {
            gather8_f32_block4(arr, idx, first_field, f0, f1, f2, f3);
        }
#if L01Q_HAS_BATCH_F64
        else {
            gather4_pd_block4(arr, idx, first_field, f0, f1, f2, f3);
        }
#endif
        if constexpr (r0 >= 0) r[r0] = f0;
        if constexpr (r1 >= 0) r[r1] = f1;
        if constexpr (r2 >= 0) r[r2] = f2;
        if constexpr (r3 >= 0) r[r3] = f3;
    }
}

/// Bind up to 2 contiguous double fields.
template <CompiledIR IR, FixedString N0, FixedString N1,
          typename T, typename VecT, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_block2(
    const T* __restrict arr, const int* __restrict idx, double T::*m0, double T::*m1,
    std::array<VecT, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_hot_in_field(N0.view());
    constexpr int r1 = IR.find_hot_in_field(N1.view());
    if constexpr (r0 >= 0 && r1 >= 0) {
        if constexpr (std::is_same_v<VecT, SimdF32>) {
            VecT f0, f1;
            gather8_f32_block2(arr, idx, m0, f0, f1);
            r[r0] = f0;
            r[r1] = f1;
        }
#if L01Q_HAS_BATCH_F64
        else {
            r[r0] = gather4_pd_field(arr, idx, m0);
            r[r1] = gather4_pd_field(arr, idx, m1);
        }
#endif
    } else if constexpr (r0 >= 0) {
        if constexpr (std::is_same_v<VecT, SimdF32>) r[r0] = gather8_f32_field(arr, idx, m0);
#if L01Q_HAS_BATCH_F64
        else                                         r[r0] = gather4_pd_field(arr, idx, m0);
#endif
    } else if constexpr (r1 >= 0) {
        if constexpr (std::is_same_v<VecT, SimdF32>) r[r1] = gather8_f32_field(arr, idx, m1);
#if L01Q_HAS_BATCH_F64
        else                                         r[r1] = gather4_pd_field(arr, idx, m1);
#endif
    }
}

/// Bind a bool field as {+1.0, -1.0} sign vector if referenced in `IR.in_fields`.
template <CompiledIR IR, FixedString N0, typename T, typename VecT, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_sign(
    const T* __restrict arr, const int* __restrict idx, bool T::*field,
    std::array<VecT, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_hot_in_field(N0.view());
    if constexpr (r0 >= 0) {
        if constexpr (std::is_same_v<VecT, SimdF32>) {
            r[r0] = gather8_f32_sign(arr, idx, field);
        } else {
            r[r0] = {_mm256_setr_pd(arr[idx[0]].*field ? 1.0 : -1.0, arr[idx[1]].*field ? 1.0 : -1.0,
                                    arr[idx[2]].*field ? 1.0 : -1.0, arr[idx[3]].*field ? 1.0 : -1.0)};
        }
    }
}

/// Scatter two named `out_rec` fields into a 16-byte `{double, double}` output struct.
template <CompiledIR IR, FixedString N0, FixedString N1, typename OutT, typename VecT, std::size_t NRegs>
[[gnu::always_inline]] inline void scatter_pair(
    OutT* __restrict out, const int* __restrict idx, const std::array<VecT, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_out_field(N0.view());
    constexpr int r1 = IR.find_out_field(N1.view());
    if constexpr (std::is_same_v<VecT, SimdF32>) {
        const SimdF32 v0 = (r0 >= 0) ? r[r0] : zero_f32();
        const SimdF32 v1 = (r1 >= 0) ? r[r1] : zero_f32();
        scatter8_pair_pd(out, idx, v0, v1);
    }
#if L01Q_HAS_BATCH_F64
    else {
        const SimdF64 v0 = (r0 >= 0) ? r[r0] : SimdF64{_mm256_setzero_pd()};
        const SimdF64 v1 = (r1 >= 0) ? r[r1] : SimdF64{_mm256_setzero_pd()};
        scatter4_pair_pd(out, idx, v0, v1);
    }
#endif
}

/// Cold out-of-line per-lane dispatcher for built-in L01Q `fallback { ... }` blocks.
template <CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
[[gnu::noinline, gnu::cold]] void dispatch_internal_fallback_masked(
    const InT* __restrict in_arr, OutT* __restrict out_arr,
    const int* __restrict blk, int rem, int bad_mask, Uniforms... uniforms) noexcept {
    for (int j = 0; j < rem; ++j) {
        if (bad_mask & (1 << j)) invoke_internal_fallback<IR>(in_arr, out_arr, blk[j], uniforms...);
    }
}

/// Cold out-of-line whole-bucket dispatcher for `batch_guard` trips.
template <CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
[[gnu::noinline, gnu::cold]] void dispatch_internal_fallback_all(
    const InT* __restrict in_arr, OutT* __restrict out_arr,
    const int* __restrict idx, int n, Uniforms... uniforms) noexcept {
    for (int i = 0; i < n; ++i) invoke_internal_fallback<IR>(in_arr, out_arr, idx[i], uniforms...);
}

struct InternalFallback {};
struct SimdAuto {};

/// One-line indexed batch execution for `in_rec`/`out_rec` L01Q kernels.
template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename FallbackFn, typename... Uniforms>
requires (sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_indexed(
    const Program<IR>& prog, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int* __restrict idx, int n, FallbackFn&& fallback_fn, Uniforms... uniforms) noexcept {
    constexpr std::size_t kHotRegs = IR.hot_reg_count > 0 ? IR.hot_reg_count : (IR.reg_count > 0 ? IR.reg_count : 1);
    constexpr std::size_t kStart   = IR.has_batch_guard ? IR.batch_guard_end_pc : 0;
    constexpr std::size_t kHotEnd  = IR.has_fallback ? IR.fallback_pc : IR.inst_count;
    constexpr bool kInternalFb     = std::is_same_v<std::remove_cvref_t<FallbackFn>, InternalFallback>;

    if constexpr (IR.has_batch_guard) {
        constexpr std::size_t kBgRegs = IR.batch_guard_reg_count > 0 ? IR.batch_guard_reg_count : kHotRegs;
        std::array<uint64_t, kBgRegs> bregs{};
        std::size_t u = 0;
        ((bregs[IR.uniform_param_regs[u++]] = std::bit_cast<uint64_t>(static_cast<double>(uniforms))), ...);
        detail::run_straight_line_range<IR, 0>(bregs, std::make_index_sequence<kStart>{});
        if (__builtin_expect(bregs[IR.batch_guard_reg] != 0, 0)) {
            if constexpr (kInternalFb) {
                dispatch_internal_fallback_all<IR>(in_arr, out_arr, idx, n, uniforms...);
            } else {
                for (int i = 0; i < n; ++i) fallback_fn(idx[i]);
            }
            return;
        }
    }

    auto dispatch_lanes = [&](const int* blk, int rem, int bad_mask) noexcept {
        if constexpr (kInternalFb) {
            dispatch_internal_fallback_masked<IR>(in_arr, out_arr, blk, rem, bad_mask, uniforms...);
        } else {
            dispatch_masked_fallback(blk, rem, bad_mask, fallback_fn);
        }
    };

    if constexpr (std::is_same_v<VecT, SimdAuto>) {
        if constexpr (IR.split_pc == 0) {
            constexpr std::size_t kBody = kHotEnd - kStart;
            pad_indices8(idx, n);
            for (int i = 0; i < n; i += 8) {
                std::array<SimdF32, kHotRegs> vregs;
                StructLayout<InT>::template gather<SimdF32, IR>(in_arr, idx + i, vregs);
                std::size_t u = 0;
                ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<SimdF32>::set1(static_cast<double>(uniforms))), ...);
                detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kBody>{});
                StructLayout<OutT>::template scatter<SimdF32, IR>(out_arr, idx + i, vregs);
                if constexpr (IR.has_guard) {
                    const int bad_mask = detail::SimdOps<SimdF32>::movemask(vregs[IR.guard_reg]);
                    if (__builtin_expect(bad_mask != 0, 0)) {
                        dispatch_lanes(idx + i, std::min(8, n - i), bad_mask);
                    }
                }
            }
        }
#if L01Q_HAS_BATCH_F64
        else {
            auto invoke_fb = [&](int k) noexcept {
                if constexpr (kInternalFb) invoke_internal_fallback<IR>(in_arr, out_arr, k, uniforms...);
                else fallback_fn(k);
            };
            run_indexed_split_f64_f32<IR, kStart, kHotEnd>(in_arr, out_arr, idx, n, invoke_fb, uniforms...);
        }
#endif
        return;
    } else {
        (void)prog;
        constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
        constexpr std::size_t kBody = kHotEnd - kStart;
        pad_indices8(idx, n);
        for (int i = 0; i < n; i += kLanes) {
            std::array<VecT, kHotRegs> vregs;
            StructLayout<InT>::template gather<VecT, IR>(in_arr, idx + i, vregs);
            std::size_t u = 0;
            ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
            detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kBody>{});
            StructLayout<OutT>::template scatter<VecT, IR>(out_arr, idx + i, vregs);
            if constexpr (IR.has_guard) {
                const int bad_mask = detail::SimdOps<VecT>::movemask(vregs[IR.guard_reg]);
                if (__builtin_expect(bad_mask != 0, 0)) {
                    dispatch_lanes(idx + i, std::min(kLanes, n - i), bad_mask);
                }
            }
        }
    }
}

template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename FallbackFn, typename... Uniforms>
requires (sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::noinline]] void run_bucket(
    const Program<IR>& prog, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int* __restrict idx, int n, FallbackFn fallback_fn, Uniforms... uniforms) noexcept {
    run_indexed<VecT>(prog, in_arr, out_arr, idx, n, fallback_fn, uniforms...);
}

template <typename ProgT, typename FallbackFn, typename... Uniforms>
struct Route {
    ProgT prog;
    FallbackFn fallback;
    std::tuple<Uniforms...> uniforms;

    template <typename VecT, typename InT, typename OutT>
    [[gnu::always_inline]] void launch(
        const InT* __restrict in_arr, OutT* __restrict out_arr,
        int* __restrict idx, int n) const noexcept {
        std::apply([&](auto... us) {
            run_bucket<VecT>(prog, in_arr, out_arr, idx, n, fallback, us...);
        }, uniforms);
    }
};

template <CompiledIR IR, typename... Uniforms>
requires (sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline auto route(Program<IR> prog, Uniforms... uniforms) noexcept {
    return Route<Program<IR>, InternalFallback, Uniforms...>{prog, InternalFallback{}, std::tuple<Uniforms...>{uniforms...}};
}

template <CompiledIR IR, typename FallbackFn, typename... Uniforms>
requires (!std::is_arithmetic_v<std::remove_cvref_t<FallbackFn>> && sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline auto route(Program<IR> prog, FallbackFn fallback, Uniforms... uniforms) noexcept {
    return Route<Program<IR>, FallbackFn, Uniforms...>{prog, fallback, std::tuple<Uniforms...>{uniforms...}};
}

template <int NumBuckets, int ChunkSize = 256>
struct BucketDispatcher {
    alignas(64) int idx_buf[NumBuckets][ChunkSize + 8];
    alignas(64) int cnt[NumBuckets];

    template <typename VecT, typename InT, typename OutT, typename ClassifyFn, typename... Routes>
    requires (sizeof...(Routes) == static_cast<std::size_t>(NumBuckets))
    [[gnu::always_inline]] void dispatch(
        const InT* __restrict in_arr, OutT* __restrict out_arr, int count,
        ClassifyFn&& classify_fn, const Routes&... routes) noexcept {
        auto route_tuple = std::forward_as_tuple(routes...);
        for (int base = 0; base < count; base += ChunkSize) {
            const int end = std::min(base + ChunkSize, count);
            for (int b = 0; b < NumBuckets; ++b) cnt[b] = 0;
            for (int i = base; i < end; ++i) {
                const uint64_t b = classify_fn(in_arr[i]);
                if (__builtin_expect(b < static_cast<uint64_t>(NumBuckets), 1)) {
                    idx_buf[b][cnt[b]++] = i;
                } else {
                    out_arr[i] = OutT{};
                }
            }
            [&]<std::size_t... Bs>(std::index_sequence<Bs...>) {
                (([&]() {
                    if (cnt[Bs] > 0) {
                        std::get<Bs>(route_tuple).template launch<VecT>(in_arr, out_arr, idx_buf[Bs], cnt[Bs]);
                    }
                }()), ...);
            }(std::make_index_sequence<static_cast<std::size_t>(NumBuckets)>{});
        }
    }
};

} // namespace l01q
#endif
