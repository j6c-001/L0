#pragma once
// L0 Batch & AoS<->SoA SIMD I/O Library
// Core contiguous & scalar StructLayout bindings + run_contiguous.
// Indexed/bucketed batch execution is auto-discovered via <l0/batch_indexed.h>.

#include <l0/compiler.h>
#include <l0/exec_simd_f.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l0 {

#if defined(__AVX2__)

template <typename T>
struct StructLayout;

#if __has_include(<l0/batch_f64.h>) && L0_HAS_QUANT_F64
} // namespace l0
#include <l0/batch_f64.h>
namespace l0 {
#define L0_HAS_BATCH_F64 1
#else
#define L0_HAS_BATCH_F64 0
#endif

/// Scalar binding helpers for cold `fallback { ... }` execution on a single record.
template <CompiledIR IR, FixedString N0, typename T, typename FieldT, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_scalar(
    const T& obj, FieldT T::*field, std::array<uint64_t, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_in_field(N0.view());
    if constexpr (r0 >= 0) {
        r[r0] = std::bit_cast<uint64_t>(static_cast<double>(obj.*field));
    }
}

template <CompiledIR IR, FixedString N0, typename T, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_scalar_sign(
    const T& obj, bool T::*field, std::array<uint64_t, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_in_field(N0.view());
    if constexpr (r0 >= 0) {
        r[r0] = std::bit_cast<uint64_t>((obj.*field) ? 1.0 : -1.0);
    }
}

template <CompiledIR IR, FixedString N0, FixedString N1, typename OutT, std::size_t NRegs>
[[gnu::always_inline]] inline void scatter_scalar_pair(
    OutT& out, const std::array<uint64_t, NRegs>& r) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l0::scatter_scalar_pair requires a 16-byte {double, double} output struct");
    constexpr int r0 = IR.find_fb_out_field(N0.view());
    constexpr int r1 = IR.find_fb_out_field(N1.view());
    auto* dst = reinterpret_cast<double*>(&out);
    dst[0] = (r0 >= 0) ? std::bit_cast<double>(r[r0]) : 0.0;
    dst[1] = (r1 >= 0) ? std::bit_cast<double>(r[r1]) : 0.0;
}

/// Scalar scatter for a 16-byte `{double, bool}` output struct.
template <CompiledIR IR, FixedString NVal, FixedString NFlag, typename OutT, std::size_t NRegs>
[[gnu::always_inline]] inline void scatter_scalar_f64_bool(
    OutT& out, const std::array<uint64_t, NRegs>& r) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l0::scatter_scalar_f64_bool requires a 16-byte {double, bool} output struct");
    constexpr int rv = IR.find_fb_out_field(NVal.view());
    constexpr int rf = IR.find_fb_out_field(NFlag.view());
    auto* dst_d = reinterpret_cast<double*>(&out);
    auto* dst_u = reinterpret_cast<uint64_t*>(&out);
    dst_d[0] = (rv >= 0) ? std::bit_cast<double>(r[rv]) : 0.0;
    dst_u[1] = (rf >= 0 && std::bit_cast<double>(r[rf]) != 0.0) ? 1ULL : 0ULL;
}

#if L0_HAS_BATCH_F64
/// Bind 4 contiguous double fields from a contiguous array `arr[0..3]` into `SimdF64`.
template <CompiledIR IR, FixedString N0, FixedString N1, FixedString N2, FixedString N3,
          typename T, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_contig_block4(
    const T* __restrict arr, double T::*first_field,
    std::array<SimdF64, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_hot_in_field(N0.view());
    constexpr int r1 = IR.find_hot_in_field(N1.view());
    constexpr int r2 = IR.find_hot_in_field(N2.view());
    constexpr int r3 = IR.find_hot_in_field(N3.view());
    if constexpr (r0 >= 0 || r1 >= 0 || r2 >= 0 || r3 >= 0) {
        SimdF64 f0, f1, f2, f3;
        load4_pd_block4(arr, first_field, f0, f1, f2, f3);
        if constexpr (r0 >= 0) r[r0] = f0;
        if constexpr (r1 >= 0) r[r1] = f1;
        if constexpr (r2 >= 0) r[r2] = f2;
        if constexpr (r3 >= 0) r[r3] = f3;
    }
}

/// Bind an adjacent `{double, bool}` pair from a contiguous array `arr[0..3]` into `SimdF64` (bool -> {+1.0, -1.0}).
template <CompiledIR IR, FixedString ND, FixedString NSign,
          typename T, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_contig_double_sign(
    const T* __restrict arr, double T::*dfield,
    std::array<SimdF64, NRegs>& r) noexcept {
    constexpr int rd = IR.find_hot_in_field(ND.view());
    constexpr int rs = IR.find_hot_in_field(NSign.view());
    if constexpr (rd >= 0 || rs >= 0) {
        SimdF64 d, s;
        load4_pd_double_and_sign(arr, dfield, d, s);
        if constexpr (rd >= 0) r[rd] = d;
        if constexpr (rs >= 0) r[rs] = s;
    }
}

/// Contiguous 4-wide store of a 16-byte `{double, bool}` output struct from `SimdF64`.
template <CompiledIR IR, FixedString NVal, FixedString NFlag, typename OutT, std::size_t NRegs>
[[gnu::always_inline]] inline void scatter_contig_f64_bool(
    OutT* __restrict out, const std::array<SimdF64, NRegs>& r) noexcept {
    constexpr int rv = IR.find_out_field(NVal.view());
    constexpr int rf = IR.find_out_field(NFlag.view());
    const SimdF64 val = (rv >= 0) ? r[rv] : SimdF64{_mm256_setzero_pd()};
    if constexpr (rf >= 0) {
        store4_f64_bool(out, val, r[rf]);
    } else {
        const __m256d ones_b = _mm256_castsi256_pd(_mm256_set1_epi64x(1));
        const __m256d lo_inter = _mm256_unpacklo_pd(val.v, ones_b);
        const __m256d hi_inter = _mm256_unpackhi_pd(val.v, ones_b);
        _mm256_storeu_pd(reinterpret_cast<double*>(out),     _mm256_permute2f128_pd(lo_inter, hi_inter, 0x20));
        _mm256_storeu_pd(reinterpret_cast<double*>(out + 2), _mm256_permute2f128_pd(lo_inter, hi_inter, 0x31));
    }
}
#endif

/// Cold out-of-line built-in L0 fallback runner.
template <CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
[[gnu::noinline, gnu::cold]] void invoke_internal_fallback(
    const InT* __restrict in_arr, OutT* __restrict out_arr, int k, Uniforms... uniforms) noexcept {
    if constexpr (IR.has_fallback) {
        constexpr std::size_t kAllRegs = IR.reg_count > 0 ? IR.reg_count : 1;
        std::array<uint64_t, kAllRegs> sregs{};
        StructLayout<InT>::template gather_scalar<IR>(in_arr[k], sregs);
        std::size_t u = 0;
        ((sregs[IR.uniform_param_regs[u++]] = std::bit_cast<uint64_t>(static_cast<double>(uniforms))), ...);
        detail::run_fallback_ir<IR>(sregs);
        StructLayout<OutT>::template scatter_scalar<IR>(out_arr[k], sregs);
    }
}

/// Cold out-of-line contiguous per-lane fallback dispatcher.
template <CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
[[gnu::noinline, gnu::cold]] void dispatch_internal_fallback_contig(
    const InT* __restrict in_arr, OutT* __restrict out_arr,
    int base, int bad_mask, Uniforms... uniforms) noexcept {
    for (int j = 0; j < 8; ++j) {
        if (bad_mask & (1 << j)) invoke_internal_fallback<IR>(in_arr, out_arr, base + j, uniforms...);
    }
}

/// Contiguous SIMD batch driver for single-kernel AoS arrays (`in_arr[0..n-1] -> out_arr[0..n-1]`).
template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
requires (sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_contiguous(
    const Program<IR>&, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int n, Uniforms... uniforms) noexcept {
    constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
    constexpr std::size_t kHotRegs = IR.hot_reg_count > 0 ? IR.hot_reg_count : (IR.reg_count > 0 ? IR.reg_count : 1);
    constexpr std::size_t kStart   = IR.has_batch_guard ? IR.batch_guard_end_pc : 0;
    constexpr std::size_t kHotEnd  = IR.has_fallback ? IR.fallback_pc : IR.inst_count;
    constexpr std::size_t kBody    = kHotEnd - kStart;

    if constexpr (IR.has_batch_guard) {
        constexpr std::size_t kBgRegs = IR.batch_guard_reg_count > 0 ? IR.batch_guard_reg_count : kHotRegs;
        std::array<uint64_t, kBgRegs> bregs{};
        std::size_t u = 0;
        ((bregs[IR.uniform_param_regs[u++]] = std::bit_cast<uint64_t>(static_cast<double>(uniforms))), ...);
        detail::run_straight_line_range<IR, 0>(bregs, std::make_index_sequence<kStart>{});
        if (__builtin_expect(bregs[IR.batch_guard_reg] != 0, 0)) {
            for (int i = 0; i < n; ++i) invoke_internal_fallback<IR>(in_arr, out_arr, i, uniforms...);
            return;
        }
    }

    int i = 0;
    for (; i + kLanes <= n; i += kLanes) {
        std::array<VecT, kHotRegs> vregs;
        StructLayout<InT>::template gather_contig<VecT, IR>(in_arr + i, vregs);
        std::size_t u = 0;
        ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
        detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kBody>{});
        StructLayout<OutT>::template scatter_contig<VecT, IR>(out_arr + i, vregs);
        if constexpr (IR.has_guard) {
            const int bad_mask = detail::SimdOps<VecT>::movemask(vregs[IR.guard_reg]);
            if (__builtin_expect(bad_mask != 0, 0)) {
                dispatch_internal_fallback_contig<IR>(in_arr, out_arr, i, bad_mask, uniforms...);
            }
        }
    }
    for (; i < n; ++i) {
        invoke_internal_fallback<IR>(in_arr, out_arr, i, uniforms...);
    }
}

/// Auto-pipelined L1d-chunked 2-pass contiguous SIMD batch driver for `lut2d` kernels.
/// Separates Stage 1 (prep + prefetch) and Stage 2 (LUT eval + finish) over 8-block L1d chunks
/// so each stage gets all 16 YMM registers (zero spills) while prefetches land in L1d.
template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename LutT, typename... Uniforms>
requires (IR.has_lut2d && sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_contiguous(
    const Program<IR>&, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int n, const LutT& lut, Uniforms... uniforms) noexcept {
    constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
    constexpr int kChunkBlocks = 8;
    constexpr int kChunk = kChunkBlocks * kLanes;
    constexpr std::size_t kHotRegs = IR.hot_reg_count > 0 ? IR.hot_reg_count : (IR.reg_count > 0 ? IR.reg_count : 1);
    constexpr std::size_t kStart   = IR.has_batch_guard ? IR.batch_guard_end_pc : 0;
    constexpr std::size_t kHotEnd  = IR.has_fallback ? IR.fallback_pc : IR.inst_count;
    constexpr std::size_t kS1Len   = IR.lut_pc - kStart;
    constexpr std::size_t kS2Start = IR.lut_pc + 1;
    constexpr std::size_t kS2Len   = kHotEnd - kS2Start;

    struct alignas(32) PipeBlock {
        std::array<VecT, IR.live_lut_count> live;
        typename LutT::PrefetchState lut_st;
    };
    alignas(64) PipeBlock buf[kChunkBlocks];

    auto run_chunk = [&] [[gnu::always_inline]] (int base, int blocks) noexcept {
        for (int b = 0; b < blocks; ++b) {
            std::array<VecT, kHotRegs> vregs;
            StructLayout<InT>::template gather_contig<VecT, IR>(in_arr + base + b * kLanes, vregs);
            std::size_t u = 0;
            ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
            detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kS1Len>{});
            buf[b].lut_st = lut.prep_and_prefetch(vregs[IR.lut_u_reg], vregs[IR.lut_v_reg]);
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ((buf[b].live[Is] = vregs[IR.live_lut_regs[Is]]), ...);
            }(std::make_index_sequence<IR.live_lut_count>{});
        }
        for (int b = 0; b < blocks; ++b) {
            std::array<VecT, kHotRegs> vregs;
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ((vregs[IR.live_lut_regs[Is]] = buf[b].live[Is]), ...);
            }(std::make_index_sequence<IR.live_lut_count>{});
            lut.eval(buf[b].lut_st, vregs[IR.lut_val_reg], vregs[IR.lut_ok_reg]);
            detail::run_straight_line_simd_range<IR, kS2Start>(vregs, std::make_index_sequence<kS2Len>{});
            StructLayout<OutT>::template scatter_contig<VecT, IR>(out_arr + base + b * kLanes, vregs);
            if constexpr (IR.has_guard) {
                const int bad_mask = detail::SimdOps<VecT>::movemask(vregs[IR.guard_reg]);
                if (__builtin_expect(bad_mask != 0, 0)) {
                    dispatch_internal_fallback_contig<IR>(in_arr, out_arr, base + b * kLanes, bad_mask, uniforms...);
                }
            }
        }
    };

    int i = 0;
    for (; i + kChunk <= n; i += kChunk) {
        run_chunk(i, kChunkBlocks);
    }
    const int rem_blocks = (n - i) / kLanes;
    if (rem_blocks > 0) {
        run_chunk(i, rem_blocks);
        i += rem_blocks * kLanes;
    }
    for (; i < n; ++i) {
        invoke_internal_fallback<IR>(in_arr, out_arr, i, uniforms...);
    }
}

#endif

} // namespace l0

#if __has_include(<l0/batch_indexed.h>)
#include <l0/batch_indexed.h>
#define L0_HAS_BATCH_INDEXED 1
#else
#define L0_HAS_BATCH_INDEXED 0
#endif
