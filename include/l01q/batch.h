#pragma once
// L01Q Batch & AoS<->SoA SIMD I/O Library
// Core contiguous & scalar StructLayout bindings + run_contiguous.
// Indexed/bucketed batch execution is auto-discovered via <l01q/batch_indexed.h>.

#include <l01q/compiler.h>
#include <l01q/exec_simd_f.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l01q {

#if defined(__AVX2__)

template <typename T>
struct StructLayout;

#if __has_include(<l01q/batch_f64.h>) && L01Q_HAS_QUANT_F64
} // namespace l01q
#include <l01q/batch_f64.h>
namespace l01q {
#define L01Q_HAS_BATCH_F64 1
#else
#define L01Q_HAS_BATCH_F64 0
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

template <CompiledIR IR, FixedString N0, typename T, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_scalar_bool(
    const T& obj, bool T::*field, std::array<uint64_t, NRegs>& r) noexcept {
    constexpr int r0 = IR.find_in_field(N0.view());
    if constexpr (r0 >= 0) {
        r[r0] = (obj.*field) ? 1ULL : 0ULL;
    }
}

template <CompiledIR IR, FixedString N0, FixedString N1, typename OutT, std::size_t NRegs>
[[gnu::always_inline]] inline void scatter_scalar_pair(
    OutT& out, const std::array<uint64_t, NRegs>& r) noexcept {
    static_assert(sizeof(OutT) == 16 && alignof(OutT) >= 8,
                  "l01q::scatter_scalar_pair requires a 16-byte {double, double} output struct");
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
                  "l01q::scatter_scalar_f64_bool requires a 16-byte {double, bool} output struct");
    constexpr int rv = IR.find_fb_out_field(NVal.view());
    constexpr int rf = IR.find_fb_out_field(NFlag.view());
    auto* dst_d = reinterpret_cast<double*>(&out);
    auto* dst_u = reinterpret_cast<uint64_t*>(&out);
    dst_d[0] = (rv >= 0) ? std::bit_cast<double>(r[rv]) : 0.0;
    dst_u[1] = (rf >= 0 && std::bit_cast<double>(r[rf]) != 0.0) ? 1ULL : 0ULL;
}

#if L01Q_HAS_BATCH_F64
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

/// Bind an adjacent `{double, bool}` pair from a contiguous array `arr[0..3]` into `SimdF64` (bool -> SIMD mask).
template <CompiledIR IR, FixedString ND, FixedString NBool,
          typename T, std::size_t NRegs>
[[gnu::always_inline]] inline void bind_contig_double_bool(
    const T* __restrict arr, double T::*dfield, bool T::*bfield,
    std::array<SimdF64, NRegs>& r) noexcept {
    constexpr int rd = IR.find_hot_in_field(ND.view());
    constexpr int rb = IR.find_hot_in_field(NBool.view());
    if constexpr (rd >= 0 || rb >= 0) {
        SimdF64 d, m;
        load4_pd_double_and_bool(arr, dfield, bfield, d, m);
        if constexpr (rd >= 0) r[rd] = d;
        if constexpr (rb >= 0) r[rb] = m;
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

/// Contiguous 4-wide store of a 16-byte `{double, bool}` output struct from `SimdF64` (lane order [0, 2, 1, 3]).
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
        _mm256_storeu_pd(reinterpret_cast<double*>(out),     _mm256_unpacklo_pd(val.v, ones_b));
        _mm256_storeu_pd(reinterpret_cast<double*>(out + 2), _mm256_unpackhi_pd(val.v, ones_b));
    }
}
#endif

/// Cold out-of-line built-in L01Q fallback runner.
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
template <CompiledIR IR, bool PermutedLanes = true, typename InT, typename OutT, typename... Uniforms>
[[gnu::noinline, gnu::cold]] void dispatch_internal_fallback_contig(
    const InT* __restrict in_arr, OutT* __restrict out_arr,
    int base, int bad_mask, Uniforms... uniforms) noexcept {
    constexpr int kLaneMap[8] = {0, 2, 1, 3, 4, 6, 5, 7};
    while (bad_mask) {
        const int lane = __builtin_ctz(bad_mask);
        const int idx  = PermutedLanes ? kLaneMap[lane] : lane;
        invoke_internal_fallback<IR>(in_arr, out_arr, base + idx, uniforms...);
        bad_mask &= bad_mask - 1;
    }
}

/// Contiguous SIMD batch driver for single-kernel AoS arrays (`in_arr[0..n-1] -> out_arr[0..n-1]`).
template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename... Uniforms>
requires (sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_contiguous(
    const Program<IR>&, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int n, Uniforms... uniforms) noexcept {
    if (n <= 0) return;
    constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
    constexpr bool kPermuted = (kLanes == 4);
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
                dispatch_internal_fallback_contig<IR, kPermuted>(in_arr, out_arr, i, bad_mask, uniforms...);
            }
        }
    }
    for (; i < n; ++i) {
        invoke_internal_fallback<IR>(in_arr, out_arr, i, uniforms...);
    }
}

/// Auto-pipelined L1d-chunked contiguous SIMD batch driver for `lut2d` kernels.
/// Dispatches to the 3-pass L1d-resident 8-wide pipeline for `LogBicubicTable2D`
/// and the 2-pass 8-block pipeline for `BicubicTable2D`.
template <typename VecT, CompiledIR IR, typename InT, typename OutT, typename LutT, typename... Uniforms>
requires (IR.has_lut2d && sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_contiguous(
    const Program<IR>&, const InT* __restrict in_arr, OutT* __restrict out_arr,
    int n, const LutT& lut, Uniforms... uniforms) noexcept {
    if (n <= 0) return;
    constexpr int kLanes = static_cast<int>(detail::SimdOps<VecT>::kLanes);
    constexpr bool kPermuted = (kLanes == 4);
    constexpr std::size_t kHotRegs = IR.hot_reg_count > 0 ? IR.hot_reg_count : (IR.reg_count > 0 ? IR.reg_count : 1);
    constexpr std::size_t kStart   = IR.has_batch_guard ? IR.batch_guard_end_pc : 0;
    constexpr std::size_t kHotEnd  = IR.has_fallback ? IR.fallback_pc : IR.inst_count;
    constexpr std::size_t kS1Len   = IR.lut_pc - kStart;
    constexpr std::size_t kS2Start = IR.lut_pc + 1;
    constexpr std::size_t kS2Len   = kHotEnd - kS2Start;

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

    if constexpr (requires { LutT::kInvDu; }) {
        constexpr int kChunkBlocks = 32;
        constexpr std::size_t kLiveCnt = IR.live_lut_count > 0 ? IR.live_lut_count : 1;

        struct alignas(64) Pass1Blk {
            double fu[2 * kLanes];
            double zs[2 * kLanes];
            double den[2 * kLanes];
        };
        struct alignas(64) Pass2Blk {
            float    x_f[2 * kLanes];
            float    y_f[2 * kLanes];
            uint32_t off[2 * kLanes];
            int      bad8;
            int      pad[7];
            double   live[kLiveCnt][2 * kLanes];
        };
        struct alignas(64) ChunkScratch {
            Pass1Blk p1[kChunkBlocks / 2];
            Pass2Blk p2[kChunkBlocks / 2 + 1];
        };
        static ChunkScratch scratch;
        ChunkScratch* const __restrict sc = &scratch;
        const char* const __restrict tbytes = lut.table_bytes();

        const int n8 = n & ~7;
        for (int base = 0; base < n8; base += kChunkBlocks * kLanes) {
            const int rem = n8 - base;
            const int ng2 = (rem >= kChunkBlocks * kLanes) ? (kChunkBlocks / 2) : (rem >> 3);

            const InT* __restrict in_p = in_arr + base;
            for (int g2 = 0; g2 < ng2; ++g2, in_p += 8) {
                Pass1Blk* const __restrict b1 = &sc->p1[g2];
                Pass2Blk* const __restrict b2 = &sc->p2[g2];
                std::array<VecT, kHotRegs> vregs;
                StructLayout<InT>::template gather_contig<VecT, IR>(in_p, vregs);
                {
                    std::size_t u = 0;
                    ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
                }
                detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kS1Len>{});
                _mm256_store_pd(b1->fu, vregs[IR.lut_u_reg].v);
                _mm256_store_pd(b1->zs, vregs[IR.lut_v_reg].v);
                if constexpr (IR.lut_has_denom) _mm256_store_pd(b1->den, vregs[IR.lut_d_reg].v);
                int m0 = 0;
                if constexpr (IR.has_pre_guard) m0 = detail::SimdOps<VecT>::movemask(vregs[IR.pre_guard_reg]);
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((_mm256_store_pd(b2->live[Is], vregs[IR.live_lut_regs[Is]].v)), ...);
                }(std::make_index_sequence<IR.live_lut_count>{});

                StructLayout<InT>::template gather_contig<VecT, IR>(in_p + kLanes, vregs);
                {
                    std::size_t u = 0;
                    ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
                }
                detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kS1Len>{});
                _mm256_store_pd(b1->fu + kLanes, vregs[IR.lut_u_reg].v);
                _mm256_store_pd(b1->zs + kLanes, vregs[IR.lut_v_reg].v);
                if constexpr (IR.lut_has_denom) _mm256_store_pd(b1->den + kLanes, vregs[IR.lut_d_reg].v);
                int m1 = 0;
                if constexpr (IR.has_pre_guard) m1 = detail::SimdOps<VecT>::movemask(vregs[IR.pre_guard_reg]);
                b2->bad8 = m0 | (m1 << 4);
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((_mm256_store_pd(b2->live[Is] + kLanes, vregs[IR.live_lut_regs[Is]].v)), ...);
                }(std::make_index_sequence<IR.live_lut_count>{});
            }

            if constexpr (IR.lut_has_denom) {
                __m256d inv_du = _mm256_set1_pd(LutT::kInvDu);
                asm("" : "+x"(inv_du));
                __m256d inv_d0 = _mm256_div_pd(inv_du, _mm256_load_pd(sc->p1[0].den));
                __m256d inv_d1 = _mm256_div_pd(inv_du, _mm256_load_pd(sc->p1[0].den + kLanes));
                for (int g2 = 0; g2 + 1 < ng2; ++g2) {
                    const int bad_iv = lut.prep_store_pipe_8(
                        sc->p1[g2].fu, sc->p1[g2].zs, inv_d0, inv_d1, sc->p1[g2 + 1].den, inv_du,
                        sc->p2[g2].x_f, sc->p2[g2].y_f, sc->p2[g2 + 1].off);
                    lut.prefetch_offs_8(sc->p2[g2].off, tbytes);
                    sc->p2[g2].bad8 |= bad_iv;
                }
                const int g2 = ng2 - 1;
                const int bad_iv = lut.prep_store_pipe_8(
                    sc->p1[g2].fu, sc->p1[g2].zs, inv_d0, inv_d1, nullptr, inv_du,
                    sc->p2[g2].x_f, sc->p2[g2].y_f, sc->p2[g2 + 1].off);
                lut.prefetch_offs_8(sc->p2[g2].off, tbytes);
                sc->p2[g2].bad8 |= bad_iv;
            } else {
                for (int g2 = 0; g2 < ng2; ++g2) {
                    const int bad_iv = lut.prep_store_8(
                        sc->p1[g2].fu, sc->p1[g2].zs,
                        sc->p2[g2].x_f, sc->p2[g2].y_f, sc->p2[g2 + 1].off);
                    lut.prefetch_offs_8(sc->p2[g2].off, tbytes);
                    sc->p2[g2].bad8 |= bad_iv;
                }
            }
            lut.prefetch_offs_8(sc->p2[ng2].off, tbytes);

            OutT* __restrict out_p = out_arr + base;
            for (int g2 = 0; g2 < ng2; ++g2, out_p += 8) {
                const Pass2Blk* const __restrict b2 = &sc->p2[g2];
                std::array<VecT, kHotRegs> vregs0, vregs1;
                const int bad_lut8 = lut.eval_masked_8(
                    b2->x_f, b2->y_f, sc->p2[g2 + 1].off, tbytes,
                    vregs0[IR.lut_val_reg], vregs1[IR.lut_val_reg]);
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((vregs0[IR.live_lut_regs[Is]] = VecT{_mm256_load_pd(b2->live[Is])}), ...);
                    ((vregs1[IR.live_lut_regs[Is]] = VecT{_mm256_load_pd(b2->live[Is] + kLanes)}), ...);
                }(std::make_index_sequence<IR.live_lut_count>{});
                detail::run_straight_line_simd_range<IR, kS2Start>(vregs0, std::make_index_sequence<kS2Len>{});
                detail::run_straight_line_simd_range<IR, kS2Start>(vregs1, std::make_index_sequence<kS2Len>{});
                StructLayout<OutT>::template scatter_contig<VecT, IR>(out_p, vregs0);
                StructLayout<OutT>::template scatter_contig<VecT, IR>(out_p + kLanes, vregs1);
                int bad_both = b2->bad8 | bad_lut8;
                if constexpr (IR.has_guard && (!IR.has_pre_guard || IR.guard_reg != IR.pre_guard_reg)) {
                    bad_both |= detail::SimdOps<VecT>::movemask(vregs0[IR.guard_reg])
                              | (detail::SimdOps<VecT>::movemask(vregs1[IR.guard_reg]) << 4);
                }
                if (__builtin_expect(bad_both != 0, 0)) {
                    dispatch_internal_fallback_contig<IR, kPermuted>(in_arr, out_arr, static_cast<int>(out_p - out_arr), bad_both, uniforms...);
                }
            }
        }

        for (int i = n8; i < n; ++i) {
            invoke_internal_fallback<IR>(in_arr, out_arr, i, uniforms...);
        }
    } else {
        constexpr int kChunkBlocks = 8;
        constexpr int kChunk = kChunkBlocks * kLanes;

        struct alignas(32) PipeBlock {
            std::array<VecT, IR.live_lut_count> live;
            typename LutT::PrefetchState lut_st;
            int bad_s1;
        };
        alignas(64) PipeBlock buf[kChunkBlocks];

        auto run_chunk = [&] [[gnu::always_inline]] (int base, int blocks) noexcept {
            for (int b = 0; b < blocks; ++b) {
                std::array<VecT, kHotRegs> vregs;
                StructLayout<InT>::template gather_contig<VecT, IR>(in_arr + base + b * kLanes, vregs);
                std::size_t u = 0;
                ((vregs[IR.uniform_param_regs[u++]] = detail::SimdOps<VecT>::set1(static_cast<double>(uniforms))), ...);
                detail::run_straight_line_simd_range<IR, kStart>(vregs, std::make_index_sequence<kS1Len>{});
                lut.prep_and_prefetch(vregs[IR.lut_u_reg], vregs[IR.lut_v_reg], buf[b].lut_st);
                if constexpr (IR.has_pre_guard) {
                    buf[b].bad_s1 = detail::SimdOps<VecT>::movemask(vregs[IR.pre_guard_reg]);
                } else {
                    buf[b].bad_s1 = 0;
                }
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((buf[b].live[Is] = vregs[IR.live_lut_regs[Is]]), ...);
                }(std::make_index_sequence<IR.live_lut_count>{});
            }
            for (int b = 0; b < blocks; ++b) {
                std::array<VecT, kHotRegs> vregs;
                [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                    ((vregs[IR.live_lut_regs[Is]] = buf[b].live[Is]), ...);
                }(std::make_index_sequence<IR.live_lut_count>{});
                int bad_mask = buf[b].bad_s1;
                if constexpr (IR.lut_auto_guard) {
                    bad_mask |= lut.eval_masked(buf[b].lut_st, vregs[IR.lut_val_reg]);
                } else {
                    lut.eval(buf[b].lut_st, vregs[IR.lut_val_reg], vregs[IR.lut_ok_reg]);
                }
                detail::run_straight_line_simd_range<IR, kS2Start>(vregs, std::make_index_sequence<kS2Len>{});
                StructLayout<OutT>::template scatter_contig<VecT, IR>(out_arr + base + b * kLanes, vregs);
                if constexpr (IR.has_guard && (!IR.has_pre_guard || IR.guard_reg != IR.pre_guard_reg)) {
                    bad_mask |= detail::SimdOps<VecT>::movemask(vregs[IR.guard_reg]);
                }
                if (__builtin_expect(bad_mask != 0, 0)) {
                    dispatch_internal_fallback_contig<IR, kPermuted>(in_arr, out_arr, base + b * kLanes, bad_mask, uniforms...);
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
}

#endif

/// Named SoA field pointer binding for `l01q::run_soa`.
template <FixedString Name, typename T>
struct SoaField {
    static constexpr FixedString name = Name;
    T* ptr;
};

template <FixedString Name, typename T>
[[gnu::always_inline]] constexpr SoaField<Name, const T> soa_in(const T* p) noexcept {
    return {p};
}

template <FixedString Name, typename T>
[[gnu::always_inline]] constexpr SoaField<Name, T> soa_out(T* p) noexcept {
    return {p};
}

template <typename... Fields>
struct SoaBindings {
    std::tuple<Fields...> fields;
    constexpr explicit SoaBindings(Fields... fs) noexcept : fields(fs...) {}
};

template <typename... Fields>
[[gnu::always_inline]] constexpr SoaBindings<Fields...> soa_fields(Fields... fs) noexcept {
    return SoaBindings<Fields...>(fs...);
}

namespace detail {

template <CompiledIR IR, typename... InFields, typename... OutFields, typename... Uniforms>
[[gnu::always_inline]] inline void run_soa_scalar_elem(
    int idx,
    const SoaBindings<InFields...>& ins,
    const SoaBindings<OutFields...>& outs,
    Uniforms... uniforms) noexcept {
    constexpr std::size_t kRegs = IR.reg_count > 0 ? IR.reg_count : 1;
    std::array<uint64_t, kRegs> sregs{};
    std::apply([&](const auto&... f) {
        (([&] {
            using F = std::decay_t<decltype(f)>;
            using Elem = std::remove_cv_t<std::remove_pointer_t<decltype(f.ptr)>>;
            constexpr int r = IR.find_in_field(F::name.view());
            if constexpr (r >= 0) {
                if constexpr (std::is_integral_v<Elem>) {
                    sregs[static_cast<std::size_t>(r)] = static_cast<uint64_t>(f.ptr[idx]);
                } else {
                    sregs[static_cast<std::size_t>(r)] = std::bit_cast<uint64_t>(static_cast<double>(f.ptr[idx]));
                }
            }
        }()), ...);
    }, ins.fields);
    std::size_t u = 0;
    ((sregs[IR.uniform_param_regs[u++]] = std::bit_cast<uint64_t>(static_cast<double>(uniforms))), ...);
    run_straight_line_range<IR, 0>(sregs, std::make_index_sequence<IR.inst_count>{});
    std::apply([&](const auto&... f) {
        (([&] {
            using F = std::decay_t<decltype(f)>;
            using OutElem = std::remove_pointer_t<decltype(f.ptr)>;
            constexpr int r = IR.find_out_field(F::name.view());
            if constexpr (r >= 0) {
                if constexpr (std::is_integral_v<OutElem>) {
                    f.ptr[idx] = static_cast<OutElem>(sregs[static_cast<std::size_t>(r)]);
                } else {
                    f.ptr[idx] = static_cast<OutElem>(std::bit_cast<double>(sregs[static_cast<std::size_t>(r)]));
                }
            }
        }()), ...);
    }, outs.fields);
}

#if defined(__AVX2__) || defined(__wasm_simd128__) || (defined(__ARM_NEON) && defined(__aarch64__))
template <CompiledIR IR, std::size_t StartPC, std::size_t Streams, typename VecT, std::size_t NRegs, std::size_t... Is>
[[gnu::always_inline]] inline void run_straight_line_simd_multi(
    std::array<std::array<VecT, NRegs>, Streams>& vregs,
    std::index_sequence<Is...>) noexcept {
    ([&]<std::size_t PC>() {
        [&]<std::size_t... S>(std::index_sequence<S...>) {
            (exec_inst_simd<IR.insts[StartPC + PC]>(vregs[S]), ...);
        }(std::make_index_sequence<Streams>{});
    }.template operator()<Is>(), ...);
}

template <CompiledIR IR, typename VecT, std::size_t NRegs, typename FieldT>
[[gnu::always_inline]] inline void soa_load_field_simd(
    std::array<VecT, NRegs>& vregs, int off, const FieldT& f) noexcept {
    using Ops = detail::SimdOps<VecT>;
    using Elem = std::remove_cv_t<std::remove_pointer_t<decltype(f.ptr)>>;
    constexpr int r = IR.find_in_field(FieldT::name.view());
    if constexpr (r >= 0) {
        if constexpr (std::is_integral_v<Elem>) {
            vregs[static_cast<std::size_t>(r)] = Ops::loadu_bits(f.ptr + off);
        } else {
            vregs[static_cast<std::size_t>(r)] = Ops::loadu(f.ptr + off);
        }
    }
}

template <CompiledIR IR, typename VecT, std::size_t NRegs, typename FieldT>
[[gnu::always_inline]] inline void soa_store_field_simd(
    const std::array<VecT, NRegs>& vregs, int off, const FieldT& f) noexcept {
    using Ops = detail::SimdOps<VecT>;
    using OutElem = std::remove_pointer_t<decltype(f.ptr)>;
    constexpr int r = IR.find_out_field(FieldT::name.view());
    if constexpr (r >= 0) {
        if constexpr (std::is_integral_v<OutElem>) {
            Ops::storeu_bits(f.ptr + off, vregs[static_cast<std::size_t>(r)]);
        } else {
            Ops::storeu(f.ptr + off, vregs[static_cast<std::size_t>(r)]);
        }
    }
}

template <CompiledIR IR, typename VecT, std::size_t NRegs, typename... InFields, typename... Uniforms>
[[gnu::always_inline]] inline void soa_load_stream_simd(
    std::array<VecT, NRegs>& vregs, int off,
    const SoaBindings<InFields...>& ins, Uniforms... uniforms) noexcept {
    using Ops = detail::SimdOps<VecT>;
    std::apply([&](const auto&... f) {
        (soa_load_field_simd<IR>(vregs, off, f), ...);
    }, ins.fields);
    std::size_t u = 0;
    ((vregs[IR.uniform_param_regs[u++]] = Ops::set1(static_cast<double>(uniforms))), ...);
}

template <CompiledIR IR, typename VecT, std::size_t NRegs, typename... OutFields>
[[gnu::always_inline]] inline void soa_store_stream_simd(
    const std::array<VecT, NRegs>& vregs, int off,
    const SoaBindings<OutFields...>& outs) noexcept {
    std::apply([&](const auto&... f) {
        (soa_store_field_simd<IR>(vregs, off, f), ...);
    }, outs.fields);
}
#endif

} // namespace detail

/// Generic SoA SIMD batch driver for `in_rec`/`out_rec` kernels.
/// Executes `Streams * kLanes` elements per iteration in `VecT` (8-wide `SimdF32` or 4-wide `SimdF64`),
/// interleaving `Streams` independent SIMD register banks per instruction to saturate CPU FMA/ALU ports
/// (e.g. `Streams = 2` hides FMA latency on tight recurrence loops), then drains remaining vectors and scalar tail.
template <typename VecT, std::size_t Streams = 1, CompiledIR IR, typename... InFields, typename... OutFields, typename... Uniforms>
requires (Streams >= 1 && sizeof...(Uniforms) == IR.uniform_param_count)
[[gnu::always_inline]] inline void run_soa(
    const Program<IR>&, int n,
    const SoaBindings<InFields...>& ins,
    const SoaBindings<OutFields...>& outs,
    Uniforms... uniforms) noexcept {
    if (n <= 0) return;
    int i = 0;
#if defined(__AVX2__) || defined(__wasm_simd128__) || (defined(__ARM_NEON) && defined(__aarch64__))
    if constexpr (requires { detail::SimdOps<VecT>::kLanes; }) {
    using Ops = detail::SimdOps<VecT>;
    constexpr int kLanes = static_cast<int>(Ops::kLanes);
    constexpr int kStride = static_cast<int>(Streams) * kLanes;
    constexpr std::size_t kHotRegs = IR.hot_reg_count > 0 ? IR.hot_reg_count : (IR.reg_count > 0 ? IR.reg_count : 1);
    constexpr std::size_t kHotEnd  = IR.has_fallback ? IR.fallback_pc : IR.inst_count;

    if constexpr (Streams > 1) {
        for (; i + kStride <= n; i += kStride) {
            std::array<std::array<VecT, kHotRegs>, Streams> vregs;
            for (std::size_t s = 0; s < Streams; ++s) {
                detail::soa_load_stream_simd<IR>(vregs[s], i + static_cast<int>(s) * kLanes, ins, uniforms...);
            }
            detail::run_straight_line_simd_multi<IR, 0, Streams>(vregs, std::make_index_sequence<kHotEnd>{});
            for (std::size_t s = 0; s < Streams; ++s) {
                detail::soa_store_stream_simd<IR>(vregs[s], i + static_cast<int>(s) * kLanes, outs);
            }
        }
    }

    for (; i + kLanes <= n; i += kLanes) {
        std::array<VecT, kHotRegs> vregs;
        detail::soa_load_stream_simd<IR>(vregs, i, ins, uniforms...);
        detail::run_straight_line_simd_range<IR, 0>(vregs, std::make_index_sequence<kHotEnd>{});
        detail::soa_store_stream_simd<IR>(vregs, i, outs);
    }
    }
#endif
    for (; i < n; ++i) {
        detail::run_soa_scalar_elem<IR>(i, ins, outs, uniforms...);
    }
}

} // namespace l01q

#if __has_include(<l01q/batch_indexed.h>)
#include <l01q/batch_indexed.h>
#define L01Q_HAS_BATCH_INDEXED 1
#else
#define L01Q_HAS_BATCH_INDEXED 0
#endif
