#pragma once
// L0 Native AVX2 Floating-Point SIMD Backend (SimdF32 8-wide / SimdF64 4-wide)
// Lowers straight-line L0 float IR directly onto hardware YMM registers with zero stack bounce.

#include <l0/ir.h>
#include <l0/quant.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace l0 {

#if defined(__AVX2__)

namespace detail {

struct SimdF32 { __m256 v; };
struct SimdF64 { __m256d v; };

template <typename VecT>
struct SimdOps;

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
    [[gnu::always_inline]] static SimdF32 cmp_lt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_le(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_gt(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
    [[gnu::always_inline]] static SimdF32 cmp_ge(SimdF32 a, SimdF32 b) noexcept { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
    [[gnu::always_inline]] static SimdF32 mask_or(SimdF32 a, SimdF32 b) noexcept { return {_mm256_or_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_and(SimdF32 a, SimdF32 b) noexcept { return {_mm256_and_ps(a.v, b.v)}; }
    [[gnu::always_inline]] static SimdF32 mask_not(SimdF32 a) noexcept { return {_mm256_andnot_ps(a.v, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))}; }
    [[gnu::always_inline]] static int movemask(SimdF32 a) noexcept { return _mm256_movemask_ps(a.v); }
    [[gnu::always_inline]] static SimdF32 select(SimdF32 m, SimdF32 a, SimdF32 b) noexcept { return {_mm256_blendv_ps(b.v, a.v, m.v)}; }
    [[gnu::always_inline]] static SimdF32 fexp(SimdF32 a) noexcept { return {l0::quant::fast_exp_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 flog(SimdF32 a) noexcept { return {l0::quant::fast_log_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fsqrt(SimdF32 a) noexcept { return {l0::quant::fast_sqrt_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fncdf(SimdF32 a) noexcept { return {l0::quant::fast_norm_cdf_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 fexpm1(SimdF32 a) noexcept { return {l0::quant::fast_expm1_v(a.v)}; }
    [[gnu::always_inline]] static SimdF32 frcp(SimdF32 a) noexcept { return {l0::quant::fast_rcp_v(a.v)}; }
};

#if L0_HAS_QUANT_F64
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
#endif

template <Inst I, std::size_t NRegs, typename VecT>
[[gnu::always_inline]] inline void exec_inst_simd(std::array<VecT, NRegs>& r) noexcept {
    using Ops = SimdOps<VecT>;
    if constexpr (I.op == Op::Nop || I.op == Op::Ret) {
        // nothing
    } else if constexpr (I.op == Op::LoadImm) {
        r[I.dst] = Ops::set1(std::bit_cast<double>(I.imm));
    } else if constexpr (I.op == Op::Mov) {
        r[I.dst] = r[I.src1];
    } else if constexpr (I.op == Op::Add) {
        r[I.dst] = Ops::add(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Sub) {
        r[I.dst] = Ops::sub(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Mul) {
        r[I.dst] = Ops::mul(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::FDiv) {
        r[I.dst] = Ops::div(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Neg) {
        r[I.dst] = Ops::neg(r[I.src1]);
    } else if constexpr (I.op == Op::Abs) {
        r[I.dst] = Ops::abs(r[I.src1]);
    } else if constexpr (I.op == Op::Min) {
        r[I.dst] = Ops::vmin(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Max) {
        r[I.dst] = Ops::vmax(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Lt) {
        r[I.dst] = Ops::cmp_lt(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Le) {
        r[I.dst] = Ops::cmp_le(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Gt) {
        r[I.dst] = Ops::cmp_gt(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Ge) {
        r[I.dst] = Ops::cmp_ge(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::BitOr) {
        r[I.dst] = Ops::mask_or(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::BitAnd) {
        r[I.dst] = Ops::mask_and(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::LogNot) {
        r[I.dst] = Ops::mask_not(r[I.src1]);
    } else if constexpr (I.op == Op::Select) {
        r[I.dst] = Ops::select(r[I.src1], r[I.src2], r[I.src3]);
    } else if constexpr (I.op == Op::FastExp) {
        r[I.dst] = Ops::fexp(r[I.src1]);
    } else if constexpr (I.op == Op::FastLog) {
        r[I.dst] = Ops::flog(r[I.src1]);
    } else if constexpr (I.op == Op::FastSqrt) {
        r[I.dst] = Ops::fsqrt(r[I.src1]);
    } else if constexpr (I.op == Op::FastNormCdf) {
        r[I.dst] = Ops::fncdf(r[I.src1]);
    } else if constexpr (I.op == Op::FastExpm1) {
        r[I.dst] = Ops::fexpm1(r[I.src1]);
    } else if constexpr (I.op == Op::FastRcp) {
        r[I.dst] = Ops::frcp(r[I.src1]);
    }
}

template <CompiledIR IR, std::size_t StartPC, std::size_t NRegs, typename VecT, std::size_t... Offs>
[[gnu::always_inline]] inline void run_straight_line_simd_range(
    std::array<VecT, NRegs>& regs, std::index_sequence<Offs...>) noexcept {
    (exec_inst_simd<IR.insts[StartPC + Offs]>(regs), ...);
}

template <CompiledIR IR, std::size_t NRegs, typename VecT, std::size_t... PCs>
[[gnu::always_inline]] inline void run_straight_line_simd_seq(
    std::array<VecT, NRegs>& regs, std::index_sequence<PCs...>) noexcept {
    (exec_inst_simd<IR.insts[PCs]>(regs), ...);
}

} // namespace detail

using detail::SimdF32;
using detail::SimdF64;

#endif

} // namespace l0
