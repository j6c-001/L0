#pragma once
// L01Q Native AVX2 Floating-Point SIMD Backend (SimdF32 8-wide / SimdF64 4-wide)
// Lowers straight-line L01Q float IR directly onto hardware YMM registers with zero stack bounce.

#include <l01q/ir.h>
#include <l01q/quant.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace l01q {

#if defined(__AVX2__) || defined(__wasm_simd128__) || (defined(__ARM_NEON) && defined(__aarch64__))

namespace detail {

#if defined(__AVX2__)
struct SimdF32 { __m256 v; };
struct SimdF64 { __m256d v; };
#elif defined(__wasm_simd128__)
struct SimdF32 { v128_t v; };
struct SimdF64 {};
#else
struct SimdF32 { float32x4_t v; };
struct SimdF64 {};
#endif

template <typename VecT>
struct SimdOps;

} // namespace detail
} // namespace l01q

#if __has_include(<l01q/exec_simd_f32.h>)
#include <l01q/exec_simd_f32.h>
#endif

namespace l01q {
namespace detail {

template <Inst I, std::size_t NRegs, typename VecT>
[[gnu::always_inline]] inline void exec_inst_simd(std::array<VecT, NRegs>& r) noexcept {
    using Ops = SimdOps<VecT>;
    if constexpr (I.op == Op::Nop || I.op == Op::Ret) {
        // nothing
    } else if constexpr (I.op == Op::LoadImm) {
        if constexpr (is_float_type(I.type)) {
            constexpr double kImm = std::bit_cast<double>(I.imm);
            r[I.dst] = Ops::set1(kImm);
        } else {
            constexpr uint64_t kImm = I.imm;
            r[I.dst] = Ops::set1_i(kImm);
        }
    } else if constexpr (I.op == Op::Mov) {
        r[I.dst] = r[I.src1];
    } else if constexpr (I.op == Op::Add) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::add(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::add_i(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Sub) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::sub(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::sub_i(r[I.src1], r[I.src2]);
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
    } else if constexpr (I.op == Op::Eq) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::cmp_eq(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::cmp_eq_i(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Ne) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::cmp_ne(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::cmp_ne_i(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Lt) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::cmp_lt(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::cmp_lt_i(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Le) {
        r[I.dst] = Ops::cmp_le(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Gt) {
        if constexpr (is_float_type(I.type)) r[I.dst] = Ops::cmp_gt(r[I.src1], r[I.src2]);
        else r[I.dst] = Ops::cmp_gt_i(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Ge) {
        r[I.dst] = Ops::cmp_ge(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Nlt) {
        r[I.dst] = Ops::cmp_nlt(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Nle) {
        r[I.dst] = Ops::cmp_nle(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Ngt) {
        r[I.dst] = Ops::cmp_ngt(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::Nge) {
        r[I.dst] = Ops::cmp_nge(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::OutPosRange) {
        r[I.dst] = Ops::template out_pos_range<I.imm>(r[I.src1]);
    } else if constexpr (I.op == Op::OutExpRange) {
        r[I.dst] = Ops::template out_exp_range<I.src2, I.imm>(r[I.src1]);
    } else if constexpr (I.op == Op::BitOr) {
        r[I.dst] = Ops::mask_or(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::BitAnd) {
        r[I.dst] = Ops::mask_and(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::BitXor) {
        r[I.dst] = Ops::mask_xor(r[I.src1], r[I.src2]);
    } else if constexpr (I.op == Op::AndNot) {
        r[I.dst] = Ops::andnot(r[I.src1], r[I.src2]);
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
    } else if constexpr (I.op == Op::FastSin) {
        r[I.dst] = Ops::fsin(r[I.src1]);
    } else if constexpr (I.op == Op::FastCos) {
        r[I.dst] = Ops::fcos(r[I.src1]);
    } else if constexpr (I.op == Op::FastAcos) {
        r[I.dst] = Ops::facos(r[I.src1]);
    } else if constexpr (I.op == Op::FastAtan2) {
        r[I.dst] = Ops::fatan2(r[I.src1], r[I.src2]);
#if L01Q_HAS_QUANT_F64_EXTRA || L01Q_HAS_QUANT_F32
    } else if constexpr (I.op == Op::FastNormCdf) {
        r[I.dst] = Ops::fncdf(r[I.src1]);
    } else if constexpr (I.op == Op::FastExpm1) {
        r[I.dst] = Ops::fexpm1(r[I.src1]);
#endif
    } else if constexpr (I.op == Op::FastRcp) {
        r[I.dst] = Ops::frcp(r[I.src1]);
    } else if constexpr (I.op == Op::FastRsqrt) {
        r[I.dst] = Ops::frsqrt(r[I.src1]);
    } else if constexpr (I.op == Op::FastQroot) {
        r[I.dst] = Ops::fqroot(r[I.src1]);
    } else if constexpr (I.op == Op::FastExpSmall) {
        r[I.dst] = Ops::fexp_small(r[I.src1]);
    } else if constexpr (I.op == Op::FastExpNegSmall) {
        r[I.dst] = Ops::fexp_neg_small(r[I.src1]);
    } else if constexpr (I.op == Op::Floor) {
        r[I.dst] = Ops::ffloor(r[I.src1]);
    } else if constexpr (I.op == Op::Ceil) {
        r[I.dst] = Ops::fceil(r[I.src1]);
    } else if constexpr (I.op == Op::Round) {
        r[I.dst] = Ops::fround(r[I.src1]);
    } else if constexpr (I.op == Op::Trunc) {
        r[I.dst] = Ops::ftrunc(r[I.src1]);
    } else if constexpr (I.op == Op::BitExtract) {
        r[I.dst] = Ops::template bit_extract<I.src2, I.src3>(r[I.src1]);
    } else if constexpr (I.op == Op::ToF64) {
        r[I.dst] = Ops::u_to_f(r[I.src1]);
    } else if constexpr (I.op == Op::ToU64) {
        r[I.dst] = Ops::f_to_u(r[I.src1]);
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

#else

struct SimdF32 {};
struct SimdF64 {};

#endif

} // namespace l01q
