#pragma once
// Optional L01Q Runtime Compiler & IR Interpreter
// Uses the exact same constexpr frontend as consteval l01q::compile<"...">(),
// with zero impact on consteval Program<IR> performance or binary size.

#include <l01q/batch.h>
#include <l01q/compiler.h>
#include <l01q/debug.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <span>
#include <string>
#include <string_view>

namespace l01q {

struct CompileError {
    std::string message;
    uint32_t line = 0;
    uint32_t col = 0;
};

struct RuntimeResult {
    ValueType ret_type = ValueType::U64;
    uint8_t ret_count = 1;
    std::array<uint64_t, 8> vals{};
    bool aborted_step_limit = false;

    [[nodiscard]] uint64_t as_u64() const noexcept { return vals[0]; }
    [[nodiscard]] int64_t  as_i64() const noexcept { return static_cast<int64_t>(vals[0]); }
    [[nodiscard]] double   as_f64(std::size_t idx = 0) const noexcept {
        return std::bit_cast<double>(vals[idx]);
    }
};

struct RuntimeProgram {
    CompiledIR ir{};

    [[nodiscard]] std::string_view name() const noexcept { return ir.fn_name.view(); }
    [[nodiscard]] std::size_t param_count() const noexcept { return ir.param_count; }
    [[nodiscard]] AuditReport audit() const noexcept { return l01q::audit(ir); }
    void dump_ir(std::ostream& os = std::cout) const { l01q::dump_ir(ir, os); }
    std::string emit_cpp(std::ostream* os = nullptr) const { return l01q::emit_cpp(ir, os); }

    /// Execute the compiled IR with the runtime interpreter.
    /// Each element in `args` is bit-packed (u64/i64 raw bits, or std::bit_cast<uint64_t>(double) for f64).
    [[nodiscard]] RuntimeResult eval(
        std::span<const uint64_t> args,
        std::ostream* trace_os = nullptr,
        std::size_t max_steps = 1'000'000) const {
        std::array<uint64_t, kMaxRegs> r{};
        const std::size_t n_copy = args.size() < ir.param_count ? args.size() : ir.param_count;
        for (std::size_t i = 0; i < n_copy; ++i) {
            r[i] = args[i];
        }

        auto f64 = [&](uint16_t idx) noexcept { return std::bit_cast<double>(r[idx]); };
        auto setf = [&](uint16_t idx, double v) noexcept { r[idx] = std::bit_cast<uint64_t>(v); };

        auto print_trace = [&](std::size_t pc, const Inst& ins) {
            if (!trace_os) return;
            detail::print_inst(*trace_os, pc, ins);
            if (ins.op != Op::Nop && ins.op != Op::Ret &&
                ins.op != Op::Jump && ins.op != Op::JumpIfZero) {
                if (is_float_type(ins.type) || ins.op == Op::ToF64 || ins.op == Op::FDiv ||
                    ins.op == Op::FastExp || ins.op == Op::FastLog || ins.op == Op::FastSqrt ||
                    ins.op == Op::Floor || ins.op == Op::Ceil || ins.op == Op::Round || ins.op == Op::Trunc ||
                    ins.op == Op::FastErfc || ins.op == Op::FastSin || ins.op == Op::FastCos ||
                    ins.op == Op::FastAcos || ins.op == Op::FastAtan2 ||
                    ins.op == Op::FastNormCdf || ins.op == Op::FastExpm1 || ins.op == Op::FastRcp ||
                    ins.op == Op::FastRsqrt || ins.op == Op::FastQroot ||
                    ins.op == Op::FastExpSmall || ins.op == Op::FastExpNegSmall) {
                    *trace_os << "  => r" << ins.dst << " = " << std::setprecision(12) << f64(ins.dst);
                } else if (is_signed_type(ins.type)) {
                    *trace_os << "  => r" << ins.dst << " = " << static_cast<int64_t>(r[ins.dst]);
                } else {
                    *trace_os << "  => r" << ins.dst << " = " << r[ins.dst]
                              << " (0x" << std::hex << r[ins.dst] << std::dec << ")";
                }
            }
            *trace_os << '\n';
        };

        uint16_t active_ret_reg = ir.ret_reg;

        auto exec_one = [&](std::size_t& pc, bool in_fb) -> bool {
            const std::size_t cur_pc = pc++;
            const Inst& ins = ir.insts[cur_pc];
            switch (ins.op) {
                case Op::Nop: break;
                case Op::Ret:
                    if (ir.ret_count == 1 && !(in_fb && ins.src1 == 0 && ins.dst == 0)) {
                        active_ret_reg = ins.src1;
                    }
                    print_trace(cur_pc, ins);
                    if (!in_fb && ir.has_fallback && (ir.has_guard || ir.has_pre_guard || ir.has_batch_guard)) {
                        return false; // defer until guard check
                    }
                    return true;
                case Op::LoadImm: r[ins.dst] = ins.imm; break;
                case Op::Mov:     r[ins.dst] = r[ins.src1]; break;
                case Op::Add:
                    if (is_float_type(ins.type)) setf(ins.dst, f64(ins.src1) + f64(ins.src2));
                    else r[ins.dst] = r[ins.src1] + r[ins.src2];
                    break;
                case Op::Sub:
                    if (is_float_type(ins.type)) setf(ins.dst, f64(ins.src1) - f64(ins.src2));
                    else r[ins.dst] = r[ins.src1] - r[ins.src2];
                    break;
                case Op::Mul:
                    if (is_float_type(ins.type)) setf(ins.dst, f64(ins.src1) * f64(ins.src2));
                    else r[ins.dst] = r[ins.src1] * r[ins.src2];
                    break;
                case Op::FDiv:
                    setf(ins.dst, f64(ins.src1) / f64(ins.src2));
                    break;
#if L01Q_HAS_MAGIC_DIV
                case Op::MagicDivU64: r[ins.dst] = ins.magic.div(r[ins.src1]); break;
                case Op::MagicModU64: r[ins.dst] = ins.magic.mod(r[ins.src1]); break;
#endif
                case Op::ShrImm:  r[ins.dst] = r[ins.src1] >> ins.imm; break;
                case Op::AndImm:  r[ins.dst] = r[ins.src1] & ins.imm; break;
                case Op::BitAnd:  r[ins.dst] = r[ins.src1] & r[ins.src2]; break;
                case Op::BitOr:   r[ins.dst] = r[ins.src1] | r[ins.src2]; break;
                case Op::BitXor:  r[ins.dst] = r[ins.src1] ^ r[ins.src2]; break;
                case Op::AndNot:  r[ins.dst] = (r[ins.src1] != 0) ? 0ULL : r[ins.src2]; break;
                case Op::Shl:     r[ins.dst] = r[ins.src1] << (r[ins.src2] & 63ULL); break;
                case Op::Shr:
                    if (is_signed_type(ins.type))
                        r[ins.dst] = static_cast<uint64_t>(static_cast<int64_t>(r[ins.src1]) >> (r[ins.src2] & 63ULL));
                    else
                        r[ins.dst] = r[ins.src1] >> (r[ins.src2] & 63ULL);
                    break;
                case Op::Neg:
                    if (is_float_type(ins.type)) setf(ins.dst, -f64(ins.src1));
                    else r[ins.dst] = static_cast<uint64_t>(-static_cast<int64_t>(r[ins.src1]));
                    break;
                case Op::BitNot: r[ins.dst] = ~r[ins.src1]; break;
                case Op::LogNot: r[ins.dst] = (r[ins.src1] == 0) ? 1ULL : 0ULL; break;
                case Op::Eq:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) == f64(ins.src2)) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] == r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Ne:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) != f64(ins.src2)) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] != r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Lt:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) < f64(ins.src2)) ? 1ULL : 0ULL;
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) < static_cast<int64_t>(r[ins.src2])) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] < r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Le:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) <= f64(ins.src2)) ? 1ULL : 0ULL;
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) <= static_cast<int64_t>(r[ins.src2])) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] <= r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Gt:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) > f64(ins.src2)) ? 1ULL : 0ULL;
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) > static_cast<int64_t>(r[ins.src2])) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] > r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Ge:
                    if (is_float_type(ins.type)) r[ins.dst] = (f64(ins.src1) >= f64(ins.src2)) ? 1ULL : 0ULL;
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) >= static_cast<int64_t>(r[ins.src2])) ? 1ULL : 0ULL;
                    else r[ins.dst] = (r[ins.src1] >= r[ins.src2]) ? 1ULL : 0ULL;
                    break;
                case Op::Nlt: r[ins.dst] = !(f64(ins.src1) < f64(ins.src2)) ? 1ULL : 0ULL; break;
                case Op::Nle: r[ins.dst] = !(f64(ins.src1) <= f64(ins.src2)) ? 1ULL : 0ULL; break;
                case Op::Ngt: r[ins.dst] = !(f64(ins.src1) > f64(ins.src2)) ? 1ULL : 0ULL; break;
                case Op::Nge: r[ins.dst] = !(f64(ins.src1) >= f64(ins.src2)) ? 1ULL : 0ULL; break;
                case Op::OutPosRange: r[ins.dst] = (r[ins.src1] > ins.imm) ? 1ULL : 0ULL; break;
                case Op::OutExpRange: {
                    const uint64_t lo_b = static_cast<uint64_t>(ins.src2) << 52;
                    r[ins.dst] = ((r[ins.src1] - lo_b) > ins.imm) ? 1ULL : 0ULL;
                    break;
                }
                case Op::Select: r[ins.dst] = (r[ins.src1] != 0) ? r[ins.src2] : r[ins.src3]; break;
                case Op::Min:
                    if (is_float_type(ins.type)) setf(ins.dst, f64(ins.src1) < f64(ins.src2) ? f64(ins.src1) : f64(ins.src2));
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) < static_cast<int64_t>(r[ins.src2])) ? r[ins.src1] : r[ins.src2];
                    else r[ins.dst] = (r[ins.src1] < r[ins.src2]) ? r[ins.src1] : r[ins.src2];
                    break;
                case Op::Max:
                    if (is_float_type(ins.type)) setf(ins.dst, f64(ins.src1) > f64(ins.src2) ? f64(ins.src1) : f64(ins.src2));
                    else if (is_signed_type(ins.type)) r[ins.dst] = (static_cast<int64_t>(r[ins.src1]) > static_cast<int64_t>(r[ins.src2])) ? r[ins.src1] : r[ins.src2];
                    else r[ins.dst] = (r[ins.src1] > r[ins.src2]) ? r[ins.src1] : r[ins.src2];
                    break;
                case Op::Abs:
                    if (is_float_type(ins.type)) r[ins.dst] = r[ins.src1] & 0x7FFFFFFFFFFFFFFFULL;
                    else {
                        const int64_t s = static_cast<int64_t>(r[ins.src1]);
                        r[ins.dst] = static_cast<uint64_t>(s < 0 ? -s : s);
                    }
                    break;
                case Op::FastExp:
                case Op::FastExpSmall:    setf(ins.dst, l01q::quant::fast_exp(f64(ins.src1))); break;
                case Op::FastExpNegSmall: setf(ins.dst, l01q::quant::fast_exp(-f64(ins.src1))); break;
                case Op::FastLog:         setf(ins.dst, l01q::quant::fast_log(f64(ins.src1))); break;
                case Op::FastSqrt:        setf(ins.dst, l01q::quant::fast_sqrt(f64(ins.src1))); break;
                case Op::Floor:           setf(ins.dst, std::floor(f64(ins.src1))); break;
                case Op::Ceil:            setf(ins.dst, std::ceil(f64(ins.src1))); break;
                case Op::Round:           setf(ins.dst, std::nearbyint(f64(ins.src1))); break;
                case Op::Trunc:           setf(ins.dst, std::trunc(f64(ins.src1))); break;
                case Op::Clz:             r[ins.dst] = static_cast<uint64_t>(std::countl_zero(r[ins.src1])); break;
                case Op::Ctz:             r[ins.dst] = static_cast<uint64_t>(std::countr_zero(r[ins.src1])); break;
                case Op::Popcnt:          r[ins.dst] = static_cast<uint64_t>(std::popcount(r[ins.src1])); break;
                case Op::Rotl:            r[ins.dst] = std::rotl(r[ins.src1], static_cast<int>(r[ins.src2] & 63U)); break;
                case Op::Rotr:            r[ins.dst] = std::rotr(r[ins.src1], static_cast<int>(r[ins.src2] & 63U)); break;
                case Op::Bswap:           r[ins.dst] = std::byteswap(r[ins.src1]); break;
                case Op::MulHi: {
                    __extension__ using u128 = unsigned __int128;
                    r[ins.dst] = static_cast<uint64_t>((static_cast<u128>(r[ins.src1]) * static_cast<u128>(r[ins.src2])) >> 64);
                    break;
                }
                case Op::FastErfc:        setf(ins.dst, l01q::quant::fast_erfc(f64(ins.src1))); break;
                case Op::FastSin: {
#if L01Q_HAS_QUANT_EXTRA
                    double s = 0.0, c = 0.0;
                    l01q::quant::fast_sin_cos(f64(ins.src1), s, c);
                    setf(ins.dst, s);
#else
                    setf(ins.dst, std::sin(f64(ins.src1)));
#endif
                    break;
                }
                case Op::FastCos: {
#if L01Q_HAS_QUANT_EXTRA
                    double s = 0.0, c = 0.0;
                    l01q::quant::fast_sin_cos(f64(ins.src1), s, c);
                    setf(ins.dst, c);
#else
                    setf(ins.dst, std::cos(f64(ins.src1)));
#endif
                    break;
                }
                case Op::FastAcos:  setf(ins.dst, l01q::quant::fast_acos(f64(ins.src1))); break;
                case Op::FastAtan2: setf(ins.dst, l01q::quant::fast_atan2(f64(ins.src1), f64(ins.src2))); break;
                case Op::FastNormCdf:
#if L01Q_HAS_QUANT_EXTRA
                    setf(ins.dst, l01q::quant::fast_norm_cdf(f64(ins.src1)));
#else
                    setf(ins.dst, 0.5 * std::erfc(-f64(ins.src1) * 0.70710678118654752440));
#endif
                    break;
                case Op::FastExpm1:
#if L01Q_HAS_QUANT_EXTRA
                    setf(ins.dst, l01q::quant::fast_expm1(f64(ins.src1)));
#else
                    setf(ins.dst, std::expm1(f64(ins.src1)));
#endif
                    break;
                case Op::FastRcp:   setf(ins.dst, 1.0 / f64(ins.src1)); break;
                case Op::FastRsqrt: setf(ins.dst, 1.0 / l01q::quant::fast_sqrt(f64(ins.src1))); break;
                case Op::FastQroot: setf(ins.dst, l01q::quant::fast_sqrt(l01q::quant::fast_sqrt(f64(ins.src1)))); break;
                case Op::ToF64:     setf(ins.dst, static_cast<double>(r[ins.src1])); break;
                case Op::ToU64:     r[ins.dst] = static_cast<uint64_t>(f64(ins.src1)); break;
                case Op::BitExtract: {
                    const uint64_t mask = (ins.src3 >= 64) ? ~0ULL : ((1ULL << ins.src3) - 1ULL);
                    r[ins.dst] = (r[ins.src1] >> ins.src2) & mask;
                    break;
                }
                case Op::BitInsert: {
                    const uint64_t mask = (ins.src3 >= 64) ? ~0ULL : ((1ULL << ins.src3) - 1ULL);
                    r[ins.dst] = (r[ins.dst] & ~(mask << ins.src2)) | ((r[ins.src1] & mask) << ins.src2);
                    break;
                }
                case Op::Jump:
                    print_trace(cur_pc, ins);
                    pc = static_cast<std::size_t>(ins.imm);
                    return false;
                case Op::JumpIfZero:
                    print_trace(cur_pc, ins);
                    if (r[ins.src1] == 0) pc = static_cast<std::size_t>(ins.imm);
                    return false;
                default:
                    break;
            }
            print_trace(cur_pc, ins);
            return false;
        };

        const std::size_t hot_end = ir.has_fallback ? ir.fallback_pc : ir.inst_count;
        std::size_t steps = 0;
        bool aborted = false;

        for (std::size_t pc = 0; pc < hot_end; ) {
            if (++steps > max_steps) { aborted = true; break; }
            if (exec_one(pc, false)) break;
        }

        if (!aborted && ir.has_fallback) {
            const bool has_any_guard = ir.has_batch_guard || ir.has_pre_guard || ir.has_guard;
            const bool run_fb = !has_any_guard ||
                (ir.has_batch_guard && r[ir.batch_guard_reg] != 0) ||
                (ir.has_pre_guard && r[ir.pre_guard_reg] != 0) ||
                (ir.has_guard && r[ir.guard_reg] != 0);
            if (run_fb) {
                if (trace_os) *trace_os << "  --- entering fallback (pc=" << ir.fallback_pc << ") ---\n";
                for (std::size_t pc = ir.fallback_pc; pc < ir.inst_count; ) {
                    if (++steps > max_steps) { aborted = true; break; }
                    if (exec_one(pc, true)) break;
                }
            }
        }

        RuntimeResult res{};
        res.ret_type = ir.ret_type;
        res.ret_count = ir.ret_count;
        res.vals[0] = r[active_ret_reg];
        for (uint8_t ri = 1; ri < ir.ret_count && ri < 8; ++ri) {
            res.vals[ri] = r[ir.ret_regs[ri]];
        }
        res.aborted_step_limit = aborted;
        return res;
    }

#if defined(__AVX2__) && L01Q_HAS_BATCH_F64
    /// Evaluate a straight-line f64 RuntimeProgram across 4 AVX2 lanes simultaneously.
    /// Ideal for live hot-reloadable per-pixel / per-particle kernels without a runtime C++ compiler.
    inline void eval_simd_f64(
        std::span<const detail::SimdF64> args,
        std::array<detail::SimdF64, 8>& out) const noexcept {
        using Vec = detail::SimdF64;
        using Ops = detail::SimdOps<Vec>;
        std::array<Vec, kMaxRegs> r{};
        const std::size_t n_copy = args.size() < ir.param_count ? args.size() : ir.param_count;
        for (std::size_t i = 0; i < n_copy; ++i) r[i] = args[i];

        uint16_t active_ret_reg = ir.ret_reg;
        const std::size_t hot_end = ir.has_fallback ? ir.fallback_pc : ir.inst_count;
        for (std::size_t pc = 0; pc < hot_end; ++pc) {
            const Inst& ins = ir.insts[pc];
            switch (ins.op) {
                case Op::Nop: break;
                case Op::Ret:
                    if (ir.ret_count == 1) active_ret_reg = ins.src1;
                    pc = hot_end;
                    break;
                case Op::LoadImm:
                    r[ins.dst] = is_float_type(ins.type) ? Ops::set1(std::bit_cast<double>(ins.imm))
                                                         : Ops::set1_i(ins.imm);
                    break;
                case Op::Mov:    r[ins.dst] = r[ins.src1]; break;
                case Op::Add:    r[ins.dst] = is_float_type(ins.type) ? Ops::add(r[ins.src1], r[ins.src2])
                                                                      : Ops::add_i(r[ins.src1], r[ins.src2]); break;
                case Op::Sub:    r[ins.dst] = is_float_type(ins.type) ? Ops::sub(r[ins.src1], r[ins.src2])
                                                                      : Ops::sub_i(r[ins.src1], r[ins.src2]); break;
                case Op::Mul:    r[ins.dst] = Ops::mul(r[ins.src1], r[ins.src2]); break;
                case Op::FDiv:   r[ins.dst] = Ops::div(r[ins.src1], r[ins.src2]); break;
                case Op::Neg:    r[ins.dst] = Ops::neg(r[ins.src1]); break;
                case Op::Abs:    r[ins.dst] = Ops::abs(r[ins.src1]); break;
                case Op::Min:    r[ins.dst] = Ops::vmin(r[ins.src1], r[ins.src2]); break;
                case Op::Max:    r[ins.dst] = Ops::vmax(r[ins.src1], r[ins.src2]); break;
                case Op::Eq:     r[ins.dst] = Ops::cmp_eq(r[ins.src1], r[ins.src2]); break;
                case Op::Ne:     r[ins.dst] = Ops::cmp_ne(r[ins.src1], r[ins.src2]); break;
                case Op::Lt:     r[ins.dst] = Ops::cmp_lt(r[ins.src1], r[ins.src2]); break;
                case Op::Le:     r[ins.dst] = Ops::cmp_le(r[ins.src1], r[ins.src2]); break;
                case Op::Gt:     r[ins.dst] = Ops::cmp_gt(r[ins.src1], r[ins.src2]); break;
                case Op::Ge:     r[ins.dst] = Ops::cmp_ge(r[ins.src1], r[ins.src2]); break;
                case Op::Nlt:    r[ins.dst] = Ops::cmp_nlt(r[ins.src1], r[ins.src2]); break;
                case Op::Nle:    r[ins.dst] = Ops::cmp_nle(r[ins.src1], r[ins.src2]); break;
                case Op::Ngt:    r[ins.dst] = Ops::cmp_ngt(r[ins.src1], r[ins.src2]); break;
                case Op::Nge:    r[ins.dst] = Ops::cmp_nge(r[ins.src1], r[ins.src2]); break;
                case Op::BitOr:  r[ins.dst] = Ops::mask_or(r[ins.src1], r[ins.src2]); break;
                case Op::BitAnd: r[ins.dst] = Ops::mask_and(r[ins.src1], r[ins.src2]); break;
                case Op::BitXor: r[ins.dst] = Ops::mask_xor(r[ins.src1], r[ins.src2]); break;
                case Op::AndNot: r[ins.dst] = Ops::andnot(r[ins.src1], r[ins.src2]); break;
                case Op::LogNot: r[ins.dst] = Ops::mask_not(r[ins.src1]); break;
                case Op::Select: r[ins.dst] = Ops::select(r[ins.src1], r[ins.src2], r[ins.src3]); break;
                case Op::FastExp:
                case Op::FastExpSmall:    r[ins.dst] = Ops::fexp(r[ins.src1]); break;
                case Op::FastExpNegSmall: r[ins.dst] = Ops::fexp(Ops::neg(r[ins.src1])); break;
                case Op::FastLog:         r[ins.dst] = Ops::flog(r[ins.src1]); break;
                case Op::FastSqrt:        r[ins.dst] = Ops::fsqrt(r[ins.src1]); break;
                case Op::FastSin:         r[ins.dst] = Ops::fsin(r[ins.src1]); break;
                case Op::FastCos:         r[ins.dst] = Ops::fcos(r[ins.src1]); break;
                case Op::FastAcos:        r[ins.dst] = Ops::facos(r[ins.src1]); break;
                case Op::FastAtan2:       r[ins.dst] = Ops::fatan2(r[ins.src1], r[ins.src2]); break;
                case Op::FastRcp:         r[ins.dst] = Ops::div(Ops::set1(1.0), r[ins.src1]); break;
                case Op::FastRsqrt:       r[ins.dst] = Ops::div(Ops::set1(1.0), Ops::fsqrt(r[ins.src1])); break;
                case Op::FastQroot:       r[ins.dst] = Ops::fsqrt(Ops::fsqrt(r[ins.src1])); break;
                case Op::Floor:           r[ins.dst] = Ops::ffloor(r[ins.src1]); break;
                case Op::Ceil:            r[ins.dst] = Ops::fceil(r[ins.src1]); break;
                case Op::Round:           r[ins.dst] = Ops::fround(r[ins.src1]); break;
                case Op::Trunc:           r[ins.dst] = Ops::ftrunc(r[ins.src1]); break;
                default: break;
            }
        }
        out[0] = r[active_ret_reg];
        for (uint8_t ri = 1; ri < ir.ret_count && ri < 8; ++ri) {
            out[ri] = r[ir.ret_regs[ri]];
        }
    }
#endif
};

/// Compile L01Q source code at runtime using the exact same frontend as consteval l01q::compile.
[[nodiscard]] inline std::expected<RuntimeProgram, CompileError> compile_runtime(std::string_view src) {
    detail::Compiler c{src};
    try {
        CompiledIR ir = c.compile_program();
        return RuntimeProgram{ir};
    } catch (const char* msg) {
        return std::unexpected(CompileError{msg ? msg : "unknown error", c.cur.line, c.cur.col});
    }
}

} // namespace l01q
