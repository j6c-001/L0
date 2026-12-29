#pragma once

#include <l0/compiler.h>
#include <l0/ir.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <string>

namespace l0 {

[[nodiscard]] constexpr const char* type_name(ValueType t) noexcept {
    switch (t) {
        case ValueType::U64:       return "u64";
        case ValueType::I64:       return "i64";
        case ValueType::U32:       return "u32";
        case ValueType::I32:       return "i32";
        case ValueType::Bool:      return "bool";
        case ValueType::F64:       return "f64";
        case ValueType::BitField:  return "bitfield";
        case ValueType::SpscRx:    return "spsc_rx";
        case ValueType::SpscTx:    return "spsc_tx";
        case ValueType::SeqLockRx: return "seqlock_rx";
        case ValueType::SeqLockTx: return "seqlock_tx";
        case ValueType::Map:       return "map";
        case ValueType::InRec:     return "in_rec";
        case ValueType::OutRec:    return "out_rec";
        case ValueType::Lut2D:     return "lut2d";
    }
    return "?";
}

[[nodiscard]] constexpr const char* op_name(Op op) noexcept {
    switch (op) {
        case Op::Nop:          return "NOP";
        case Op::LoadImm:      return "IMM";
        case Op::Mov:          return "MOV";
        case Op::Add:          return "ADD";
        case Op::Sub:          return "SUB";
        case Op::Mul:          return "MUL";
        case Op::MagicDivU64:  return "MAGIC_DIV";
        case Op::MagicModU64:  return "MAGIC_MOD";
        case Op::ShrImm:       return "SHR_IMM";
        case Op::AndImm:       return "AND_IMM";
        case Op::BitAnd:       return "AND";
        case Op::BitOr:        return "OR";
        case Op::BitXor:       return "XOR";
        case Op::AndNot:       return "ANDNOT";
        case Op::Shl:          return "SHL";
        case Op::Shr:          return "SHR";
        case Op::Neg:          return "NEG";
        case Op::BitNot:       return "NOT";
        case Op::LogNot:       return "LNOT";
        case Op::Eq:           return "EQ";
        case Op::Ne:           return "NE";
        case Op::Lt:           return "LT";
        case Op::Le:           return "LE";
        case Op::Gt:           return "GT";
        case Op::Ge:           return "GE";
        case Op::Nlt:          return "NLT";
        case Op::Nle:          return "NLE";
        case Op::Ngt:          return "NGT";
        case Op::Nge:          return "NGE";
        case Op::OutPosRange:  return "OUT_POS_RNG";
        case Op::OutExpRange:  return "OUT_EXP_RNG";
        case Op::Select:       return "SELECT";
        case Op::Min:          return "MIN";
        case Op::Max:          return "MAX";
        case Op::Abs:          return "ABS";
        case Op::FDiv:         return "FDIV";
        case Op::FastExp:      return "FAST_EXP";
        case Op::FastLog:      return "FAST_LOG";
        case Op::FastSqrt:     return "FAST_SQRT";
        case Op::FastErfc:     return "FAST_ERFC";
        case Op::FastSin:      return "FAST_SIN";
        case Op::FastCos:      return "FAST_COS";
        case Op::FastNormCdf:  return "FAST_NCDF";
        case Op::FastExpm1:    return "FAST_EXPM1";
        case Op::FastRcp:      return "FAST_RCP";
        case Op::FastRsqrt:    return "FAST_RSQRT";
        case Op::FastQroot:    return "FAST_QROOT";
        case Op::FastExpSmall:    return "FAST_EXP_SM";
        case Op::FastExpNegSmall: return "FAST_EXP_NSM";
        case Op::Lut2DEval:       return "LUT2D_EVAL";
        case Op::ToF64:        return "TO_F64";
        case Op::ToU64:        return "TO_U64";
        case Op::BitExtract:   return "BEXTR";
        case Op::BitInsert:    return "BINS";
        case Op::SpscTryPop:   return "SPSC_POP";
        case Op::SpscStage:    return "SPSC_STAGE";
        case Op::SpscStageIf:  return "SPSC_STG_IF";
        case Op::SpscCommitRx: return "SPSC_CMT_RX";
        case Op::SpscCommitTx: return "SPSC_CMT_TX";
        case Op::SeqRead:      return "SEQ_READ";
        case Op::SeqWrite:     return "SEQ_WRITE";
        case Op::MapFind:      return "MAP_FIND";
        case Op::JumpIfZero:   return "JZ";
        case Op::Jump:         return "JMP";
        case Op::GbmMoments:   return "GBM_MOM";
        case Op::McGbm:        return "MC_GBM";
        case Op::Ret:          return "RET";
    }
    return "?";
}

/// A single time-travel snapshot capturing PC, source line/col, and the full register state.
struct TraceSnapshot {
    std::size_t pc = 0;
    uint16_t line = 0;
    uint16_t col = 0;
    Op op = Op::Nop;
    uint16_t dst = 0;
    std::array<uint64_t, kMaxRegs> regs{};
};

/// Time-travel trace recording for a compiled L0 program (fixed-size, zero heap allocation).
template <std::size_t MaxSteps>
class TraceHistory {
    std::array<TraceSnapshot, MaxSteps> snaps_{};
    std::size_t count_ = 0;
    std::size_t cursor_ = 0;

public:
    void push(const TraceSnapshot& s) noexcept {
        if (count_ < MaxSteps) {
            snaps_[count_++] = s;
            cursor_ = count_ - 1;
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t cursor() const noexcept { return cursor_; }

    [[nodiscard]] const TraceSnapshot& at(std::size_t step) const noexcept {
        return snaps_[step < count_ ? step : (count_ > 0 ? count_ - 1 : 0)];
    }

    [[nodiscard]] const TraceSnapshot& current() const noexcept { return at(cursor_); }

    /// Rewind time-travel cursor by `steps` instructions.
    const TraceSnapshot& rewind(std::size_t steps = 1) noexcept {
        cursor_ = (steps >= cursor_) ? 0 : (cursor_ - steps);
        return current();
    }

    /// Step forward time-travel cursor by `steps` instructions.
    const TraceSnapshot& forward(std::size_t steps = 1) noexcept {
        if (count_ == 0) return snaps_[0];
        cursor_ = (cursor_ + steps < count_) ? (cursor_ + steps) : (count_ - 1);
        return current();
    }

    /// Print registers that changed between step `from` and step `to`.
    void print_diff(std::size_t from, std::size_t to, std::size_t reg_count,
                    std::ostream& os = std::cout) const {
        const auto& a = at(from);
        const auto& b = at(to);
        os << "  [diff step " << from << " (L" << a.line << ":" << a.col << ") -> step "
           << to << " (L" << b.line << ":" << b.col << ")]:";
        bool any = false;
        for (std::size_t r = 0; r < reg_count; ++r) {
            if (a.regs[r] != b.regs[r]) {
                os << " r" << r << ":" << a.regs[r] << "->" << b.regs[r];
                any = true;
            }
        }
        if (!any) os << " (no register changes)";
        os << '\n';
    }
};

namespace detail {

inline void print_inst(std::ostream& os, std::size_t pc, const Inst& inst) {
    os << "  [" << std::setw(3) << pc << " | L" << inst.line << ":" << inst.col << "] "
       << std::left << std::setw(10) << op_name(inst.op) << std::right;

    switch (inst.op) {
        case Op::LoadImm:
            os << " r" << inst.dst << " = " << inst.imm
               << " (0x" << std::hex << inst.imm << std::dec << ")";
            break;
        case Op::Mov:
        case Op::Neg:
        case Op::BitNot:
        case Op::LogNot:
        case Op::Abs:
        case Op::FastExp:
        case Op::FastLog:
        case Op::FastSqrt:
        case Op::FastSin:
        case Op::FastCos:
        case Op::ToF64:
        case Op::ToU64:
            os << " r" << inst.dst << " = r" << inst.src1;
            break;
        case Op::ShrImm:
            os << " r" << inst.dst << " = r" << inst.src1 << " >> " << inst.imm
               << "  [pow2 div]";
            break;
        case Op::AndImm:
            os << " r" << inst.dst << " = r" << inst.src1 << " & " << inst.imm
               << "  [pow2 mod]";
            break;
        case Op::MagicDivU64:
        case Op::MagicModU64:
            os << " r" << inst.dst << " = r" << inst.src1
               << (inst.op == Op::MagicDivU64 ? " / " : " % ") << inst.imm
               << "  [magic=0x" << std::hex << inst.magic.multiplier << std::dec
               << ", shift=" << static_cast<unsigned>(inst.magic.shift)
               << ", add=" << (inst.magic.add_indicator ? "true" : "false") << "]";
            break;
        case Op::Select:
            os << " r" << inst.dst << " = (r" << inst.src1
               << " ? r" << inst.src2 << " : r" << inst.src3 << ")  [branchless]";
            break;
        case Op::BitExtract:
            os << " r" << inst.dst << " = bextr(r" << inst.src1
               << ", off=" << inst.src2 << ", w=" << inst.src3 << ")";
            break;
        case Op::BitInsert:
            os << " r" << inst.dst << " = bins(r" << inst.dst << ", r" << inst.src1
               << ", off=" << inst.src2 << ", w=" << inst.src3 << ")";
            break;
        case Op::SpscTryPop:
            os << " (r" << inst.dst << ", r" << inst.src2 << ") = arg" << inst.src1 << ".try_pop()";
            break;
        case Op::SpscStage:
            os << " arg" << inst.src1 << ".stage(r" << inst.src2 << ")";
            break;
        case Op::SpscStageIf:
            os << " arg" << inst.src1 << ".stage_if(r" << inst.src2 << ", r" << inst.src3 << ")  [branchless]";
            break;
        case Op::SpscCommitRx:
        case Op::SpscCommitTx:
            os << " arg" << inst.src1 << ".commit()";
            break;
        case Op::SeqRead:
            os << " r" << inst.dst << " = arg" << inst.src1 << ".read()";
            break;
        case Op::SeqWrite:
            os << " arg" << inst.src1 << ".write(r" << inst.src2 << ")";
            break;
        case Op::MapFind:
            os << " (r" << inst.dst << ", r" << inst.src3 << ") = arg" << inst.src1 << ".find(r" << inst.src2 << ")";
            break;
        case Op::Ret:
            os << " r" << inst.src1;
            break;
        case Op::Nop:
            break;
        default:
            os << " r" << inst.dst << " = r" << inst.src1 << ", r" << inst.src2;
            break;
    }
}

template <CompiledIR IR, std::size_t PC>
void trace_straight_line(std::array<uint64_t, kMaxRegs>& regs, std::ostream& os) {
    if constexpr (PC < IR.inst_count) {
        constexpr Inst inst = IR.insts[PC];
        exec_inst<inst>(regs);
        print_inst(os, PC, inst);
        if constexpr (inst.op != Op::Nop && inst.op != Op::Ret) {
            os << "   => r" << inst.dst << "=" << regs[inst.dst]
               << " (0x" << std::hex << regs[inst.dst] << std::dec << ")";
        }
        os << '\n';
        trace_straight_line<IR, PC + 1>(regs, os);
    }
}

template <CompiledIR IR, std::size_t PC, std::size_t MaxSteps>
void record_straight_line(std::array<uint64_t, kMaxRegs>& regs, TraceHistory<MaxSteps>& hist) {
    if constexpr (PC < IR.inst_count) {
        constexpr Inst inst = IR.insts[PC];
        exec_inst<inst>(regs);
        hist.push(TraceSnapshot{PC, inst.line, inst.col, inst.op, inst.dst, regs});
        record_straight_line<IR, PC + 1>(regs, hist);
    }
}

} // namespace detail

/// Dump the consteval-compiled L0 IR with line:col annotations and static audit stats.
template <CompiledIR IR>
void dump_ir(const Program<IR>& prog, std::ostream& os = std::cout) {
    constexpr auto rep = audit(prog);
    os << "=== L0 IR: fn " << IR.fn_name.view() << "(";
    for (std::size_t i = 0; i < IR.param_count; ++i) {
        if (i > 0) os << ", ";
        os << IR.param_names[i].view() << ": " << type_name(IR.param_types[i])
           << " [r" << i << "]";
    }
    os << ") -> " << type_name(IR.ret_type) << " ===\n";
    os << "  audit: regs=" << rep.regs
       << ", instrs=" << rep.instrs
       << ", branches=" << rep.branches
       << ", idivs=" << rep.idivs
       << ", magic_divs=" << rep.magic_divs
       << ", selects=" << rep.selects
       << ", const_folds=" << rep.const_folds
       << ", unrolled_iters=" << rep.unrolled_iters << '\n';

    for (std::size_t pc = 0; pc < IR.inst_count; ++pc) {
        detail::print_inst(os, pc, IR.insts[pc]);
        os << '\n';
    }
}

/// Step-by-step execution trace with line:col stepping (zero cost on normal calls).
template <CompiledIR IR, typename... Args>
requires (sizeof...(Args) == IR.param_count)
uint64_t trace(const Program<IR>&, std::ostream& os, Args... args) {
    std::array<uint64_t, kMaxRegs> regs{};
    std::size_t idx = 0;
    ((regs[idx++] = static_cast<uint64_t>(args)), ...);

    os << "=== L0 Trace: " << IR.fn_name.view() << "(";
    for (std::size_t i = 0; i < IR.param_count; ++i) {
        if (i > 0) os << ", ";
        os << IR.param_names[i].view() << "=" << regs[i];
    }
    os << ") ===\n";

    detail::trace_straight_line<IR, 0>(regs, os);
    os << "  => return " << regs[IR.ret_reg] << '\n';
    return regs[IR.ret_reg];
}

/// Convenience overload defaulting to std::cout: `l0::trace(k, args...)`
template <CompiledIR IR, typename... Args>
requires (sizeof...(Args) == IR.param_count)
uint64_t trace(const Program<IR>& prog, Args... args) {
    return trace(prog, std::cout, args...);
}

/// Capture full time-travel snapshots at every instruction step.
template <CompiledIR IR, typename... Args>
requires (sizeof...(Args) == IR.param_count)
auto record_trace(const Program<IR>&, Args... args) {
    TraceHistory<IR.inst_count + 1> hist{};
    std::array<uint64_t, kMaxRegs> regs{};
    std::size_t idx = 0;
    ((regs[idx++] = static_cast<uint64_t>(args)), ...);
    hist.push(TraceSnapshot{0, 0, 0, Op::Nop, 0, regs}); // step 0 = initial state
    detail::record_straight_line<IR, 0>(regs, hist);
    return hist;
}

/// C++ Eject Button: emit standalone, zero-dependency C++23 source for a compiled L0 kernel.
template <CompiledIR IR>
std::string emit_cpp(const Program<IR>&, std::ostream* os = nullptr) {
    std::ostringstream out;
    out << "// Generated by l0::emit_cpp — standalone straight-line C++23\n";
    out << "#include <cstdint>\n\n";
    out << "inline uint64_t " << IR.fn_name.view() << "(";
    for (std::size_t i = 0; i < IR.param_count; ++i) {
        if (i > 0) out << ", ";
        out << "uint64_t " << IR.param_names[i].view();
    }
    out << ") noexcept {\n";
    out << "    __extension__ using u128 = unsigned __int128;\n";
    for (std::size_t i = 0; i < IR.param_count; ++i) {
        out << "    uint64_t r" << i << " = " << IR.param_names[i].view() << ";\n";
    }
    for (std::size_t r = IR.param_count; r < IR.reg_count; ++r) {
        out << "    uint64_t r" << r << " = 0;\n";
    }

    for (std::size_t pc = 0; pc < IR.inst_count; ++pc) {
        const Inst& ins = IR.insts[pc];
        out << "    ";
        switch (ins.op) {
            case Op::LoadImm:
                out << "r" << ins.dst << " = " << ins.imm << "ULL;";
                break;
            case Op::Mov:
                out << "r" << ins.dst << " = r" << ins.src1 << ";";
                break;
            case Op::Add:
                out << "r" << ins.dst << " = r" << ins.src1 << " + r" << ins.src2 << ";";
                break;
            case Op::Sub:
                out << "r" << ins.dst << " = r" << ins.src1 << " - r" << ins.src2 << ";";
                break;
            case Op::Mul:
                out << "r" << ins.dst << " = r" << ins.src1 << " * r" << ins.src2 << ";";
                break;
            case Op::MagicDivU64:
                out << "{ uint64_t q = static_cast<uint64_t>((static_cast<u128>(r" << ins.src1
                    << ") * 0x" << std::hex << ins.magic.multiplier << std::dec << "ULL) >> 64); ";
                if (ins.magic.add_indicator) {
                    out << "r" << ins.dst << " = (((r" << ins.src1 << " - q) >> 1) + q) >> "
                        << static_cast<unsigned>(ins.magic.shift - 1) << "; }";
                } else {
                    out << "r" << ins.dst << " = q >> " << static_cast<unsigned>(ins.magic.shift) << "; }";
                }
                break;
            case Op::MagicModU64:
                out << "{ uint64_t q = static_cast<uint64_t>((static_cast<u128>(r" << ins.src1
                    << ") * 0x" << std::hex << ins.magic.multiplier << std::dec << "ULL) >> 64); ";
                if (ins.magic.add_indicator) {
                    out << "q = (((r" << ins.src1 << " - q) >> 1) + q) >> "
                        << static_cast<unsigned>(ins.magic.shift - 1) << "; ";
                } else {
                    out << "q >>= " << static_cast<unsigned>(ins.magic.shift) << "; ";
                }
                out << "r" << ins.dst << " = r" << ins.src1 << " - q * " << ins.imm << "ULL; }";
                break;
            case Op::ShrImm:
                out << "r" << ins.dst << " = r" << ins.src1 << " >> " << ins.imm << ";";
                break;
            case Op::AndImm:
                out << "r" << ins.dst << " = r" << ins.src1 << " & " << ins.imm << "ULL;";
                break;
            case Op::BitAnd:
                out << "r" << ins.dst << " = r" << ins.src1 << " & r" << ins.src2 << ";";
                break;
            case Op::BitOr:
                out << "r" << ins.dst << " = r" << ins.src1 << " | r" << ins.src2 << ";";
                break;
            case Op::BitXor:
                out << "r" << ins.dst << " = r" << ins.src1 << " ^ r" << ins.src2 << ";";
                break;
            case Op::Shl:
                out << "r" << ins.dst << " = r" << ins.src1 << " << (r" << ins.src2 << " & 63ULL);";
                break;
            case Op::Shr:
                out << "r" << ins.dst << " = r" << ins.src1 << " >> (r" << ins.src2 << " & 63ULL);";
                break;
            case Op::Neg:
                out << "r" << ins.dst << " = static_cast<uint64_t>(-static_cast<int64_t>(r" << ins.src1 << "));";
                break;
            case Op::BitNot:
                out << "r" << ins.dst << " = ~r" << ins.src1 << ";";
                break;
            case Op::LogNot:
                out << "r" << ins.dst << " = (r" << ins.src1 << " == 0) ? 1ULL : 0ULL;";
                break;
            case Op::Eq:
                out << "r" << ins.dst << " = (r" << ins.src1 << " == r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Ne:
                out << "r" << ins.dst << " = (r" << ins.src1 << " != r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Lt:
                out << "r" << ins.dst << " = (r" << ins.src1 << " < r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Le:
                out << "r" << ins.dst << " = (r" << ins.src1 << " <= r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Gt:
                out << "r" << ins.dst << " = (r" << ins.src1 << " > r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Ge:
                out << "r" << ins.dst << " = (r" << ins.src1 << " >= r" << ins.src2 << ") ? 1ULL : 0ULL;";
                break;
            case Op::Select:
                out << "{ uint64_t m = -static_cast<uint64_t>(r" << ins.src1 << " != 0); "
                    << "r" << ins.dst << " = (r" << ins.src2 << " & m) | (r" << ins.src3 << " & ~m); }";
                break;
            case Op::Min:
                out << "{ uint64_t m = -static_cast<uint64_t>(r" << ins.src1 << " < r" << ins.src2 << "); "
                    << "r" << ins.dst << " = (r" << ins.src1 << " & m) | (r" << ins.src2 << " & ~m); }";
                break;
            case Op::Max:
                out << "{ uint64_t m = -static_cast<uint64_t>(r" << ins.src1 << " > r" << ins.src2 << "); "
                    << "r" << ins.dst << " = (r" << ins.src1 << " & m) | (r" << ins.src2 << " & ~m); }";
                break;
            case Op::Abs:
                out << "{ int64_t s = static_cast<int64_t>(r" << ins.src1 << "); uint64_t m = static_cast<uint64_t>(s >> 63); "
                    << "r" << ins.dst << " = (r" << ins.src1 << " ^ m) - m; }";
                break;
                case Op::Ret:
                out << "return r" << ins.src1 << ";";
                break;
            case Op::Nop:
                out << "/* nop */";
                break;
            default:
                out << "/* " << op_name(ins.op) << " r" << ins.dst << " */";
                break;
        }
        out << " // L" << ins.line << ":" << ins.col << "\n";
    }
    out << "}\n";

    const std::string code = out.str();
    if (os) *os << code;
    return code;
}

} // namespace l0
