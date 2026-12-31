#pragma once
// Optional consteval min-cut liveness analyzer for 2-stage SimdF64 -> SimdF32 pipelines.
// Auto-discovered by <l01q/compiler.h> via __has_include(<l01q/compiler_auto_split.h>).

namespace l01q::detail {

constexpr void compute_auto_split(CompiledIR& ir) {
    const std::size_t hot_end = ir.has_fallback ? ir.fallback_pc : ir.inst_count;
    std::size_t last_expm1 = hot_end;
    for (std::size_t pc = 0; pc < hot_end; ++pc) {
        if (ir.insts[pc].op == Op::FastExpm1) last_expm1 = pc;
    }
    if (last_expm1 == hot_end) return;

    std::size_t first_heavy = hot_end;
    for (std::size_t pc = last_expm1 + 1; pc < hot_end; ++pc) {
        if (ir.insts[pc].op == Op::FastLog || ir.insts[pc].op == Op::FastNormCdf) {
            first_heavy = pc;
            break;
        }
    }
    if (first_heavy == hot_end) return;

    std::array<bool, kMaxRegs> is_mask{};
    for (std::size_t pc = 0; pc < hot_end; ++pc) {
        const Op op = ir.insts[pc].op;
        if (op == Op::Eq || op == Op::Ne || op == Op::Lt || op == Op::Le ||
            op == Op::Gt || op == Op::Ge || op == Op::Nlt || op == Op::Nle ||
            op == Op::Ngt || op == Op::Nge || op == Op::OutPosRange || op == Op::OutExpRange ||
            op == Op::BitOr || op == Op::BitAnd || op == Op::BitXor || op == Op::AndNot || op == Op::LogNot) {
            is_mask[ir.insts[pc].dst] = true;
        }
    }

    std::array<std::size_t, kMaxRegs> def_pc{};
    std::array<std::size_t, kMaxRegs> last_use{};
    std::array<bool, kMaxRegs> is_def{};
    for (std::size_t i = 0; i < ir.uniform_param_count; ++i) {
        def_pc[ir.uniform_param_regs[i]] = 0; is_def[ir.uniform_param_regs[i]] = true;
    }
    for (std::size_t i = 0; i < ir.hot_in_field_count; ++i) {
        def_pc[ir.in_fields[i].reg] = 0; is_def[ir.in_fields[i].reg] = true;
    }
    for (std::size_t pc = 0; pc < hot_end; ++pc) {
        const Inst& ins = ir.insts[pc];
        auto mark_use = [&](uint16_t r) {
            if (is_def[r] && pc + 1 > last_use[r]) last_use[r] = pc + 1;
        };
        switch (ins.op) {
            case Op::Nop:
            case Op::LoadImm:
                break;
            case Op::Mov: case Op::Neg: case Op::BitNot: case Op::LogNot: case Op::Abs:
            case Op::FastExp: case Op::FastLog: case Op::FastSqrt: case Op::FastErfc: case Op::FastSin:
            case Op::FastCos: case Op::FastNormCdf: case Op::FastExpm1: case Op::FastRcp:
            case Op::FastRsqrt: case Op::FastQroot: case Op::FastExpSmall: case Op::FastExpNegSmall:
            case Op::OutPosRange: case Op::OutExpRange:
            case Op::ToF64: case Op::ToU64: case Op::Ret:
                mark_use(ins.src1);
                break;
            case Op::Select:
                mark_use(ins.src1); mark_use(ins.src2); mark_use(ins.src3);
                break;
            default:
                mark_use(ins.src1); mark_use(ins.src2);
                break;
        }
        if (ins.op != Op::Nop && ins.op != Op::Ret && !is_def[ins.dst]) {
            def_pc[ins.dst] = pc + 1;
            is_def[ins.dst] = true;
        }
    }
    for (std::size_t i = 0; i < ir.out_field_count; ++i) {
        last_use[ir.out_fields[i].reg] = hot_end + 1;
    }
    if (ir.has_guard) last_use[ir.guard_reg] = hot_end + 1;

    std::size_t best_pc = first_heavy;
    std::size_t best_live = kMaxRegs;
    for (std::size_t pc = last_expm1 + 1; pc <= first_heavy; ++pc) {
        std::size_t live = 0;
        for (std::size_t r = 0; r < ir.reg_count; ++r) {
            if (is_def[r] && def_pc[r] <= pc && last_use[r] > pc) ++live;
        }
        if (live <= best_live) {
            best_live = live;
            best_pc = pc;
        }
    }
    if (best_live > ir.live_split_regs.size()) return;

    ir.split_pc = static_cast<uint16_t>(best_pc);
    ir.live_split_count = 0;
    for (std::size_t r = 0; r < ir.reg_count; ++r) {
        if (is_def[r] && def_pc[r] <= best_pc && last_use[r] > best_pc) {
            ir.live_split_regs[ir.live_split_count] = static_cast<uint16_t>(r);
            ir.live_split_is_mask[ir.live_split_count] = is_mask[r];
            ++ir.live_split_count;
        }
    }
}

} // namespace l01q::detail
