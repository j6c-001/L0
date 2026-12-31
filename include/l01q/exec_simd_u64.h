#pragma once
// L01Q Optional u64 Auto-SIMD Batch Execution Backend
// Automatically discovered by <l01q/compiler.h> via __has_include(<l01q/exec_simd_u64.h>).

#include <l01q/branchless.h>
#include <l01q/hw.h>
#include <l01q/ir.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace l01q::detail {

/// Hardware-aware SoA vector register file for invisible auto-SIMD u64 batch execution.
template <std::size_t NRegs, std::size_t Lanes>
struct alignas(hw::VEC_BYTES) VecRegFile {
    alignas(hw::VEC_BYTES) std::array<std::array<uint64_t, Lanes>, NRegs> r{};
};

/// Execute a single IR instruction across all `Lanes` simultaneously (branchless, auto-vectorized).
template <Inst I, std::size_t NRegs, std::size_t Lanes>
[[gnu::always_inline]] inline void exec_inst_vec(VecRegFile<NRegs, Lanes>& f) noexcept {
    auto& r = f.r;
    if constexpr (I.op == Op::Nop || I.op == Op::Ret) {
        // nothing
    } else if constexpr (I.op == Op::LoadImm) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = I.imm;
    } else if constexpr (I.op == Op::Mov) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l];
    } else if constexpr (I.op == Op::Add) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] + r[I.src2][l];
    } else if constexpr (I.op == Op::Sub) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] - r[I.src2][l];
    } else if constexpr (I.op == Op::Mul) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] * r[I.src2][l];
#if L01Q_HAS_MAGIC_DIV
    } else if constexpr (I.op == Op::MagicDivU64) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = I.magic.div(r[I.src1][l]);
    } else if constexpr (I.op == Op::MagicModU64) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = I.magic.mod(r[I.src1][l]);
#endif
    } else if constexpr (I.op == Op::ShrImm) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] >> I.imm;
    } else if constexpr (I.op == Op::AndImm) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] & I.imm;
    } else if constexpr (I.op == Op::BitAnd) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] & r[I.src2][l];
    } else if constexpr (I.op == Op::BitOr) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] | r[I.src2][l];
    } else if constexpr (I.op == Op::BitXor) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] ^ r[I.src2][l];
    } else if constexpr (I.op == Op::Shl) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] << (r[I.src2][l] & 63ULL);
    } else if constexpr (I.op == Op::Shr) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = r[I.src1][l] >> (r[I.src2][l] & 63ULL);
    } else if constexpr (I.op == Op::Neg) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = static_cast<uint64_t>(-static_cast<int64_t>(r[I.src1][l]));
    } else if constexpr (I.op == Op::BitNot) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = ~r[I.src1][l];
    } else if constexpr (I.op == Op::LogNot) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = (r[I.src1][l] == 0) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Eq) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = (r[I.src1][l] == r[I.src2][l]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Ne) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = (r[I.src1][l] != r[I.src2][l]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Lt) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = (static_cast<int64_t>(r[I.src1][l]) < static_cast<int64_t>(r[I.src2][l])) ? 1ULL : 0ULL;
            else
                r[I.dst][l] = (r[I.src1][l] < r[I.src2][l]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Le) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = (static_cast<int64_t>(r[I.src1][l]) <= static_cast<int64_t>(r[I.src2][l])) ? 1ULL : 0ULL;
            else
                r[I.dst][l] = (r[I.src1][l] <= r[I.src2][l]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Gt) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = (static_cast<int64_t>(r[I.src1][l]) > static_cast<int64_t>(r[I.src2][l])) ? 1ULL : 0ULL;
            else
                r[I.dst][l] = (r[I.src1][l] > r[I.src2][l]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Ge) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = (static_cast<int64_t>(r[I.src1][l]) >= static_cast<int64_t>(r[I.src2][l])) ? 1ULL : 0ULL;
            else
                r[I.dst][l] = (r[I.src1][l] >= r[I.src2][l]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Select) {
        for (std::size_t l = 0; l < Lanes; ++l)
            r[I.dst][l] = l01q::select(r[I.src1][l] != 0, r[I.src2][l], r[I.src3][l]);
    } else if constexpr (I.op == Op::Min) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = static_cast<uint64_t>(l01q::min_bl(static_cast<int64_t>(r[I.src1][l]), static_cast<int64_t>(r[I.src2][l])));
            else
                r[I.dst][l] = l01q::min_bl(r[I.src1][l], r[I.src2][l]);
        }
    } else if constexpr (I.op == Op::Max) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = static_cast<uint64_t>(l01q::max_bl(static_cast<int64_t>(r[I.src1][l]), static_cast<int64_t>(r[I.src2][l])));
            else
                r[I.dst][l] = l01q::max_bl(r[I.src1][l], r[I.src2][l]);
        }
    } else if constexpr (I.op == Op::Abs) {
        for (std::size_t l = 0; l < Lanes; ++l)
            r[I.dst][l] = static_cast<uint64_t>(l01q::abs_bl(static_cast<int64_t>(r[I.src1][l])));
    }
}

template <CompiledIR IR, std::size_t NRegs, std::size_t Lanes, std::size_t... PCs>
[[gnu::always_inline]] inline void run_straight_line_vec_seq(
    VecRegFile<NRegs, Lanes>& regs, std::index_sequence<PCs...>) noexcept {
    (exec_inst_vec<IR.insts[PCs]>(regs), ...);
}

} // namespace l01q::detail
