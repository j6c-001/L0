#pragma once

#include <l01q/fixed_string.h>

#if __has_include(<l01q/magic_div.h>)
#include <l01q/magic_div.h>
#define L01Q_HAS_MAGIC_DIV 1
#else
#define L01Q_HAS_MAGIC_DIV 0
namespace l01q { struct MagicDiv64 {}; }
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace l01q {

enum class ValueType : uint8_t {
    U64,
    I64,
    U32,
    I32,
    Bool,
    F64,
    BitField,
    SpscRx,
    SpscTx,
    SeqLockRx,
    SeqLockTx,
    Map,
    InRec,
    OutRec,
    Lut2D
};

[[nodiscard]] constexpr bool is_handle_type(ValueType t) noexcept {
    return t == ValueType::SpscRx || t == ValueType::SpscTx ||
           t == ValueType::SeqLockRx || t == ValueType::SeqLockTx ||
           t == ValueType::Map || t == ValueType::InRec ||
           t == ValueType::OutRec || t == ValueType::Lut2D;
}

[[nodiscard]] constexpr bool is_signed_type(ValueType t) noexcept {
    return t == ValueType::I64 || t == ValueType::I32;
}

[[nodiscard]] constexpr bool is_float_type(ValueType t) noexcept {
    return t == ValueType::F64;
}

enum class Op : uint8_t {
    Nop,
    LoadImm,
    Mov,
    Add,
    Sub,
    Mul,
    MagicDivU64,
    MagicModU64,
    ShrImm,
    AndImm,
    BitAnd,
    BitOr,
    BitXor,
    AndNot,
    Shl,
    Shr,
    Neg,
    BitNot,
    LogNot,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Nlt,
    Nle,
    Ngt,
    Nge,
    OutPosRange,
    OutExpRange,
    Select,
    Min,
    Max,
    Abs,
    FDiv,
    FastExp,
    FastLog,
    FastSqrt,
    FastErfc,
    FastSin,
    FastCos,
    FastAcos,
    FastAtan2,
    FastNormCdf,
    FastExpm1,
    FastRcp,
    FastRsqrt,
    FastQroot,
    FastExpSmall,
    FastExpNegSmall,
    Floor,
    Ceil,
    Round,
    Trunc,
    Clz,
    Ctz,
    Popcnt,
    Rotl,
    Rotr,
    Bswap,
    MulHi,
    Lut2DEval,
    ToF64,
    ToU64,
    BitExtract,
    BitInsert,
    SpscTryPop,
    SpscStage,
    SpscStageIf,
    SpscCommitRx,
    SpscCommitTx,
    SeqRead,
    SeqWrite,
    MapFind,
    JumpIfZero,
    Jump,
    GbmMoments,
    McGbm,
    Ret
};

/// Structural IR instruction usable inside C++23 NTTP CompiledIR.
struct Inst {
    Op op = Op::Nop;
    ValueType type = ValueType::U64;
    uint16_t dst = 0;
    uint16_t src1 = 0;
    uint16_t src2 = 0;
    uint16_t src3 = 0;
    uint64_t imm = 0;
    MagicDiv64 magic{};
    uint16_t line = 0;
    uint16_t col = 0;
};

/// Compile-time static audit metadata for `static_assert(l01q::audit(k).branches == 0)`.
struct AuditReport {
    uint16_t instrs = 0;
    uint16_t regs = 0;
    uint16_t branches = 0;
    uint16_t idivs = 0;
    uint16_t magic_divs = 0;
    uint16_t selects = 0;
    uint16_t const_folds = 0;
    uint16_t unrolled_iters = 0;
    uint16_t split_pc = 0;
    uint16_t live_split_regs = 0;
};

inline constexpr std::size_t kMaxParams    = 12;
inline constexpr std::size_t kMaxRegs      = 1536;
inline constexpr std::size_t kMaxInsts     = 1536;
inline constexpr std::size_t kMaxBitfields = 4;
inline constexpr std::size_t kMaxBfFields  = 8;
inline constexpr std::size_t kMaxRecFields = 24;
inline constexpr std::size_t kMaxOutFields = 8;

struct RecFieldRef {
    FixedName<24> name{};
    uint16_t reg = 0;
};

struct BitFieldField {
    FixedName<24> name{};
    uint8_t offset = 0;
    uint8_t width = 0;
};

struct BitFieldDef {
    FixedName<24> name{};
    uint8_t storage_bits = 32;
    uint8_t field_count = 0;
    std::array<BitFieldField, kMaxBfFields> fields{};
};

/// Structural compiled IR produced at consteval time and passed as an NTTP to Program<IR>.
struct CompiledIR {
    FixedName<32> fn_name{};
    ValueType ret_type = ValueType::U64;
    std::size_t param_count = 0;
    std::array<FixedName<32>, kMaxParams> param_names{};
    std::array<ValueType, kMaxParams> param_types{};

    std::size_t reg_count = 0;
    std::size_t inst_count = 0;
    std::array<Inst, kMaxInsts> insts{};
    uint16_t ret_reg = 0;
    uint16_t ret_reg2 = 0;
    uint16_t ret_reg3 = 0;
    uint16_t ret_reg4 = 0;
    std::array<uint16_t, 8> ret_regs{};
    uint8_t ret_count = 1;
    uint16_t guard_reg = 0;
    bool has_guard = false;
    uint16_t pre_guard_reg = 0;
    bool has_pre_guard = false;
    uint16_t batch_guard_reg = 0;
    bool has_batch_guard = false;
    uint16_t batch_guard_end_pc = 0;

    // Optional cold scalar fallback block (`fallback { ... }`) executed on guard/batch_guard trips
    uint16_t fallback_pc = 0;
    uint16_t hot_reg_count = 0;
    uint16_t batch_guard_reg_count = 0;
    bool has_fallback = false;
    std::size_t hot_in_field_count = 0;
    std::size_t fb_out_field_count = 0;
    std::array<RecFieldRef, kMaxOutFields> fb_out_fields{};

    // Auto-detected 2-stage f64 -> f32 pipeline metadata (computed at consteval via min-cut liveness)
    uint16_t split_pc = 0;
    uint8_t  live_split_count = 0;
    std::array<uint16_t, 24> live_split_regs{};
    std::array<bool, 24>     live_split_is_mask{};

    // Auto-detected 2D LUT software-pipeline metadata (splits at lut.eval(u, v[, d]))
    bool     has_lut2d = false;
    bool     lut_auto_guard = false;
    bool     lut_has_denom = false;
    uint16_t lut_pc = 0;
    uint16_t lut_u_reg = 0;
    uint16_t lut_v_reg = 0;
    uint16_t lut_d_reg = 0;
    uint16_t lut_val_reg = 0;
    uint16_t lut_ok_reg = 0;
    uint8_t  live_lut_count = 0;
    std::array<uint16_t, 16> live_lut_regs{};
    std::array<bool, 16>     live_lut_is_mask{};

    // Compile-time named record field bindings (for in_rec / out_rec kernels)
    std::size_t in_field_count = 0;
    std::array<RecFieldRef, kMaxRecFields> in_fields{};
    std::size_t out_field_count = 0;
    std::array<RecFieldRef, kMaxOutFields> out_fields{};
    std::size_t uniform_param_count = 0;
    std::array<uint16_t, kMaxParams> uniform_param_regs{};

    [[nodiscard]] constexpr int find_in_field(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < in_field_count; ++i) {
            if (in_fields[i].name == name) return static_cast<int>(in_fields[i].reg);
        }
        return -1;
    }

    [[nodiscard]] constexpr int find_hot_in_field(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < hot_in_field_count; ++i) {
            if (in_fields[i].name == name) return static_cast<int>(in_fields[i].reg);
        }
        return -1;
    }

    [[nodiscard]] constexpr int find_out_field(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < out_field_count; ++i) {
            if (out_fields[i].name == name) return static_cast<int>(out_fields[i].reg);
        }
        return -1;
    }

    [[nodiscard]] constexpr int find_fb_out_field(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < fb_out_field_count; ++i) {
            if (fb_out_fields[i].name == name) return static_cast<int>(fb_out_fields[i].reg);
        }
        return -1;
    }

    // Compile-time stats for built-in inspection
    std::size_t magic_divs_emitted = 0;
    std::size_t selects_emitted = 0;
    std::size_t const_folds = 0;
    std::size_t unrolled_iters = 0;
};

} // namespace l01q
