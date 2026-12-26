#pragma once

#include <l0/fixed_string.h>
#include <l0/magic_div.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace l0 {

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
    Map
};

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
    }
    return "?";
}

[[nodiscard]] constexpr bool is_handle_type(ValueType t) noexcept {
    return t == ValueType::SpscRx || t == ValueType::SpscTx ||
           t == ValueType::SeqLockRx || t == ValueType::SeqLockTx ||
           t == ValueType::Map;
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
    Select,
    Min,
    Max,
    Abs,
    FDiv,
    FastExp,
    FastLog,
    FastSqrt,
    FastSin,
    FastCos,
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
    Ret
};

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
        case Op::Select:       return "SELECT";
        case Op::Min:          return "MIN";
        case Op::Max:          return "MAX";
        case Op::Abs:          return "ABS";
        case Op::FDiv:         return "FDIV";
        case Op::FastExp:      return "FAST_EXP";
        case Op::FastLog:      return "FAST_LOG";
        case Op::FastSqrt:     return "FAST_SQRT";
        case Op::FastSin:      return "FAST_SIN";
        case Op::FastCos:      return "FAST_COS";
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
        case Op::Ret:          return "RET";
    }
    return "?";
}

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

/// Compile-time static audit metadata for `static_assert(l0::audit(k).branches == 0)`.
struct AuditReport {
    uint16_t instrs = 0;
    uint16_t regs = 0;
    uint16_t branches = 0;
    uint16_t idivs = 0;
    uint16_t magic_divs = 0;
    uint16_t selects = 0;
    uint16_t const_folds = 0;
    uint16_t unrolled_iters = 0;
};

inline constexpr std::size_t kMaxParams = 8;
inline constexpr std::size_t kMaxRegs   = 1024;
inline constexpr std::size_t kMaxInsts  = 1024;
inline constexpr std::size_t kMaxBitfields = 4;
inline constexpr std::size_t kMaxBfFields  = 8;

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

    // Compile-time stats for built-in inspection
    std::size_t magic_divs_emitted = 0;
    std::size_t selects_emitted = 0;
    std::size_t const_folds = 0;
    std::size_t unrolled_iters = 0;
};

} // namespace l0
