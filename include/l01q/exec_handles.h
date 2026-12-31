#pragma once
// L01Q Optional Handle & BitField Compiler/Execution Module
// Automatically discovered by <l01q/compiler.h> via __has_include(<l01q/exec_handles.h>).
// Provides: bitfield declarations/access, spsc_rx/spsc_tx, seqlock_rx/seqlock_tx, and map handles.

#include <l01q/ir.h>
#include <l01q/lexer.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

namespace l01q::detail {

template <typename C>
constexpr void parse_bitfield_def_ext(C& c) {
    c.expect(TokKind::Bitfield, "l01q::Compiler: expected 'bitfield'");
    if (c.bf_count >= kMaxBitfields) throw "l01q::Compiler: too many bitfield definitions";
    if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected bitfield name";
    BitFieldDef def{};
    def.name = FixedName<24>(c.cur.text);
    c.advance();
    c.expect(TokKind::Colon, "l01q::Compiler: expected ':' after bitfield name");
    if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected u32 or u64 for bitfield storage";
    if (c.cur.text == "u32") def.storage_bits = 32;
    else if (c.cur.text == "u64") def.storage_bits = 64;
    else throw "l01q::Compiler: bitfield backing type must be u32 or u64";
    c.advance();
    c.expect(TokKind::LBrace, "l01q::Compiler: expected '{' in bitfield definition");

    uint32_t offset = 0;
    while (c.cur.kind != TokKind::RBrace && c.cur.kind != TokKind::Eof) {
        if (def.field_count >= kMaxBfFields) throw "l01q::Compiler: too many fields in bitfield";
        if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected bitfield member name";
        const auto fname = FixedName<24>(c.cur.text);
        c.advance();
        c.expect(TokKind::Colon, "l01q::Compiler: expected ':' after bitfield member name");
        if (c.cur.kind != TokKind::Int || c.cur.int_val == 0) {
            throw "l01q::Compiler: bitfield width must be a positive integer";
        }
        const uint32_t w = static_cast<uint32_t>(c.cur.int_val);
        c.advance();
        if (offset + w > def.storage_bits) {
            throw "l01q::Compiler: bitfield total width overflows backing storage type";
        }
        def.fields[def.field_count++] = BitFieldField{fname, static_cast<uint8_t>(offset), static_cast<uint8_t>(w)};
        offset += w;
        if (c.cur.kind == TokKind::Comma) c.advance();
    }
    c.expect(TokKind::RBrace, "l01q::Compiler: expected '}' after bitfield definition");
    c.bitfields[c.bf_count++] = def;
}

template <typename C>
constexpr void parse_multi_let_handle_ext(C& c, FixedName<32> vname) {
    c.advance(); // consume ','
    if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected second variable name after ','";
    const auto vname2 = FixedName<32>(c.cur.text);
    c.advance();
    c.expect(TokKind::Assign, "l01q::Compiler: expected '=' in multi-return let binding");

    if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected handle name on RHS of multi-return let";
    const int hidx = c.find_var(c.cur.text);
    if (hidx < 0) throw "l01q::Compiler: undefined handle variable";
    const auto hvar = c.vars[static_cast<std::size_t>(hidx)];
    c.advance();
    c.expect(TokKind::Dot, "l01q::Compiler: expected '.' after handle name");
    if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected method name";
    const std::string_view method = c.cur.text;
    c.advance();
    c.expect(TokKind::LParen, "l01q::Compiler: expected '(' in method call");

    const uint16_t ok_reg  = c.alloc_reg();
    const uint16_t val_reg = c.alloc_reg();

    if (hvar.type == ValueType::SpscRx && method == "try_pop") {
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after try_pop()");
        c.emit(Inst{Op::SpscTryPop, ValueType::U64, ok_reg,
                    static_cast<uint16_t>(hvar.param_idx), val_reg, 0, 0, {}});
    } else if (hvar.type == ValueType::Map && method == "find") {
        const auto key = c.parse_expr();
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after find(k)");
        c.emit(Inst{Op::MapFind, ValueType::U64, ok_reg,
                    static_cast<uint16_t>(hvar.param_idx), key.reg, val_reg, 0, {}});
    } else {
        throw "l01q::Compiler: unsupported multi-return method (expected rx.try_pop() or map.find(k))";
    }
    c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after multi-return let");
    c.push_var({vname, ok_reg, ValueType::Bool, false, false, 0, -1, -1, false});
    c.push_var({vname2, val_reg, ValueType::U64, false, false, 0, -1, -1, false});
}

template <typename C, typename VarT>
constexpr void parse_handle_stmt_call_ext(C& c, VarT& v, std::string_view member) {
    c.advance(); // consume '('
    if (v.type == ValueType::SpscTx && member == "stage") {
        const auto val = c.parse_expr();
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after stage(v)");
        c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after stage(v)");
        c.emit(Inst{Op::SpscStage, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), val.reg, 0, 0, {}});
        return;
    }
    if (v.type == ValueType::SpscTx && member == "stage_if") {
        const auto cond = c.parse_expr();
        c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in stage_if(c, v)");
        const auto val = c.parse_expr();
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after stage_if(c, v)");
        c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after stage_if(c, v)");
        c.emit(Inst{Op::SpscStageIf, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), cond.reg, val.reg, 0, {}});
        return;
    }
    if (v.type == ValueType::SpscTx && member == "commit") {
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after tx.commit()");
        c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after tx.commit()");
        v.committed = true;
        c.emit(Inst{Op::SpscCommitTx, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
        return;
    }
    if (v.type == ValueType::SpscRx && member == "commit") {
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after rx.commit()");
        c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after rx.commit()");
        v.committed = true;
        c.emit(Inst{Op::SpscCommitRx, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
        return;
    }
    if (v.type == ValueType::SeqLockTx && member == "write") {
        const auto val = c.parse_expr();
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after sq.write(v)");
        c.expect(TokKind::Semi, "l01q::Compiler: expected ';' after sq.write(v)");
        c.emit(Inst{Op::SeqWrite, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), val.reg, 0, 0, {}});
        return;
    }
    throw "l01q::Compiler: unknown handle method call";
}

/// Execute a single IR instruction with access to host module handles (SPSC, SeqLock, Map).
template <Inst I, std::size_t NRegs, typename ArgsTuple, typename ScalarExecFn>
[[gnu::always_inline]] constexpr void exec_inst_with_handles(
    std::array<uint64_t, NRegs>& r, ArgsTuple& handles, ScalarExecFn&& scalar_exec) noexcept {
    if constexpr (I.op == Op::SpscTryPop) {
        auto [ok, val] = std::get<I.src1>(handles).try_pop();
        r[I.dst]  = ok ? 1ULL : 0ULL;
        r[I.src2] = static_cast<uint64_t>(val);
    } else if constexpr (I.op == Op::SpscStage) {
        using VT = typename std::remove_cvref_t<decltype(std::get<I.src1>(handles))>::value_type;
        (void)std::get<I.src1>(handles).stage(static_cast<VT>(r[I.src2]));
    } else if constexpr (I.op == Op::SpscStageIf) {
        using VT = typename std::remove_cvref_t<decltype(std::get<I.src1>(handles))>::value_type;
        (void)std::get<I.src1>(handles).stage_if(r[I.src2] != 0, static_cast<VT>(r[I.src3]));
    } else if constexpr (I.op == Op::SpscCommitRx || I.op == Op::SpscCommitTx) {
        (void)std::get<I.src1>(handles).commit();
    } else if constexpr (I.op == Op::SeqRead) {
        r[I.dst] = static_cast<uint64_t>(std::get<I.src1>(handles).read());
    } else if constexpr (I.op == Op::SeqWrite) {
        using VT = typename std::remove_cvref_t<decltype(std::get<I.src1>(handles))>::value_type;
        std::get<I.src1>(handles).write(static_cast<VT>(r[I.src2]));
    } else if constexpr (I.op == Op::MapFind) {
        auto [ok, val] = std::get<I.src1>(handles).find(r[I.src2]);
        r[I.dst]  = ok ? 1ULL : 0ULL;
        r[I.src3] = static_cast<uint64_t>(val);
    } else {
        scalar_exec();
    }
}

} // namespace l01q::detail
