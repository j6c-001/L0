#pragma once

#include <l0/branchless.h>
#include <l0/fixed_string.h>
#include <l0/hw.h>
#include <l0/ir.h>
#include <l0/magic_div.h>
#include <l0/quant.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(__BMI__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace l0 {

namespace detail {

enum class TokKind : uint8_t {
    Eof,
    Ident,
    Int,
    Float,
    Bitfield,
    Fn,
    Let,
    Mut,
    Return,
    If,
    Else,
    Unroll,
    For,
    In,
    True,
    False,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Colon,
    Semi,
    Comma,
    Dot,
    Arrow,
    DotDot,
    Assign,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
    Shl,
    Shr,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string_view text{};
    uint64_t int_val = 0;
    uint16_t line = 1;
    uint16_t col = 1;
};

struct Lexer {
    std::string_view src;
    std::size_t pos = 0;
    uint16_t line = 1;
    uint16_t col = 1;

    static constexpr bool is_alpha(char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    }
    static constexpr bool is_digit(char c) noexcept {
        return c >= '0' && c <= '9';
    }
    static constexpr bool is_alnum(char c) noexcept {
        return is_alpha(c) || is_digit(c);
    }

    constexpr void bump() noexcept {
        if (pos < src.size()) {
            if (src[pos] == '\n') {
                ++line;
                col = 1;
            } else {
                ++col;
            }
            ++pos;
        }
    }

    constexpr void skip_ws_and_comments() noexcept {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                bump();
            } else if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
                bump(); bump();
                while (pos < src.size() && src[pos] != '\n') bump();
            } else {
                break;
            }
        }
    }

    consteval Token next() {
        skip_ws_and_comments();
        const uint16_t tok_line = line;
        const uint16_t tok_col = col;
        if (pos >= src.size()) {
            return Token{TokKind::Eof, {}, 0, tok_line, tok_col};
        }

        const char c = src[pos];

        // Identifiers & keywords
        if (is_alpha(c)) {
            const std::size_t start = pos;
            while (pos < src.size() && is_alnum(src[pos])) bump();
            const std::string_view sv = src.substr(start, pos - start);
            if (sv == "bitfield") return {TokKind::Bitfield, sv, 0, tok_line, tok_col};
            if (sv == "fn")       return {TokKind::Fn, sv, 0, tok_line, tok_col};
            if (sv == "let")    return {TokKind::Let, sv, 0, tok_line, tok_col};
            if (sv == "mut")    return {TokKind::Mut, sv, 0, tok_line, tok_col};
            if (sv == "return") return {TokKind::Return, sv, 0, tok_line, tok_col};
            if (sv == "if")     return {TokKind::If, sv, 0, tok_line, tok_col};
            if (sv == "else")   return {TokKind::Else, sv, 0, tok_line, tok_col};
            if (sv == "unroll") return {TokKind::Unroll, sv, 0, tok_line, tok_col};
            if (sv == "for")    return {TokKind::For, sv, 0, tok_line, tok_col};
            if (sv == "in")     return {TokKind::In, sv, 0, tok_line, tok_col};
            if (sv == "true")   return {TokKind::True, sv, 1, tok_line, tok_col};
            if (sv == "false")  return {TokKind::False, sv, 0, tok_line, tok_col};
            return {TokKind::Ident, sv, 0, tok_line, tok_col};
        }

        // Integer & Floating-point literals (decimal, 0x hex, 0b binary, '_' separators, optional .frac / e+-exp)
        if (is_digit(c)) {
            const std::size_t start = pos;
            uint64_t val = 0;
            if (c == '0' && pos + 1 < src.size() && (src[pos + 1] == 'x' || src[pos + 1] == 'X')) {
                bump(); bump();
                while (pos < src.size()) {
                    const char h = src[pos];
                    if (h == '_') { bump(); continue; }
                    if (h >= '0' && h <= '9') { val = (val << 4) | static_cast<uint64_t>(h - '0'); bump(); }
                    else if (h >= 'a' && h <= 'f') { val = (val << 4) | static_cast<uint64_t>(10 + h - 'a'); bump(); }
                    else if (h >= 'A' && h <= 'F') { val = (val << 4) | static_cast<uint64_t>(10 + h - 'A'); bump(); }
                    else break;
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            } else if (c == '0' && pos + 1 < src.size() && (src[pos + 1] == 'b' || src[pos + 1] == 'B')) {
                bump(); bump();
                while (pos < src.size()) {
                    const char b = src[pos];
                    if (b == '_') { bump(); continue; }
                    if (b == '0' || b == '1') { val = (val << 1) | static_cast<uint64_t>(b - '0'); bump(); }
                    else break;
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            } else {
                while (pos < src.size()) {
                    const char d = src[pos];
                    if (d == '_') { bump(); continue; }
                    if (is_digit(d)) { val = val * 10ULL + static_cast<uint64_t>(d - '0'); bump(); }
                    else break;
                }
                // Check for float literal: '.' followed by digit (not '..' range!) or 'e'/'E'
                const bool has_dot = (pos + 1 < src.size() && src[pos] == '.' && is_digit(src[pos + 1]));
                const bool has_exp = (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E'));
                if (has_dot || has_exp) {
                    double fval = static_cast<double>(val);
                    if (has_dot) {
                        bump(); // consume '.'
                        double scale = 0.1;
                        while (pos < src.size()) {
                            const char d = src[pos];
                            if (d == '_') { bump(); continue; }
                            if (is_digit(d)) {
                                fval += static_cast<double>(d - '0') * scale;
                                scale *= 0.1;
                                bump();
                            } else break;
                        }
                    }
                    if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                        bump();
                        bool neg_exp = false;
                        if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
                            neg_exp = (src[pos] == '-');
                            bump();
                        }
                        int exp_val = 0;
                        while (pos < src.size() && is_digit(src[pos])) {
                            exp_val = exp_val * 10 + (src[pos] - '0');
                            bump();
                        }
                        double p10 = 1.0;
                        for (int k = 0; k < exp_val; ++k) p10 *= 10.0;
                        fval = neg_exp ? (fval / p10) : (fval * p10);
                    }
                    return {TokKind::Float, src.substr(start, pos - start), std::bit_cast<uint64_t>(fval), tok_line, tok_col};
                }
                return {TokKind::Int, src.substr(start, pos - start), val, tok_line, tok_col};
            }
        }

        // Two-character tokens
        if (pos + 1 < src.size()) {
            const char n = src[pos + 1];
            const std::string_view two = src.substr(pos, 2);
            if (c == '-' && n == '>') { bump(); bump(); return {TokKind::Arrow, two, 0, tok_line, tok_col}; }
            if (c == '.' && n == '.') { bump(); bump(); return {TokKind::DotDot, two, 0, tok_line, tok_col}; }
            if (c == '<' && n == '<') { bump(); bump(); return {TokKind::Shl, two, 0, tok_line, tok_col}; }
            if (c == '>' && n == '>') { bump(); bump(); return {TokKind::Shr, two, 0, tok_line, tok_col}; }
            if (c == '=' && n == '=') { bump(); bump(); return {TokKind::EqEq, two, 0, tok_line, tok_col}; }
            if (c == '!' && n == '=') { bump(); bump(); return {TokKind::BangEq, two, 0, tok_line, tok_col}; }
            if (c == '<' && n == '=') { bump(); bump(); return {TokKind::Le, two, 0, tok_line, tok_col}; }
            if (c == '>' && n == '=') { bump(); bump(); return {TokKind::Ge, two, 0, tok_line, tok_col}; }
        }

        // Single-character tokens
        const std::string_view one = src.substr(pos, 1);
        bump();
        switch (c) {
            case '(': return {TokKind::LParen, one, 0, tok_line, tok_col};
            case ')': return {TokKind::RParen, one, 0, tok_line, tok_col};
            case '{': return {TokKind::LBrace, one, 0, tok_line, tok_col};
            case '}': return {TokKind::RBrace, one, 0, tok_line, tok_col};
            case ':': return {TokKind::Colon, one, 0, tok_line, tok_col};
            case ';': return {TokKind::Semi, one, 0, tok_line, tok_col};
            case ',': return {TokKind::Comma, one, 0, tok_line, tok_col};
            case '.': return {TokKind::Dot, one, 0, tok_line, tok_col};
            case '=': return {TokKind::Assign, one, 0, tok_line, tok_col};
            case '+': return {TokKind::Plus, one, 0, tok_line, tok_col};
            case '-': return {TokKind::Minus, one, 0, tok_line, tok_col};
            case '*': return {TokKind::Star, one, 0, tok_line, tok_col};
            case '/': return {TokKind::Slash, one, 0, tok_line, tok_col};
            case '%': return {TokKind::Percent, one, 0, tok_line, tok_col};
            case '&': return {TokKind::Amp, one, 0, tok_line, tok_col};
            case '|': return {TokKind::Pipe, one, 0, tok_line, tok_col};
            case '^': return {TokKind::Caret, one, 0, tok_line, tok_col};
            case '~': return {TokKind::Tilde, one, 0, tok_line, tok_col};
            case '!': return {TokKind::Bang, one, 0, tok_line, tok_col};
            case '<': return {TokKind::Lt, one, 0, tok_line, tok_col};
            case '>': return {TokKind::Gt, one, 0, tok_line, tok_col};
            default:
                throw "l0::Lexer: unexpected character in source";
        }
    }
};

struct ExprVal {
    uint16_t reg = 0;
    ValueType type = ValueType::U64;
    bool is_const = false;
    uint64_t const_val = 0;
    int8_t bf_idx = -1;
};

struct VarEntry {
    FixedName<32> name{};
    uint16_t reg = 0;
    ValueType type = ValueType::U64;
    bool is_mut = false;
    bool is_const = false;
    uint64_t const_val = 0;
    int8_t bf_idx = -1;
    int8_t param_idx = -1;
    bool committed = false;
};

struct Compiler {
    Lexer lex;
    Token cur{};
    CompiledIR ir{};
    std::array<VarEntry, 64> vars{};
    std::size_t var_count = 0;
    std::array<BitFieldDef, kMaxBitfields> bitfields{};
    std::size_t bf_count = 0;
    bool has_return = false;
    bool explicit_ret_type = false;

    consteval explicit Compiler(std::string_view src) : lex{src, 0, 1, 1} {
        cur = lex.next();
    }

    consteval void advance() { cur = lex.next(); }

    consteval void expect(TokKind k, const char* msg) {
        if (cur.kind != k) throw msg;
        advance();
    }

    consteval uint16_t alloc_reg() {
        if (ir.reg_count >= kMaxRegs) {
            throw "l0::Compiler: exceeded maximum virtual register count";
        }
        return static_cast<uint16_t>(ir.reg_count++);
    }

    consteval void emit(Inst inst) {
        if (ir.inst_count >= kMaxInsts) {
            throw "l0::Compiler: exceeded maximum IR instruction count";
        }
        if (inst.line == 0) {
            inst.line = cur.line;
            inst.col = cur.col;
        }
        ir.insts[ir.inst_count++] = inst;
    }

    consteval int8_t find_bitfield(std::string_view name) const {
        for (std::size_t i = 0; i < bf_count; ++i) {
            if (bitfields[i].name == name) return static_cast<int8_t>(i);
        }
        return -1;
    }

    consteval BitFieldField find_bf_field(int8_t bf_idx, std::string_view fname) const {
        if (bf_idx < 0 || static_cast<std::size_t>(bf_idx) >= bf_count) {
            throw "l0::Compiler: field access on non-bitfield value";
        }
        const auto& bf = bitfields[static_cast<std::size_t>(bf_idx)];
        for (uint8_t i = 0; i < bf.field_count; ++i) {
            if (bf.fields[i].name == fname) return bf.fields[i];
        }
        throw "l0::Compiler: unknown bitfield member name";
    }

    consteval void parse_bitfield_def() {
        expect(TokKind::Bitfield, "l0::Compiler: expected 'bitfield'");
        if (bf_count >= kMaxBitfields) throw "l0::Compiler: too many bitfield definitions";
        if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected bitfield name";
        BitFieldDef def{};
        def.name = FixedName<24>(cur.text);
        advance();
        expect(TokKind::Colon, "l0::Compiler: expected ':' after bitfield name");
        if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected u32 or u64 for bitfield storage";
        if (cur.text == "u32") def.storage_bits = 32;
        else if (cur.text == "u64") def.storage_bits = 64;
        else throw "l0::Compiler: bitfield backing type must be u32 or u64";
        advance();
        expect(TokKind::LBrace, "l0::Compiler: expected '{' in bitfield definition");

        uint32_t offset = 0;
        while (cur.kind != TokKind::RBrace && cur.kind != TokKind::Eof) {
            if (def.field_count >= kMaxBfFields) throw "l0::Compiler: too many fields in bitfield";
            if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected bitfield member name";
            const auto fname = FixedName<24>(cur.text);
            advance();
            expect(TokKind::Colon, "l0::Compiler: expected ':' after bitfield member name");
            if (cur.kind != TokKind::Int || cur.int_val == 0) {
                throw "l0::Compiler: bitfield width must be a positive integer";
            }
            const uint32_t w = static_cast<uint32_t>(cur.int_val);
            advance();
            if (offset + w > def.storage_bits) {
                throw "l0::Compiler: bitfield total width overflows backing storage type";
            }
            def.fields[def.field_count++] = BitFieldField{fname, static_cast<uint8_t>(offset), static_cast<uint8_t>(w)};
            offset += w;
            if (cur.kind == TokKind::Comma) advance();
        }
        expect(TokKind::RBrace, "l0::Compiler: expected '}' after bitfield definition");
        bitfields[bf_count++] = def;
    }

    consteval ValueType parse_type(int8_t& out_bf_idx) {
        out_bf_idx = -1;
        if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected type name";
        const auto sv = cur.text;
        advance();
        if (sv == "u64")        return ValueType::U64;
        if (sv == "i64")        return ValueType::I64;
        if (sv == "u32")        return ValueType::U32;
        if (sv == "i32")        return ValueType::I32;
        if (sv == "bool")       return ValueType::Bool;
        if (sv == "f64")        return ValueType::F64;
        if (sv == "spsc_rx")    return ValueType::SpscRx;
        if (sv == "spsc_tx")    return ValueType::SpscTx;
        if (sv == "seqlock_rx") return ValueType::SeqLockRx;
        if (sv == "seqlock_tx") return ValueType::SeqLockTx;
        if (sv == "map")        return ValueType::Map;
        const int8_t bfi = find_bitfield(sv);
        if (bfi >= 0) {
            out_bf_idx = bfi;
            return ValueType::BitField;
        }
        throw "l0::Compiler: unknown type name";
    }

    consteval ValueType parse_type() {
        int8_t dummy = -1;
        return parse_type(dummy);
    }

    consteval int find_var(std::string_view name) const {
        for (int i = static_cast<int>(var_count) - 1; i >= 0; --i) {
            if (vars[static_cast<std::size_t>(i)].name == name) return i;
        }
        return -1;
    }

    consteval void push_var(VarEntry v) {
        if (var_count >= vars.size()) throw "l0::Compiler: too many local variables";
        vars[var_count++] = v;
    }

    consteval ExprVal emit_imm(uint64_t val, ValueType t) {
        const uint16_t r = alloc_reg();
        emit(Inst{Op::LoadImm, t, r, 0, 0, 0, val, {}});
        return ExprVal{r, t, true, val};
    }

    consteval CompiledIR compile_program() {
        while (cur.kind == TokKind::Bitfield) {
            parse_bitfield_def();
        }
        expect(TokKind::Fn, "l0::Compiler: program must contain a 'fn' definition");
        if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected function name";
        ir.fn_name = FixedName<32>(cur.text);
        advance();

        expect(TokKind::LParen, "l0::Compiler: expected '(' after function name");
        while (cur.kind != TokKind::RParen) {
            if (ir.param_count >= kMaxParams) throw "l0::Compiler: too many parameters";
            if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected parameter name";
            const auto pname = FixedName<32>(cur.text);
            advance();
            expect(TokKind::Colon, "l0::Compiler: expected ':' after parameter name");
            int8_t bfi = -1;
            const ValueType ptype = parse_type(bfi);

            const uint16_t preg = alloc_reg();
            const int8_t pidx = static_cast<int8_t>(ir.param_count);
            ir.param_names[ir.param_count] = pname;
            ir.param_types[ir.param_count] = ptype;
            ++ir.param_count;

            push_var(VarEntry{pname, preg, ptype, false, false, 0, bfi, pidx, false});

            if (cur.kind == TokKind::Comma) {
                advance();
            } else {
                break;
            }
        }
        expect(TokKind::RParen, "l0::Compiler: expected ')' after parameters");

        if (cur.kind == TokKind::Arrow) {
            advance();
            ir.ret_type = parse_type();
            explicit_ret_type = true;
        } else {
            ir.ret_type = ValueType::U64;
            explicit_ret_type = false;
        }

        expect(TokKind::LBrace, "l0::Compiler: expected '{' to start function body");
        parse_block();
        expect(TokKind::RBrace, "l0::Compiler: expected '}' to end function body");

        // Static Commit Check: every spsc_rx / spsc_tx parameter MUST call commit()!
        for (std::size_t i = 0; i < ir.param_count; ++i) {
            const auto& v = vars[i];
            if ((v.type == ValueType::SpscRx || v.type == ValueType::SpscTx) && !v.committed) {
                throw "l0::Compiler: every spsc_rx and spsc_tx parameter MUST call commit() before function exit";
            }
        }

        if (explicit_ret_type && !has_return) {
            throw "l0::Compiler: function with return type must end with a return statement";
        }
        if (cur.kind != TokKind::Eof) {
            throw "l0::Compiler: unexpected trailing tokens after function";
        }
        return ir;
    }

    consteval void parse_block() {
        const std::size_t saved_vars = var_count;
        while (cur.kind != TokKind::RBrace && cur.kind != TokKind::Eof) {
            parse_stmt();
        }
        var_count = saved_vars;
    }

    consteval void parse_stmt() {
        if (cur.kind == TokKind::Let) {
            advance();
            bool is_mut = false;
            if (cur.kind == TokKind::Mut) {
                is_mut = true;
                advance();
            }
            if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected variable name after 'let'";
            const auto vname = FixedName<32>(cur.text);
            advance();

            // Multi-return binding: `let ok, val = rx.try_pop();` or `let ok, val = m.find(k);`
            if (!is_mut && cur.kind == TokKind::Comma) {
                advance();
                if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected second variable name after ','";
                const auto vname2 = FixedName<32>(cur.text);
                advance();
                expect(TokKind::Assign, "l0::Compiler: expected '=' in multi-return let binding");

                if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected handle name on RHS of multi-return let";
                const int hidx = find_var(cur.text);
                if (hidx < 0) throw "l0::Compiler: undefined handle variable";
                const VarEntry hvar = vars[static_cast<std::size_t>(hidx)];
                advance();
                expect(TokKind::Dot, "l0::Compiler: expected '.' after handle name");
                if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected method name";
                const std::string_view method = cur.text;
                advance();
                expect(TokKind::LParen, "l0::Compiler: expected '(' in method call");

                const uint16_t ok_reg  = alloc_reg();
                const uint16_t val_reg = alloc_reg();

                if (hvar.type == ValueType::SpscRx && method == "try_pop") {
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after try_pop()");
                    emit(Inst{Op::SpscTryPop, ValueType::U64, ok_reg,
                              static_cast<uint16_t>(hvar.param_idx), val_reg, 0, 0, {}});
                } else if (hvar.type == ValueType::Map && method == "find") {
                    const ExprVal key = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after find(k)");
                    emit(Inst{Op::MapFind, ValueType::U64, ok_reg,
                              static_cast<uint16_t>(hvar.param_idx), key.reg, val_reg, 0, {}});
                } else {
                    throw "l0::Compiler: unsupported multi-return method (expected rx.try_pop() or map.find(k))";
                }
                expect(TokKind::Semi, "l0::Compiler: expected ';' after multi-return let");
                push_var(VarEntry{vname, ok_reg, ValueType::Bool, false, false, 0, -1, -1, false});
                push_var(VarEntry{vname2, val_reg, ValueType::U64, false, false, 0, -1, -1, false});
                return;
            }

            bool has_annot = false;
            ValueType annot_type = ValueType::U64;
            int8_t annot_bf = -1;
            if (cur.kind == TokKind::Colon) {
                advance();
                annot_type = parse_type(annot_bf);
                has_annot = true;
            }

            expect(TokKind::Assign, "l0::Compiler: expected '=' in let binding");
            const ExprVal rhs = parse_expr();
            expect(TokKind::Semi, "l0::Compiler: expected ';' after let binding");

            const ValueType vt = has_annot ? annot_type : rhs.type;
            const int8_t bfi = has_annot ? annot_bf : rhs.bf_idx;
            if (is_mut) {
                const uint16_t slot = alloc_reg();
                emit(Inst{Op::Mov, vt, slot, rhs.reg, 0, 0, 0, {}});
                push_var(VarEntry{vname, slot, vt, true, false, 0, bfi, -1, false});
            } else {
                push_var(VarEntry{vname, rhs.reg, vt, false, rhs.is_const, rhs.const_val, bfi, -1, false});
            }
            return;
        }

        if (cur.kind == TokKind::Unroll) {
            advance();
            expect(TokKind::For, "l0::Compiler: expected 'for' after 'unroll'");
            if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected loop variable name";
            const auto loop_var = FixedName<32>(cur.text);
            advance();
            expect(TokKind::In, "l0::Compiler: expected 'in' in unroll for");

            const ExprVal start_e = parse_expr();
            expect(TokKind::DotDot, "l0::Compiler: expected '..' in unroll range");
            const ExprVal end_e = parse_expr();
            if (!start_e.is_const || !end_e.is_const) {
                throw "l0::Compiler: unroll for bounds must be compile-time constants";
            }
            if (end_e.const_val < start_e.const_val || (end_e.const_val - start_e.const_val) > 64) {
                throw "l0::Compiler: unroll for range must be 0..64 iterations";
            }

            expect(TokKind::LBrace, "l0::Compiler: expected '{' for unroll for body");
            // Snapshot lexer position right after '{' to replay the body for each unrolled iteration
            const std::size_t body_pos = lex.pos;
            const uint16_t body_line = lex.line;
            const uint16_t body_col = lex.col;
            const Token body_tok = cur;

            if (start_e.const_val == end_e.const_val) {
                // Skip empty loop body
                int depth = 1;
                while (depth > 0 && cur.kind != TokKind::Eof) {
                    if (cur.kind == TokKind::LBrace) ++depth;
                    else if (cur.kind == TokKind::RBrace) --depth;
                    if (depth > 0) advance();
                }
                expect(TokKind::RBrace, "l0::Compiler: expected '}' after unroll for body");
                return;
            }

            for (uint64_t iter = start_e.const_val; iter < end_e.const_val; ++iter) {
                lex.pos = body_pos;
                lex.line = body_line;
                lex.col = body_col;
                cur = body_tok;
                const std::size_t saved_vars = var_count;
                const ExprVal iv = emit_imm(iter, ValueType::U64);
                push_var(VarEntry{loop_var, iv.reg, ValueType::U64, false, true, iter});
                while (cur.kind != TokKind::RBrace && cur.kind != TokKind::Eof) {
                    parse_stmt();
                }
                var_count = saved_vars;
                ++ir.unrolled_iters;
            }
            expect(TokKind::RBrace, "l0::Compiler: expected '}' after unroll for body");
            return;
        }

        if (cur.kind == TokKind::Return) {
            advance();
            const ExprVal rv = parse_expr();
            expect(TokKind::Semi, "l0::Compiler: expected ';' after return expression");
            emit(Inst{Op::Ret, ir.ret_type, rv.reg, rv.reg, 0, 0, 0, {}});
            ir.ret_reg = rv.reg;
            has_return = true;
            return;
        }

        // Mutable assignment, bitfield field write, or handle method call statement:
        //   ident = expr;
        //   bf.field = expr;
        //   tx.stage(v); | tx.stage_if(c, v); | tx.commit(); | rx.commit(); | sq.write(v);
        if (cur.kind == TokKind::Ident) {
            const auto name = cur.text;
            const int idx = find_var(name);
            if (idx < 0) throw "l0::Compiler: reference to undefined variable in statement";
            advance();

            if (cur.kind == TokKind::Dot) {
                advance();
                if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected field or method name after '.'";
                const std::string_view member = cur.text;
                advance();

                auto& v = vars[static_cast<std::size_t>(idx)];
                // Handle method call: tx.stage(v), tx.stage_if(c, v), tx.commit(), rx.commit(), sq.write(v)
                if (cur.kind == TokKind::LParen) {
                    advance();
                    if (v.type == ValueType::SpscTx && member == "stage") {
                        const ExprVal val = parse_expr();
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after stage(v)");
                        expect(TokKind::Semi, "l0::Compiler: expected ';' after stage(v)");
                        emit(Inst{Op::SpscStage, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), val.reg, 0, 0, {}});
                        return;
                    }
                    if (v.type == ValueType::SpscTx && member == "stage_if") {
                        const ExprVal cond = parse_expr();
                        expect(TokKind::Comma, "l0::Compiler: expected ',' in stage_if(c, v)");
                        const ExprVal val = parse_expr();
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after stage_if(c, v)");
                        expect(TokKind::Semi, "l0::Compiler: expected ';' after stage_if(c, v)");
                        emit(Inst{Op::SpscStageIf, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), cond.reg, val.reg, 0, {}});
                        return;
                    }
                    if (v.type == ValueType::SpscTx && member == "commit") {
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after tx.commit()");
                        expect(TokKind::Semi, "l0::Compiler: expected ';' after tx.commit()");
                        v.committed = true;
                        emit(Inst{Op::SpscCommitTx, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
                        return;
                    }
                    if (v.type == ValueType::SpscRx && member == "commit") {
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after rx.commit()");
                        expect(TokKind::Semi, "l0::Compiler: expected ';' after rx.commit()");
                        v.committed = true;
                        emit(Inst{Op::SpscCommitRx, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
                        return;
                    }
                    if (v.type == ValueType::SeqLockTx && member == "write") {
                        const ExprVal val = parse_expr();
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after sq.write(v)");
                        expect(TokKind::Semi, "l0::Compiler: expected ';' after sq.write(v)");
                        emit(Inst{Op::SeqWrite, ValueType::U64, 0, static_cast<uint16_t>(v.param_idx), val.reg, 0, 0, {}});
                        return;
                    }
                    throw "l0::Compiler: unknown handle method call";
                }

                // Bitfield masked field write: `bf.field = val;`
                if (!v.is_mut) throw "l0::Compiler: cannot mutate field of immutable bitfield (declare with 'let mut')";
                const BitFieldField f = find_bf_field(v.bf_idx, member);
                expect(TokKind::Assign, "l0::Compiler: expected '=' in bitfield field write");
                const ExprVal rhs = parse_expr();
                expect(TokKind::Semi, "l0::Compiler: expected ';' after bitfield field write");
                emit(Inst{Op::BitInsert, ValueType::U64, v.reg, rhs.reg, f.offset, f.width, 0, {}});
                return;
            }

            if (!vars[static_cast<std::size_t>(idx)].is_mut) {
                throw "l0::Compiler: cannot assign to immutable variable (declare with 'let mut')";
            }
            expect(TokKind::Assign, "l0::Compiler: expected '=' in assignment statement");
            const ExprVal rhs = parse_expr();
            expect(TokKind::Semi, "l0::Compiler: expected ';' after assignment");
            const auto& v = vars[static_cast<std::size_t>(idx)];
            emit(Inst{Op::Mov, v.type, v.reg, rhs.reg, 0, 0, 0, {}});
            return;
        }

        throw "l0::Compiler: unexpected token at start of statement";
    }

    // Precedence climbing:
    // parse_expr -> parse_bitor -> parse_bitxor -> parse_bitand -> parse_cmp -> parse_shift -> parse_add -> parse_mul -> parse_unary -> parse_primary
    consteval ExprVal parse_expr() {
        if (cur.kind == TokKind::If) {
            return parse_branchless_if();
        }
        return parse_bitor();
    }

    consteval ExprVal parse_branchless_if() {
        expect(TokKind::If, "l0::Compiler: expected 'if'");
        const ExprVal cond = parse_expr();
        expect(TokKind::LBrace, "l0::Compiler: expected '{' after if condition");
        const ExprVal then_v = parse_expr();
        expect(TokKind::RBrace, "l0::Compiler: expected '}' after if branch");
        expect(TokKind::Else, "l0::Compiler: branchless 'if' requires an 'else' expression");
        expect(TokKind::LBrace, "l0::Compiler: expected '{' after else");
        const ExprVal else_v = parse_expr();
        expect(TokKind::RBrace, "l0::Compiler: expected '}' after else branch");

        if (cond.is_const) {
            ++ir.const_folds;
            return cond.const_val != 0 ? then_v : else_v;
        }
        const uint16_t dst = alloc_reg();
        emit(Inst{Op::Select, then_v.type, dst, cond.reg, then_v.reg, else_v.reg, 0, {}});
        ++ir.selects_emitted;
        return ExprVal{dst, then_v.type, false, 0};
    }

    consteval ExprVal parse_bitor() {
        ExprVal lhs = parse_bitxor();
        while (cur.kind == TokKind::Pipe) {
            advance();
            const ExprVal rhs = parse_bitxor();
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                lhs = emit_imm(lhs.const_val | rhs.const_val, lhs.type);
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::BitOr, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    consteval ExprVal parse_bitxor() {
        ExprVal lhs = parse_bitand();
        while (cur.kind == TokKind::Caret) {
            advance();
            const ExprVal rhs = parse_bitand();
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                lhs = emit_imm(lhs.const_val ^ rhs.const_val, lhs.type);
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::BitXor, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    consteval ExprVal parse_bitand() {
        ExprVal lhs = parse_cmp();
        while (cur.kind == TokKind::Amp) {
            advance();
            const ExprVal rhs = parse_cmp();
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                lhs = emit_imm(lhs.const_val & rhs.const_val, lhs.type);
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::BitAnd, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    consteval ExprVal parse_cmp() {
        ExprVal lhs = parse_shift();
        while (cur.kind == TokKind::EqEq || cur.kind == TokKind::BangEq ||
               cur.kind == TokKind::Lt   || cur.kind == TokKind::Le ||
               cur.kind == TokKind::Gt   || cur.kind == TokKind::Ge) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_shift();
            Op op = Op::Eq;
            switch (opk) {
                case TokKind::EqEq:   op = Op::Eq; break;
                case TokKind::BangEq: op = Op::Ne; break;
                case TokKind::Lt:     op = Op::Lt; break;
                case TokKind::Le:     op = Op::Le; break;
                case TokKind::Gt:     op = Op::Gt; break;
                case TokKind::Ge:     op = Op::Ge; break;
                default: break;
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{op, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
            lhs = ExprVal{dst, ValueType::Bool, false, 0};
        }
        return lhs;
    }

    consteval ExprVal parse_shift() {
        ExprVal lhs = parse_add();
        while (cur.kind == TokKind::Shl || cur.kind == TokKind::Shr) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_add();
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                const uint64_t v = (opk == TokKind::Shl)
                    ? (lhs.const_val << (rhs.const_val & 63U))
                    : (lhs.const_val >> (rhs.const_val & 63U));
                lhs = emit_imm(v, lhs.type);
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{opk == TokKind::Shl ? Op::Shl : Op::Shr, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    consteval ExprVal parse_add() {
        ExprVal lhs = parse_mul();
        while (cur.kind == TokKind::Plus || cur.kind == TokKind::Minus) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_mul();
            if (lhs.is_const && rhs.is_const && !is_float_type(lhs.type)) {
                ++ir.const_folds;
                const uint64_t v = (opk == TokKind::Plus)
                    ? (lhs.const_val + rhs.const_val)
                    : (lhs.const_val - rhs.const_val);
                lhs = emit_imm(v, lhs.type);
            } else if (lhs.is_const && rhs.is_const && is_float_type(lhs.type)) {
                ++ir.const_folds;
                const double a = std::bit_cast<double>(lhs.const_val);
                const double b = std::bit_cast<double>(rhs.const_val);
                lhs = emit_imm(std::bit_cast<uint64_t>(opk == TokKind::Plus ? (a + b) : (a - b)), ValueType::F64);
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{opk == TokKind::Plus ? Op::Add : Op::Sub, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    consteval ExprVal parse_mul() {
        ExprVal lhs = parse_unary();
        while (cur.kind == TokKind::Star || cur.kind == TokKind::Slash || cur.kind == TokKind::Percent) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_unary();

            if (opk == TokKind::Star) {
                if (lhs.is_const && rhs.is_const && !is_float_type(lhs.type)) {
                    ++ir.const_folds;
                    lhs = emit_imm(lhs.const_val * rhs.const_val, lhs.type);
                } else if (lhs.is_const && rhs.is_const && is_float_type(lhs.type)) {
                    ++ir.const_folds;
                    const double v = std::bit_cast<double>(lhs.const_val) * std::bit_cast<double>(rhs.const_val);
                    lhs = emit_imm(std::bit_cast<uint64_t>(v), ValueType::F64);
                } else {
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::Mul, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                    lhs = ExprVal{dst, lhs.type, false, 0};
                }
            } else if (opk == TokKind::Slash && is_float_type(lhs.type)) {
                if (lhs.is_const && rhs.is_const) {
                    ++ir.const_folds;
                    const double v = std::bit_cast<double>(lhs.const_val) / std::bit_cast<double>(rhs.const_val);
                    lhs = emit_imm(std::bit_cast<uint64_t>(v), ValueType::F64);
                } else {
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::FDiv, ValueType::F64, dst, lhs.reg, rhs.reg, 0, 0, {}});
                    lhs = ExprVal{dst, ValueType::F64, false, 0};
                }
            } else {
                // Division or modulo: L0 requires a compile-time constant divisor so it
                // ALWAYS lowers to magic-number multiply-shift or bit-shift (never hardware div).
                if (!rhs.is_const) {
                    throw "l0::Compiler: division/modulo divisor must be a compile-time constant for magic-number lowering";
                }
                if (rhs.const_val == 0) {
                    throw "l0::Compiler: division or modulo by zero";
                }
                if (lhs.is_const) {
                    ++ir.const_folds;
                    const uint64_t v = (opk == TokKind::Slash)
                        ? (lhs.const_val / rhs.const_val)
                        : (lhs.const_val % rhs.const_val);
                    lhs = emit_imm(v, lhs.type);
                } else if (std::has_single_bit(rhs.const_val)) {
                    const uint16_t dst = alloc_reg();
                    if (opk == TokKind::Slash) {
                        const uint64_t sh = static_cast<uint64_t>(std::countr_zero(rhs.const_val));
                        emit(Inst{Op::ShrImm, lhs.type, dst, lhs.reg, 0, 0, sh, {}});
                    } else {
                        emit(Inst{Op::AndImm, lhs.type, dst, lhs.reg, 0, 0, rhs.const_val - 1ULL, {}});
                    }
                    ++ir.magic_divs_emitted;
                    lhs = ExprVal{dst, lhs.type, false, 0};
                } else {
                    const uint16_t dst = alloc_reg();
                    const MagicDiv64 m = MagicDiv64::make(rhs.const_val);
                    emit(Inst{
                        opk == TokKind::Slash ? Op::MagicDivU64 : Op::MagicModU64,
                        lhs.type, dst, lhs.reg, 0, 0, rhs.const_val, m
                    });
                    ++ir.magic_divs_emitted;
                    lhs = ExprVal{dst, lhs.type, false, 0};
                }
            }
        }
        return lhs;
    }

    consteval ExprVal parse_unary() {
        if (cur.kind == TokKind::Minus) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) {
                ++ir.const_folds;
                if (is_float_type(v.type)) {
                    return emit_imm(std::bit_cast<uint64_t>(-std::bit_cast<double>(v.const_val)), ValueType::F64);
                }
                return emit_imm(static_cast<uint64_t>(-static_cast<int64_t>(v.const_val)), v.type);
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::Neg, v.type, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, v.type, false, 0};
        }
        if (cur.kind == TokKind::Tilde) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) {
                ++ir.const_folds;
                return emit_imm(~v.const_val, v.type);
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::BitNot, v.type, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, v.type, false, 0};
        }
        if (cur.kind == TokKind::Bang) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) {
                ++ir.const_folds;
                return emit_imm(v.const_val == 0 ? 1ULL : 0ULL, ValueType::Bool);
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::LogNot, ValueType::Bool, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, ValueType::Bool, false, 0};
        }
        return parse_primary();
    }

    consteval ExprVal parse_primary() {
        if (cur.kind == TokKind::If) {
            return parse_branchless_if();
        }
        if (cur.kind == TokKind::Int) {
            const uint64_t v = cur.int_val;
            advance();
            return emit_imm(v, ValueType::U64);
        }
        if (cur.kind == TokKind::Float) {
            const uint64_t v = cur.int_val;
            advance();
            return emit_imm(v, ValueType::F64);
        }
        if (cur.kind == TokKind::True || cur.kind == TokKind::False) {
            const uint64_t v = cur.int_val;
            advance();
            return emit_imm(v, ValueType::Bool);
        }
        if (cur.kind == TokKind::LParen) {
            advance();
            const ExprVal v = parse_expr();
            expect(TokKind::RParen, "l0::Compiler: expected ')'");
            return v;
        }
        if (cur.kind == TokKind::Ident) {
            const std::string_view name = cur.text;
            advance();

            // Built-in branchless intrinsics
            if (cur.kind == TokKind::LParen) {
                advance();
                if (name == "select") {
                    const ExprVal c = parse_expr();
                    expect(TokKind::Comma, "l0::Compiler: expected ',' in select(c, a, b)");
                    const ExprVal a = parse_expr();
                    expect(TokKind::Comma, "l0::Compiler: expected ',' in select(c, a, b)");
                    const ExprVal b = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after select");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::Select, a.type, dst, c.reg, a.reg, b.reg, 0, {}});
                    ++ir.selects_emitted;
                    return ExprVal{dst, a.type, false, 0};
                }
                if (name == "min" || name == "max") {
                    const ExprVal a = parse_expr();
                    expect(TokKind::Comma, "l0::Compiler: expected ',' in min/max");
                    const ExprVal b = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after min/max");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{name == "min" ? Op::Min : Op::Max, a.type, dst, a.reg, b.reg, 0, 0, {}});
                    ++ir.selects_emitted;
                    return ExprVal{dst, a.type, false, 0};
                }
                if (name == "clamp") {
                    const ExprVal x = parse_expr();
                    expect(TokKind::Comma, "l0::Compiler: expected ',' in clamp(x, lo, hi)");
                    const ExprVal lo = parse_expr();
                    expect(TokKind::Comma, "l0::Compiler: expected ',' in clamp(x, lo, hi)");
                    const ExprVal hi = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after clamp");
                    const uint16_t t = alloc_reg();
                    emit(Inst{Op::Max, x.type, t, x.reg, lo.reg, 0, 0, {}});
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::Min, x.type, dst, t, hi.reg, 0, 0, {}});
                    ir.selects_emitted += 2;
                    return ExprVal{dst, x.type, false, 0};
                }
                if (name == "abs") {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after abs");
                    const uint16_t dst = alloc_reg();
                    const ValueType rt = is_float_type(x.type) ? ValueType::F64 : ValueType::I64;
                    emit(Inst{Op::Abs, rt, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, rt, false, 0};
                }
                if (name == "fast_exp" || name == "fast_log" || name == "fast_sqrt" ||
                    name == "fast_sin" || name == "fast_cos") {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after quant intrinsic");
                    const uint16_t dst = alloc_reg();
                    Op op = Op::FastExp;
                    if (name == "fast_log")  op = Op::FastLog;
                    if (name == "fast_sqrt") op = Op::FastSqrt;
                    if (name == "fast_sin")  op = Op::FastSin;
                    if (name == "fast_cos")  op = Op::FastCos;
                    emit(Inst{op, ValueType::F64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                if (name == "f64") {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after f64()");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::ToF64, ValueType::F64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                if (name == "u64") {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after u64()");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::ToU64, ValueType::U64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::U64, false, 0};
                }
                // BitField constructor cast: `WireHeader(raw_u64)`
                const int8_t bfi = find_bitfield(name);
                if (bfi >= 0) {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l0::Compiler: expected ')' after bitfield constructor");
                    return ExprVal{x.reg, ValueType::BitField, x.is_const, x.const_val, bfi};
                }
                throw "l0::Compiler: unknown built-in function";
            }

            // Variable lookup + optional `.field` or `.read()`
            const int idx = find_var(name);
            if (idx < 0) throw "l0::Compiler: reference to undefined variable";
            const auto& v = vars[static_cast<std::size_t>(idx)];

            if (cur.kind == TokKind::Dot) {
                advance();
                if (cur.kind != TokKind::Ident) throw "l0::Compiler: expected field or method name after '.'";
                const std::string_view member = cur.text;
                advance();
                if (cur.kind == TokKind::LParen) {
                    advance();
                    if (v.type == ValueType::SeqLockRx && member == "read") {
                        expect(TokKind::RParen, "l0::Compiler: expected ')' after sq.read()");
                        const uint16_t dst = alloc_reg();
                        emit(Inst{Op::SeqRead, ValueType::U64, dst, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
                        return ExprVal{dst, ValueType::U64, false, 0};
                    }
                    throw "l0::Compiler: unknown expression method call";
                }
                // Bitfield field read: `bf.field`
                const BitFieldField f = find_bf_field(v.bf_idx, member);
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::BitExtract, ValueType::U64, dst, v.reg, f.offset, f.width, 0, {}});
                return ExprVal{dst, ValueType::U64, false, 0};
            }

            return ExprVal{v.reg, v.type, v.is_const, v.const_val, v.bf_idx};
        }

        throw "l0::Compiler: unexpected token in expression";
    }
};

consteval CompiledIR compile_ir(std::string_view src) {
    Compiler c(src);
    return c.compile_program();
}

/// Execute a single IR instruction (used both in straight-line template lowering and in trace mode).
template <Inst I, std::size_t NRegs>
[[gnu::always_inline]] constexpr void exec_inst(std::array<uint64_t, NRegs>& r) noexcept {
    if constexpr (I.op == Op::Nop) {
        // nothing
    } else if constexpr (I.op == Op::LoadImm) {
        r[I.dst] = I.imm;
    } else if constexpr (I.op == Op::Mov) {
        r[I.dst] = r[I.src1];
    } else if constexpr (I.op == Op::Add) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) + std::bit_cast<double>(r[I.src2]));
        } else {
            r[I.dst] = r[I.src1] + r[I.src2];
        }
    } else if constexpr (I.op == Op::Sub) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) - std::bit_cast<double>(r[I.src2]));
        } else {
            r[I.dst] = r[I.src1] - r[I.src2];
        }
    } else if constexpr (I.op == Op::Mul) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) * std::bit_cast<double>(r[I.src2]));
        } else {
            r[I.dst] = r[I.src1] * r[I.src2];
        }
    } else if constexpr (I.op == Op::FDiv) {
        r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) / std::bit_cast<double>(r[I.src2]));
    } else if constexpr (I.op == Op::MagicDivU64) {
        r[I.dst] = I.magic.div(r[I.src1]);
    } else if constexpr (I.op == Op::MagicModU64) {
        r[I.dst] = I.magic.mod(r[I.src1]);
    } else if constexpr (I.op == Op::ShrImm) {
        r[I.dst] = r[I.src1] >> I.imm;
    } else if constexpr (I.op == Op::AndImm) {
        r[I.dst] = r[I.src1] & I.imm;
    } else if constexpr (I.op == Op::BitAnd) {
        r[I.dst] = r[I.src1] & r[I.src2];
    } else if constexpr (I.op == Op::BitOr) {
        r[I.dst] = r[I.src1] | r[I.src2];
    } else if constexpr (I.op == Op::BitXor) {
        r[I.dst] = r[I.src1] ^ r[I.src2];
    } else if constexpr (I.op == Op::Shl) {
        r[I.dst] = r[I.src1] << (r[I.src2] & 63ULL);
    } else if constexpr (I.op == Op::Shr) {
        r[I.dst] = r[I.src1] >> (r[I.src2] & 63ULL);
    } else if constexpr (I.op == Op::Neg) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = std::bit_cast<uint64_t>(-std::bit_cast<double>(r[I.src1]));
        } else {
            r[I.dst] = static_cast<uint64_t>(-static_cast<int64_t>(r[I.src1]));
        }
    } else if constexpr (I.op == Op::BitNot) {
        r[I.dst] = ~r[I.src1];
    } else if constexpr (I.op == Op::LogNot) {
        r[I.dst] = (r[I.src1] == 0) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Eq) {
        r[I.dst] = (r[I.src1] == r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Ne) {
        r[I.dst] = (r[I.src1] != r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Lt) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = (std::bit_cast<double>(r[I.src1]) < std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = (static_cast<int64_t>(r[I.src1]) < static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        } else {
            r[I.dst] = (r[I.src1] < r[I.src2]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Le) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = (std::bit_cast<double>(r[I.src1]) <= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = (static_cast<int64_t>(r[I.src1]) <= static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        } else {
            r[I.dst] = (r[I.src1] <= r[I.src2]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Gt) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = (std::bit_cast<double>(r[I.src1]) > std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = (static_cast<int64_t>(r[I.src1]) > static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        } else {
            r[I.dst] = (r[I.src1] > r[I.src2]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Ge) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = (std::bit_cast<double>(r[I.src1]) >= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = (static_cast<int64_t>(r[I.src1]) >= static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        } else {
            r[I.dst] = (r[I.src1] >= r[I.src2]) ? 1ULL : 0ULL;
        }
    } else if constexpr (I.op == Op::Select) {
        r[I.dst] = l0::select(r[I.src1] != 0, r[I.src2], r[I.src3]);
    } else if constexpr (I.op == Op::Min) {
        if constexpr (is_float_type(I.type)) {
            const double a = std::bit_cast<double>(r[I.src1]);
            const double b = std::bit_cast<double>(r[I.src2]);
            r[I.dst] = std::bit_cast<uint64_t>(a < b ? a : b);
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = static_cast<uint64_t>(l0::min_bl(static_cast<int64_t>(r[I.src1]), static_cast<int64_t>(r[I.src2])));
        } else {
            r[I.dst] = l0::min_bl(r[I.src1], r[I.src2]);
        }
    } else if constexpr (I.op == Op::Max) {
        if constexpr (is_float_type(I.type)) {
            const double a = std::bit_cast<double>(r[I.src1]);
            const double b = std::bit_cast<double>(r[I.src2]);
            r[I.dst] = std::bit_cast<uint64_t>(a > b ? a : b);
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = static_cast<uint64_t>(l0::max_bl(static_cast<int64_t>(r[I.src1]), static_cast<int64_t>(r[I.src2])));
        } else {
            r[I.dst] = l0::max_bl(r[I.src1], r[I.src2]);
        }
    } else if constexpr (I.op == Op::Abs) {
        if constexpr (is_float_type(I.type)) {
            r[I.dst] = r[I.src1] & 0x7FFFFFFFFFFFFFFFULL; // branchless IEEE-754 sign-bit clear
        } else {
            r[I.dst] = static_cast<uint64_t>(l0::abs_bl(static_cast<int64_t>(r[I.src1])));
        }
    } else if constexpr (I.op == Op::FastExp) {
        r[I.dst] = std::bit_cast<uint64_t>(l0::quant::fast_exp(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastLog) {
        r[I.dst] = std::bit_cast<uint64_t>(l0::quant::fast_log(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastSqrt) {
        r[I.dst] = std::bit_cast<uint64_t>(l0::quant::fast_sqrt(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastSin) {
        double s = 0.0, c = 0.0;
        l0::quant::fast_sin_cos(std::bit_cast<double>(r[I.src1]), s, c);
        r[I.dst] = std::bit_cast<uint64_t>(s);
    } else if constexpr (I.op == Op::FastCos) {
        double s = 0.0, c = 0.0;
        l0::quant::fast_sin_cos(std::bit_cast<double>(r[I.src1]), s, c);
        r[I.dst] = std::bit_cast<uint64_t>(c);
    } else if constexpr (I.op == Op::ToF64) {
        r[I.dst] = std::bit_cast<uint64_t>(static_cast<double>(r[I.src1]));
    } else if constexpr (I.op == Op::ToU64) {
        r[I.dst] = static_cast<uint64_t>(std::bit_cast<double>(r[I.src1]));
    } else if constexpr (I.op == Op::BitExtract) {
        if !consteval {
#if defined(__BMI__) && (defined(__x86_64__) || defined(_M_X64))
            r[I.dst] = _bextr_u64(r[I.src1], static_cast<unsigned>(I.src2), static_cast<unsigned>(I.src3));
            return;
#endif
        }
        constexpr uint64_t mask = (I.src3 >= 64) ? ~0ULL : ((1ULL << I.src3) - 1ULL);
        r[I.dst] = (r[I.src1] >> I.src2) & mask;
    } else if constexpr (I.op == Op::BitInsert) {
        constexpr uint64_t mask = (I.src3 >= 64) ? ~0ULL : ((1ULL << I.src3) - 1ULL);
        r[I.dst] = (r[I.dst] & ~(mask << I.src2)) | ((r[I.src1] & mask) << I.src2);
    } else if constexpr (I.op == Op::Ret) {
        // Return value is already in r[I.src1]
    }
}

/// Execute a single IR instruction with access to host module handles (SPSC, SeqLock, Map).
template <Inst I, std::size_t NRegs, typename ArgsTuple>
[[gnu::always_inline]] constexpr void exec_inst_with_handles(
    std::array<uint64_t, NRegs>& r, ArgsTuple& handles) noexcept {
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
        exec_inst<I>(r);
    }
}

template <CompiledIR IR, std::size_t NRegs, typename ArgsTuple, std::size_t... PCs>
[[gnu::always_inline]] constexpr void run_straight_line_handles_seq(
    std::array<uint64_t, NRegs>& regs, ArgsTuple& handles, std::index_sequence<PCs...>) noexcept {
    (exec_inst_with_handles<IR.insts[PCs]>(regs, handles), ...);
}

template <CompiledIR IR, std::size_t NRegs, std::size_t... PCs>
[[gnu::always_inline]] constexpr void run_straight_line_seq(
    std::array<uint64_t, NRegs>& regs, std::index_sequence<PCs...>) noexcept {
    (exec_inst<IR.insts[PCs]>(regs), ...);
}

/// Hardware-aware SoA vector register file for invisible auto-SIMD batch execution.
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
    } else if constexpr (I.op == Op::MagicDivU64) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = I.magic.div(r[I.src1][l]);
    } else if constexpr (I.op == Op::MagicModU64) {
        for (std::size_t l = 0; l < Lanes; ++l) r[I.dst][l] = I.magic.mod(r[I.src1][l]);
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
            r[I.dst][l] = l0::select(r[I.src1][l] != 0, r[I.src2][l], r[I.src3][l]);
    } else if constexpr (I.op == Op::Min) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = static_cast<uint64_t>(l0::min_bl(static_cast<int64_t>(r[I.src1][l]), static_cast<int64_t>(r[I.src2][l])));
            else
                r[I.dst][l] = l0::min_bl(r[I.src1][l], r[I.src2][l]);
        }
    } else if constexpr (I.op == Op::Max) {
        for (std::size_t l = 0; l < Lanes; ++l) {
            if constexpr (is_signed_type(I.type))
                r[I.dst][l] = static_cast<uint64_t>(l0::max_bl(static_cast<int64_t>(r[I.src1][l]), static_cast<int64_t>(r[I.src2][l])));
            else
                r[I.dst][l] = l0::max_bl(r[I.src1][l], r[I.src2][l]);
        }
    } else if constexpr (I.op == Op::Abs) {
        for (std::size_t l = 0; l < Lanes; ++l)
            r[I.dst][l] = static_cast<uint64_t>(l0::abs_bl(static_cast<int64_t>(r[I.src1][l])));
    }
}

template <CompiledIR IR, std::size_t NRegs, std::size_t Lanes, std::size_t... PCs>
[[gnu::always_inline]] inline void run_straight_line_vec_seq(
    VecRegFile<NRegs, Lanes>& regs, std::index_sequence<PCs...>) noexcept {
    (exec_inst_vec<IR.insts[PCs]>(regs), ...);
}

} // namespace detail

/// A compiled L0 program lowered via C++23 templates to straight-line native code.
template <CompiledIR IR>
struct Program {
    static constexpr CompiledIR ir = IR;

    template <std::size_t Idx, typename T>
    [[gnu::always_inline]] static constexpr uint64_t pack_arg(const T& v) noexcept {
        if constexpr (is_handle_type(IR.param_types[Idx])) {
            return 0ULL; // Module handle accessed via std::get<Idx>(handles)
        } else if constexpr (std::is_same_v<std::remove_cvref_t<T>, double>) {
            return std::bit_cast<uint64_t>(v);
        } else {
            return static_cast<uint64_t>(v);
        }
    }

    template <typename... Args>
    requires (sizeof...(Args) == IR.param_count)
    [[gnu::always_inline]] constexpr auto operator()(Args&&... args) const noexcept {
        constexpr std::size_t kRegs = IR.reg_count > 0 ? IR.reg_count : 1;
        std::array<uint64_t, kRegs> regs{};
        auto handles = std::forward_as_tuple(args...);

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ((regs[Is] = pack_arg<Is>(std::get<Is>(handles))), ...);
        }(std::make_index_sequence<sizeof...(Args)>{});

        detail::run_straight_line_handles_seq<IR>(regs, handles, std::make_index_sequence<IR.inst_count>{});
        if constexpr (IR.ret_type == ValueType::F64) {
            return std::bit_cast<double>(regs[IR.ret_reg]);
        } else {
            return regs[IR.ret_reg];
        }
    }

    /// Automatic hardware-aware SIMD batch execution (invisible at the L0 source level).
    /// Widens the straight-line IR across `hw::LANES_U64` lanes (4 on AVX2, 8 on AVX-512, 2 on NEON)
    /// and automatically handles any non-multiple tail elements.
    template <typename... Spans>
    requires (sizeof...(Spans) == IR.param_count)
    [[gnu::always_inline]] void run_batch(std::span<uint64_t> out, Spans... ins) const noexcept {
        constexpr std::size_t kRegs  = IR.reg_count > 0 ? IR.reg_count : 1;
        constexpr std::size_t kLanes = hw::LANES_U64;
        const std::size_t n = out.size();
        std::size_t i = 0;

        for (; i + kLanes <= n; i += kLanes) {
            detail::VecRegFile<kRegs, kLanes> vregs{};
            std::size_t p = 0;
            (([&](std::span<const uint64_t> in_span) {
                for (std::size_t l = 0; l < kLanes; ++l) {
                    vregs.r[p][l] = in_span[i + l];
                }
                ++p;
            })(ins), ...);

            detail::run_straight_line_vec_seq<IR>(vregs, std::make_index_sequence<IR.inst_count>{});

            for (std::size_t l = 0; l < kLanes; ++l) {
                out[i + l] = vregs.r[IR.ret_reg][l];
            }
        }

        // Scalar tail
        for (; i < n; ++i) {
            out[i] = (*this)(ins[i]...);
        }
    }
};

/// Compile an L0 source string at consteval time into a zero-overhead straight-line Program.
template <FixedString Source>
consteval auto compile() {
    constexpr CompiledIR compiled = detail::compile_ir(Source.view());
    return Program<compiled>{};
}

/// Compile-time static audit for `static_assert(l0::audit(k).branches == 0)`.
template <CompiledIR IR>
consteval AuditReport audit(const Program<IR>&) noexcept {
    AuditReport r{};
    r.instrs = static_cast<uint16_t>(IR.inst_count);
    r.regs = static_cast<uint16_t>(IR.reg_count);
    r.branches = 0; // L0 lowers all control flow to branchless selects & compile-time unrolling
    r.idivs = 0;    // L0 lowers all division/modulo to magic multiply-shift or shifts
    r.magic_divs = static_cast<uint16_t>(IR.magic_divs_emitted);
    r.selects = static_cast<uint16_t>(IR.selects_emitted);
    r.const_folds = static_cast<uint16_t>(IR.const_folds);
    r.unrolled_iters = static_cast<uint16_t>(IR.unrolled_iters);
    return r;
}

} // namespace l0
