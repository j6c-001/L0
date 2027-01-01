#pragma once
// L01Q Core Consteval Compiler & Scalar Execution Engine
// Optional backends are discovered automatically via __has_include:
//   - <l01q/magic_div.h>    : compile-time Granlund-Montgomery constant division
//   - <l01q/exec_handles.h> : bitfield + spsc_rx/spsc_tx/seqlock/map handles
//   - <l01q/exec_simd_u64.h>: Program::run_batch(std::span<uint64_t>, ...)
//   - <l01q/exec_simd_f.h>  : native AVX2 SimdF32/SimdF64 float SIMD (via <l01q/batch.h>)

#include <l01q/branchless.h>
#include <l01q/fixed_string.h>
#include <l01q/hw.h>
#include <l01q/ir.h>
#include <l01q/lexer.h>
#include <l01q/quant.h>

#if __has_include(<l01q/compiler_auto_split.h>)
#include <l01q/compiler_auto_split.h>
#define L01Q_HAS_AUTO_SPLIT 1
#else
#define L01Q_HAS_AUTO_SPLIT 0
#endif

#if __has_include(<l01q/exec_handles.h>)
#include <l01q/exec_handles.h>
#define L01Q_HAS_HANDLES 1
#else
#define L01Q_HAS_HANDLES 0
#endif

#if __has_include(<l01q/exec_simd_u64.h>)
#include <l01q/exec_simd_u64.h>
#define L01Q_HAS_SIMD_U64 1
#else
#define L01Q_HAS_SIMD_U64 0
#endif

#if defined(L01Q_MINIMAL)
#  ifndef L01Q_NO_LINALG
#    define L01Q_NO_LINALG
#  endif
#  ifndef L01Q_NO_ANIM
#    define L01Q_NO_ANIM
#  endif
#endif
#if defined(L01Q_NO_LINALG) && !defined(L01Q_NO_ANIM)
#  define L01Q_NO_ANIM
#endif

#if !defined(L01Q_NO_LINALG) && __has_include(<l01q/builtins_linalg.h>)
#include <l01q/builtins_linalg.h>
#define L01Q_HAS_LINALG 1
#else
#define L01Q_HAS_LINALG 0
#endif

#if !defined(L01Q_NO_ANIM) && L01Q_HAS_LINALG && __has_include(<l01q/builtins_anim.h>)
#include <l01q/builtins_anim.h>
#define L01Q_HAS_ANIM 1
#else
#define L01Q_HAS_ANIM 0
#endif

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

namespace l01q {

namespace detail {

struct ExprVal {
    uint16_t reg = 0;
    ValueType type = ValueType::U64;
    bool is_const = false;
    uint64_t const_val = 0;
    int8_t bf_idx = -1;
#if L01Q_HAS_LINALG
    uint8_t vec_len = 0;
    uint8_t mat_dim = 0;
    bool is_dq = false;
    std::array<uint16_t, 16> elem_regs{}; // vec: [0..vec_len-1], mat: [0..dim*dim-1], dq: [0..3]=real [4..7]=dual

    static constexpr ExprVal make_vec(uint8_t n, std::array<uint16_t, 4> r) noexcept {
        ExprVal e{r[0], ValueType::F64, false, 0, -1, n, 0, false, {}};
        for (uint8_t i = 0; i < n; ++i) e.elem_regs[i] = r[i];
        return e;
    }
    static constexpr ExprVal make_mat(uint8_t d, std::array<uint16_t, 16> r) noexcept {
        return ExprVal{r[0], ValueType::F64, false, 0, -1, 0, d, false, r};
    }
    static constexpr ExprVal make_dq(std::array<uint16_t, 16> r) noexcept {
        return ExprVal{r[0], ValueType::F64, false, 0, -1, 0, 0, true, r};
    }
#endif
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
#if L01Q_HAS_LINALG
    uint8_t vec_len = 0;
    uint8_t mat_dim = 0;
    bool is_dq = false;
    std::array<uint16_t, 16> elem_regs{};
#endif
};

struct Compiler {
    Lexer lex;
    Token cur{};
    CompiledIR ir{};
    std::array<VarEntry, 128> vars{};
    std::size_t var_count = 0;
    std::array<BitFieldDef, kMaxBitfields> bitfields{};
    std::size_t bf_count = 0;
    bool has_return = false;
    bool explicit_ret_type = false;
    bool in_fallback = false;
    static constexpr std::size_t kMaxLoopDepth = 8;
    static constexpr std::size_t kMaxBreaksPerLoop = 16;
    std::size_t loop_depth = 0;
    std::array<std::array<std::size_t, kMaxBreaksPerLoop>, kMaxLoopDepth> loop_breaks{};
    std::array<std::size_t, kMaxLoopDepth> loop_break_counts{};

    constexpr explicit Compiler(std::string_view src) : lex{src, 0, 1, 1} {
        cur = lex.next();
    }

    constexpr void advance() { cur = lex.next(); }

    constexpr void expect(TokKind k, const char* msg) {
        if (cur.kind != k) throw msg;
        advance();
    }

    constexpr uint16_t alloc_reg() {
        if (ir.reg_count >= kMaxRegs) {
            throw "l01q::Compiler: exceeded maximum virtual register count";
        }
        return static_cast<uint16_t>(ir.reg_count++);
    }

    constexpr void emit(Inst inst) {
        if (ir.inst_count >= kMaxInsts) {
            throw "l01q::Compiler: exceeded maximum IR instruction count";
        }
        if (inst.line == 0) {
            inst.line = cur.line;
            inst.col = cur.col;
        }
        ir.insts[ir.inst_count++] = inst;
    }

    constexpr uint16_t emit_f64_imm(double val) {
        const uint16_t r = alloc_reg();
        emit(Inst{Op::LoadImm, ValueType::F64, r, 0, 0, 0, std::bit_cast<uint64_t>(val), {}});
        return r;
    }

    constexpr uint16_t emit_fop(Op op, uint16_t s1, uint16_t s2 = 0) {
        const uint16_t r = alloc_reg();
        emit(Inst{op, ValueType::F64, r, s1, s2, 0, 0, {}});
        return r;
    }

    constexpr int8_t find_bitfield(std::string_view name) const {
        for (std::size_t i = 0; i < bf_count; ++i) {
            if (bitfields[i].name == name) return static_cast<int8_t>(i);
        }
        return -1;
    }

    constexpr BitFieldField find_bf_field(int8_t bf_idx, std::string_view fname) const {
        if (bf_idx < 0 || static_cast<std::size_t>(bf_idx) >= bf_count) {
            throw "l01q::Compiler: field access on non-bitfield value";
        }
        const auto& bf = bitfields[static_cast<std::size_t>(bf_idx)];
        for (uint8_t i = 0; i < bf.field_count; ++i) {
            if (bf.fields[i].name == fname) return bf.fields[i];
        }
        throw "l01q::Compiler: unknown bitfield member name";
    }

    constexpr ValueType parse_type(int8_t& out_bf_idx) {
        out_bf_idx = -1;
        if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected type name";
        const auto sv = cur.text;
        advance();
        if (sv == "u64")     return ValueType::U64;
        if (sv == "i64")     return ValueType::I64;
        if (sv == "u32")     return ValueType::U32;
        if (sv == "i32")     return ValueType::I32;
        if (sv == "bool")    return ValueType::Bool;
        if (sv == "f64")     return ValueType::F64;
        if (sv == "in_rec")  return ValueType::InRec;
        if (sv == "out_rec") return ValueType::OutRec;
        if (sv == "lut2d")   return ValueType::Lut2D;
#if L01Q_HAS_HANDLES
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
#endif
        throw "l01q::Compiler: unknown type name";
    }

    constexpr ValueType parse_type() {
        int8_t dummy = -1;
        return parse_type(dummy);
    }

    constexpr int find_var(std::string_view name) const {
        for (int i = static_cast<int>(var_count) - 1; i >= 0; --i) {
            if (vars[static_cast<std::size_t>(i)].name == name) return i;
        }
        return -1;
    }

    constexpr void push_var(VarEntry v) {
        if (var_count >= vars.size()) throw "l01q::Compiler: too many local variables";
        vars[var_count++] = v;
    }

    constexpr ExprVal emit_imm(uint64_t val, ValueType t) {
        const uint16_t r = alloc_reg();
        emit(Inst{Op::LoadImm, t, r, 0, 0, 0, val, {}});
        return ExprVal{r, t, true, val};
    }

    constexpr CompiledIR compile_program() {
#if L01Q_HAS_HANDLES
        while (cur.kind == TokKind::Bitfield) {
            parse_bitfield_def_ext(*this);
        }
#endif
        expect(TokKind::Fn, "l01q::Compiler: program must contain a 'fn' definition");
        if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected function name";
        ir.fn_name = FixedName<32>(cur.text);
        advance();

        expect(TokKind::LParen, "l01q::Compiler: expected '(' after function name");
        while (cur.kind != TokKind::RParen) {
            if (ir.param_count >= kMaxParams) throw "l01q::Compiler: too many parameters";
            if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected parameter name";
            const auto pname = FixedName<32>(cur.text);
            advance();
            expect(TokKind::Colon, "l01q::Compiler: expected ':' after parameter name");
            int8_t bfi = -1;
            const ValueType ptype = parse_type(bfi);

            const uint16_t preg = alloc_reg();
            const int8_t pidx = static_cast<int8_t>(ir.param_count);
            ir.param_names[ir.param_count] = pname;
            ir.param_types[ir.param_count] = ptype;
            if (!is_handle_type(ptype)) {
                ir.uniform_param_regs[ir.uniform_param_count++] = preg;
            }
            ++ir.param_count;

            push_var(VarEntry{pname, preg, ptype, false, false, 0, bfi, pidx, false});

            if (cur.kind == TokKind::Comma) advance();
            else break;
        }
        expect(TokKind::RParen, "l01q::Compiler: expected ')' after parameters");

        if (cur.kind == TokKind::Arrow) {
            advance();
            if (cur.kind == TokKind::LParen) {
                advance();
                ir.ret_type = parse_type();
                uint8_t n = 1;
                while (cur.kind == TokKind::Comma) {
                    advance();
                    (void)parse_type();
                    if (++n > 8) throw "l01q::Compiler: tuple return supports at most 8 values";
                }
                expect(TokKind::RParen, "l01q::Compiler: expected ')' after tuple return type");
            } else {
                ir.ret_type = parse_type();
            }
            explicit_ret_type = true;
        } else {
            ir.ret_type = ValueType::U64;
            explicit_ret_type = false;
        }

        expect(TokKind::LBrace, "l01q::Compiler: expected '{' to start function body");
        parse_block();
        expect(TokKind::RBrace, "l01q::Compiler: expected '}' to end function body");

#if L01Q_HAS_HANDLES
        for (std::size_t i = 0; i < ir.param_count; ++i) {
            const auto& v = vars[i];
            if ((v.type == ValueType::SpscRx || v.type == ValueType::SpscTx) && !v.committed) {
                throw "l01q::Compiler: every spsc_rx and spsc_tx parameter MUST call commit() before function exit";
            }
        }
#endif

        if (explicit_ret_type && !has_return) {
            throw "l01q::Compiler: function with return type must end with a return statement";
        }
        if (cur.kind != TokKind::Eof) {
            throw "l01q::Compiler: unexpected trailing tokens after function";
        }
        if (!ir.has_fallback) {
            ir.hot_in_field_count = ir.in_field_count;
            ir.hot_reg_count = static_cast<uint16_t>(ir.reg_count);
            ir.fallback_pc = static_cast<uint16_t>(ir.inst_count);
        }
#if L01Q_HAS_AUTO_SPLIT
        compute_auto_split(ir);
#endif
        compute_lut_liveness();
        return ir;
    }

    /// Consteval liveness analyzer for 2-stage software-pipelined 2D LUT lookups.
    constexpr void compute_lut_liveness() {
        if (!ir.has_lut2d) return;
        const std::size_t hot_end = ir.has_fallback ? ir.fallback_pc : ir.inst_count;
        const std::size_t split = ir.lut_pc;
        std::array<std::size_t, kMaxRegs> def_pc{};
        std::array<std::size_t, kMaxRegs> last_use{};
        std::array<bool, kMaxRegs> is_def{};
        std::array<bool, kMaxRegs> is_mask{};
        for (std::size_t i = 0; i < ir.uniform_param_count; ++i) {
            def_pc[ir.uniform_param_regs[i]] = 0; is_def[ir.uniform_param_regs[i]] = true;
        }
        for (std::size_t i = 0; i < ir.hot_in_field_count; ++i) {
            def_pc[ir.in_fields[i].reg] = 0; is_def[ir.in_fields[i].reg] = true;
        }
        for (std::size_t pc = 0; pc < hot_end; ++pc) {
            const Inst& ins = ir.insts[pc];
            if (ins.op == Op::Eq || ins.op == Op::Ne || ins.op == Op::Lt || ins.op == Op::Le ||
                ins.op == Op::Gt || ins.op == Op::Ge || ins.op == Op::Nlt || ins.op == Op::Nle ||
                ins.op == Op::Ngt || ins.op == Op::Nge || ins.op == Op::OutPosRange ||
                ins.op == Op::OutExpRange || ins.op == Op::BitOr || ins.op == Op::BitAnd ||
                ins.op == Op::BitXor || ins.op == Op::AndNot || ins.op == Op::LogNot) {
                is_mask[ins.dst] = true;
            }
            auto mark_use = [&](uint16_t r) {
                if (is_def[r] && pc + 1 > last_use[r]) last_use[r] = pc + 1;
            };
            switch (ins.op) {
                case Op::Nop: case Op::LoadImm: break;
                case Op::Mov: case Op::Neg: case Op::BitNot: case Op::LogNot: case Op::Abs:
                case Op::FastExp: case Op::FastLog: case Op::FastSqrt: case Op::FastErfc: case Op::FastSin:
                case Op::FastCos: case Op::FastAcos: case Op::FastNormCdf: case Op::FastExpm1: case Op::FastRcp:
                case Op::FastRsqrt: case Op::FastQroot: case Op::FastExpSmall: case Op::FastExpNegSmall:
                case Op::Floor: case Op::Ceil: case Op::Round: case Op::Trunc:
                case Op::Clz: case Op::Ctz: case Op::Popcnt: case Op::Bswap:
                case Op::OutPosRange: case Op::OutExpRange: case Op::ToF64: case Op::ToU64: case Op::Ret:
                    mark_use(ins.src1); break;
                case Op::Select:
                    mark_use(ins.src1); mark_use(ins.src2); mark_use(ins.src3); break;
                case Op::Lut2DEval:
                    mark_use(ins.src1); mark_use(ins.src2);
                    if (ir.lut_has_denom) mark_use(ins.src3);
                    if (!ir.lut_auto_guard && !is_def[ins.src3]) { def_pc[ins.src3] = pc + 1; is_def[ins.src3] = true; }
                    break;
                default:
                    mark_use(ins.src1); mark_use(ins.src2); break;
            }
            if (ins.op != Op::Nop && ins.op != Op::Ret && !is_def[ins.dst]) {
                def_pc[ins.dst] = pc + 1; is_def[ins.dst] = true;
            }
        }
        for (std::size_t i = 0; i < ir.out_field_count; ++i) last_use[ir.out_fields[i].reg] = hot_end + 1;
        if (ir.has_guard && (!ir.has_pre_guard || ir.guard_reg != ir.pre_guard_reg)) last_use[ir.guard_reg] = hot_end + 1;
        ir.live_lut_count = 0;
        for (std::size_t r = 0; r < ir.reg_count; ++r) {
            if (is_def[r] && def_pc[r] <= split && last_use[r] > split + 1) {
                if (ir.live_lut_count >= ir.live_lut_regs.size()) throw "l01q::Compiler: too many live regs across lut.eval";
                ir.live_lut_regs[ir.live_lut_count] = static_cast<uint16_t>(r);
                ir.live_lut_is_mask[ir.live_lut_count] = is_mask[r];
                ++ir.live_lut_count;
            }
        }
    }

    constexpr void parse_block() {
        const std::size_t saved_vars = var_count;
        while (cur.kind != TokKind::RBrace && cur.kind != TokKind::Eof) {
            parse_stmt();
        }
        var_count = saved_vars;
    }

    constexpr void parse_stmt() {
        if (cur.kind == TokKind::Let) {
            advance();
            bool is_mut = false;
            if (cur.kind == TokKind::Mut) { is_mut = true; advance(); }
            if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected variable name after 'let'";
            const auto vname = FixedName<32>(cur.text);
            advance();

            if (!is_mut && cur.kind == TokKind::Comma) {
                if (in_fallback) {
                    std::array<FixedName<32>, 3> names{};
                    names[0] = vname;
                    std::size_t nnames = 1;
                    while (cur.kind == TokKind::Comma) {
                        advance();
                        if (nnames >= 3 || cur.kind != TokKind::Ident) throw "l01q::Compiler: invalid multi-let in fallback";
                        names[nnames++] = FixedName<32>(cur.text);
                        advance();
                    }
                    expect(TokKind::Assign, "l01q::Compiler: expected '=' in fallback multi-let");
                    if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected builtin name in fallback multi-let";
                    const auto callee = cur.text;
                    advance();
                    expect(TokKind::LParen, "l01q::Compiler: expected '(' after fallback builtin");
                    std::array<ExprVal, 10> args{};
                    std::size_t nargs = 0;
                    while (cur.kind != TokKind::RParen) {
                        if (nargs >= 10) throw "l01q::Compiler: too many args to fallback builtin";
                        args[nargs++] = parse_expr();
                        if (cur.kind == TokKind::Comma) advance();
                        else break;
                    }
                    expect(TokKind::RParen, "l01q::Compiler: expected ')' after fallback builtin args");
                    expect(TokKind::Semi, "l01q::Compiler: expected ';' after fallback multi-let");
                    const uint16_t arg_base = static_cast<uint16_t>(ir.reg_count);
                    for (std::size_t a = 0; a < nargs; ++a) {
                        const uint16_t ar = alloc_reg();
                        emit(Inst{Op::Mov, ValueType::F64, ar, args[a].reg, 0, 0, 0, {}});
                    }
                    const uint16_t out_base = static_cast<uint16_t>(ir.reg_count);
                    for (std::size_t o = 0; o < nnames; ++o) {
                        const uint16_t out_r = alloc_reg();
                        push_var(VarEntry{names[o], out_r, ValueType::F64, false, false, 0, -1, -1, false});
                    }
                    if (callee == "gbm_moments" && nargs == 5 && nnames == 3) {
                        emit(Inst{Op::GbmMoments, ValueType::F64, out_base, arg_base, 0, 0, 0, {}});
                    } else if (callee == "mc_gbm" && nargs == 10 && nnames == 2) {
                        emit(Inst{Op::McGbm, ValueType::F64, out_base, arg_base, 0, 0, 0, {}});
                    } else {
                        throw "l01q::Compiler: unknown fallback builtin or arity mismatch";
                    }
                    return;
                }
                if (!in_fallback) {
                    const auto saved_lex = lex;
                    const auto saved_cur = cur;
                    advance(); // ','
                    if (cur.kind == TokKind::Ident) {
                        const FixedName<32> ok_name(cur.text);
                        advance();
                        if (cur.kind == TokKind::Assign) {
                            advance();
                            if (cur.kind == TokKind::Ident) {
                                const int hidx = find_var(cur.text);
                                if (hidx >= 0 && vars[hidx].type == ValueType::Lut2D) {
                                    if (ir.has_lut2d) throw "l01q::Compiler: at most one lut.eval per kernel";
                                    advance();
                                    expect(TokKind::Dot, "l01q::Compiler: expected '.' after lut2d handle");
                                    if (cur.kind != TokKind::Ident || cur.text != "eval") throw "l01q::Compiler: expected lut.eval(u, v)";
                                    advance();
                                    expect(TokKind::LParen, "l01q::Compiler: expected '(' after lut.eval");
                                    const ExprVal u = parse_expr();
                                    expect(TokKind::Comma, "l01q::Compiler: expected ',' between lut.eval args");
                                    const ExprVal v = parse_expr();
                                    expect(TokKind::RParen, "l01q::Compiler: expected ')' after lut.eval args");
                                    expect(TokKind::Semi, "l01q::Compiler: expected ';' after lut.eval");
                                    const uint16_t val_reg = alloc_reg();
                                    const uint16_t ok_reg  = alloc_reg();
                                    ir.has_lut2d   = true;
                                    ir.lut_pc      = static_cast<uint16_t>(ir.inst_count);
                                    ir.lut_u_reg   = u.reg;
                                    ir.lut_v_reg   = v.reg;
                                    ir.lut_val_reg = val_reg;
                                    ir.lut_ok_reg  = ok_reg;
                                    emit(Inst{Op::Lut2DEval, ValueType::F64, val_reg, u.reg, v.reg, ok_reg, 0, {}});
                                    push_var(VarEntry{vname, val_reg, ValueType::F64, false, false, 0});
                                    push_var(VarEntry{ok_name, ok_reg, ValueType::Bool, false, false, 0});
                                    return;
                                }
                            }
                        }
                    }
                    lex = saved_lex;
                    cur = saved_cur;
                }
#if L01Q_HAS_HANDLES
                parse_multi_let_handle_ext(*this, vname);
                return;
#else
                throw "l01q::Compiler: multi-let only supported for handles or inside fallback";
#endif
            }
            bool has_annot = false;
            ValueType annot_type = ValueType::U64;
            int8_t annot_bf = -1;
            if (cur.kind == TokKind::Colon) {
                advance();
                annot_type = parse_type(annot_bf);
                has_annot = true;
            }

            expect(TokKind::Assign, "l01q::Compiler: expected '=' in let binding");
            const ExprVal rhs = parse_expr();
            expect(TokKind::Semi, "l01q::Compiler: expected ';' after let binding");

            const ValueType vt = has_annot ? annot_type : rhs.type;
            const int8_t bfi = has_annot ? annot_bf : rhs.bf_idx;
            if (is_mut) {
                const uint16_t slot = alloc_reg();
                emit(Inst{Op::Mov, vt, slot, rhs.reg, 0, 0, 0, {}});
#if L01Q_HAS_LINALG
                push_var(VarEntry{vname, slot, vt, true, false, 0, bfi, -1, false, rhs.vec_len, rhs.mat_dim, rhs.is_dq, rhs.elem_regs});
#else
                push_var(VarEntry{vname, slot, vt, true, false, 0, bfi, -1, false});
#endif
            } else {
#if L01Q_HAS_LINALG
                push_var(VarEntry{vname, rhs.reg, vt, false, rhs.is_const, rhs.const_val, bfi, -1, false, rhs.vec_len, rhs.mat_dim, rhs.is_dq, rhs.elem_regs});
#else
                push_var(VarEntry{vname, rhs.reg, vt, false, rhs.is_const, rhs.const_val, bfi, -1, false});
#endif
            }
            return;
        }

        if (cur.kind == TokKind::Unroll) {
            advance();
            expect(TokKind::For, "l01q::Compiler: expected 'for' after 'unroll'");
            if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected loop variable name";
            const auto loop_var = FixedName<32>(cur.text);
            advance();
            expect(TokKind::In, "l01q::Compiler: expected 'in' in unroll for");

            const ExprVal start_e = parse_expr();
            expect(TokKind::DotDot, "l01q::Compiler: expected '..' in unroll range");
            const ExprVal end_e = parse_expr();
            if (!start_e.is_const || !end_e.is_const) {
                throw "l01q::Compiler: unroll for bounds must be compile-time constants";
            }
            if (end_e.const_val < start_e.const_val || (end_e.const_val - start_e.const_val) > 64) {
                throw "l01q::Compiler: unroll for range must be 0..64 iterations";
            }

            expect(TokKind::LBrace, "l01q::Compiler: expected '{' for unroll for body");
            const std::size_t body_pos = lex.pos;
            const uint16_t body_line = lex.line;
            const uint16_t body_col = lex.col;
            const Token body_tok = cur;

            if (start_e.const_val == end_e.const_val) {
                int depth = 1;
                while (depth > 0 && cur.kind != TokKind::Eof) {
                    if (cur.kind == TokKind::LBrace) ++depth;
                    else if (cur.kind == TokKind::RBrace) --depth;
                    if (depth > 0) advance();
                }
                expect(TokKind::RBrace, "l01q::Compiler: expected '}' after unroll for body");
                return;
            }

            for (uint64_t iter = start_e.const_val; iter < end_e.const_val; ++iter) {
                lex.pos = body_pos; lex.line = body_line; lex.col = body_col; cur = body_tok;
                const std::size_t saved_vars = var_count;
                const ExprVal iv = emit_imm(iter, ValueType::U64);
                push_var(VarEntry{loop_var, iv.reg, ValueType::U64, false, true, iter});
                while (cur.kind != TokKind::RBrace && cur.kind != TokKind::Eof) parse_stmt();
                var_count = saved_vars;
                ++ir.unrolled_iters;
            }
            expect(TokKind::RBrace, "l01q::Compiler: expected '}' after unroll for body");
            return;
        }

        if (cur.kind == TokKind::While) {
            if (!in_fallback) {
                throw "l01q::Compiler: while loops are only allowed inside fallback { ... } blocks";
            }
            if (loop_depth >= kMaxLoopDepth) {
                throw "l01q::Compiler: exceeded maximum nested while loop depth";
            }
            advance();
            const std::size_t loop_start_pc = ir.inst_count;
            const ExprVal cond = parse_expr();
            const std::size_t jz_pc = ir.inst_count;
            emit(Inst{Op::JumpIfZero, ValueType::Bool, 0, cond.reg, 0, 0, 0, {}});
            loop_break_counts[loop_depth] = 0;
            ++loop_depth;
            const std::size_t saved_vars = var_count;
            expect(TokKind::LBrace, "l01q::Compiler: expected '{' after while condition");
            parse_block();
            expect(TokKind::RBrace, "l01q::Compiler: expected '}' after while body");
            var_count = saved_vars;
            emit(Inst{Op::Jump, ValueType::Bool, 0, 0, 0, 0, static_cast<uint64_t>(loop_start_pc), {}});
            const uint64_t after_pc = static_cast<uint64_t>(ir.inst_count);
            ir.insts[jz_pc].imm = after_pc;
            --loop_depth;
            for (std::size_t b = 0; b < loop_break_counts[loop_depth]; ++b) {
                ir.insts[loop_breaks[loop_depth][b]].imm = after_pc;
            }
            return;
        }

        if (cur.kind == TokKind::Break) {
            if (!in_fallback || loop_depth == 0) {
                throw "l01q::Compiler: break is only allowed inside fallback while loops";
            }
            advance();
            expect(TokKind::Semi, "l01q::Compiler: expected ';' after break");
            const std::size_t depth = loop_depth - 1;
            if (loop_break_counts[depth] >= kMaxBreaksPerLoop) {
                throw "l01q::Compiler: exceeded maximum breaks in a single while loop";
            }
            loop_breaks[depth][loop_break_counts[depth]++] = ir.inst_count;
            emit(Inst{Op::Jump, ValueType::Bool, 0, 0, 0, 0, 0, {}});
            return;
        }

        if (cur.kind == TokKind::If && in_fallback) {
            advance();
            const ExprVal cond = parse_expr();
            const std::size_t jz_pc = ir.inst_count;
            emit(Inst{Op::JumpIfZero, ValueType::Bool, 0, cond.reg, 0, 0, 0, {}});
            expect(TokKind::LBrace, "l01q::Compiler: expected '{' after fallback if condition");
            parse_block();
            expect(TokKind::RBrace, "l01q::Compiler: expected '}' after fallback if block");
            if (cur.kind == TokKind::Else) {
                const std::size_t jmp_pc = ir.inst_count;
                emit(Inst{Op::Jump, ValueType::Bool, 0, 0, 0, 0, 0, {}});
                ir.insts[jz_pc].imm = static_cast<uint64_t>(ir.inst_count);
                advance();
                if (cur.kind == TokKind::If) {
                    parse_stmt();
                } else {
                    expect(TokKind::LBrace, "l01q::Compiler: expected '{' after fallback else");
                    parse_block();
                    expect(TokKind::RBrace, "l01q::Compiler: expected '}' after fallback else block");
                }
                ir.insts[jmp_pc].imm = static_cast<uint64_t>(ir.inst_count);
            } else {
                ir.insts[jz_pc].imm = static_cast<uint64_t>(ir.inst_count);
            }
            return;
        }

        if (cur.kind == TokKind::Return) {
            advance();
            if (in_fallback && cur.kind == TokKind::Semi) {
                advance();
                emit(Inst{Op::Ret, ValueType::U64, 0, 0, 0, 0, 0, {}});
                return;
            }
            bool paren_tuple = false;
            ExprVal rv{};
            if (cur.kind == TokKind::LParen) {
                const Lexer saved_lex = lex;
                const Token saved_cur = cur;
                const std::size_t saved_insts = ir.inst_count;
                const std::size_t saved_regs  = ir.reg_count;
                advance();
                const ExprVal first = parse_expr();
                if (cur.kind == TokKind::Comma) {
                    paren_tuple = true;
                    rv = first;
                } else {
                    lex = saved_lex;
                    cur = saved_cur;
                    ir.inst_count = saved_insts;
                    ir.reg_count  = saved_regs;
                }
            }
            if (!paren_tuple) {
                rv = parse_expr();
            }
            ir.ret_reg = rv.reg;
            ir.ret_regs[0] = rv.reg;
            ir.ret_count = 1;
            while (cur.kind == TokKind::Comma) {
                advance();
                if (ir.ret_count >= 8) throw "l01q::Compiler: tuple return supports at most 8 values";
                const ExprVal rvn = parse_expr();
                ir.ret_regs[ir.ret_count] = rvn.reg;
                if (ir.ret_count == 1) ir.ret_reg2 = rvn.reg;
                if (ir.ret_count == 2) ir.ret_reg3 = rvn.reg;
                if (ir.ret_count == 3) ir.ret_reg4 = rvn.reg;
                ++ir.ret_count;
            }
            if (paren_tuple) {
                expect(TokKind::RParen, "l01q::Compiler: expected ')' after tuple return");
            }
            expect(TokKind::Semi, "l01q::Compiler: expected ';' after return expression");
            emit(Inst{Op::Ret, ir.ret_type, rv.reg, rv.reg, 0, 0, 0, {}});
            has_return = true;
            return;
        }

        if (cur.kind == TokKind::Ident) {
            if (cur.text == "fallback") {
                if (in_fallback || ir.has_fallback) {
                    throw "l01q::Compiler: duplicate or nested fallback block";
                }
                advance();
                ir.has_fallback = true;
                ir.fallback_pc = static_cast<uint16_t>(ir.inst_count);
                ir.hot_reg_count = static_cast<uint16_t>(ir.reg_count);
                ir.hot_in_field_count = ir.in_field_count;
                const std::size_t saved_vars = var_count;
                var_count = ir.param_count;
                in_fallback = true;
                expect(TokKind::LBrace, "l01q::Compiler: expected '{' after 'fallback'");
                parse_block();
                expect(TokKind::RBrace, "l01q::Compiler: expected '}' after fallback block");
                in_fallback = false;
                var_count = saved_vars;
                return;
            }
            if (cur.text == "batch_guard") {
                advance();
                expect(TokKind::LParen, "l01q::Compiler: expected '(' after 'batch_guard'");
                const ExprVal cond = parse_expr();
                expect(TokKind::RParen, "l01q::Compiler: expected ')' after batch_guard condition");
                expect(TokKind::Semi, "l01q::Compiler: expected ';' after batch_guard(cond)");
                if (!ir.has_batch_guard) {
                    ir.batch_guard_reg = cond.reg;
                    ir.has_batch_guard = true;
                } else {
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::BitOr, ValueType::Bool, dst, ir.batch_guard_reg, cond.reg, 0, 0, {}});
                    ir.batch_guard_reg = dst;
                }
                ir.batch_guard_end_pc = static_cast<uint16_t>(ir.inst_count);
                ir.batch_guard_reg_count = static_cast<uint16_t>(ir.reg_count);
                return;
            }
            if (cur.text == "guard") {
                advance();
                expect(TokKind::LParen, "l01q::Compiler: expected '(' after 'guard'");
                const ExprVal cond = parse_expr();
                expect(TokKind::RParen, "l01q::Compiler: expected ')' after guard condition");
                expect(TokKind::Semi, "l01q::Compiler: expected ';' after guard(cond)");
                if (!ir.has_lut2d) {
                    if (ir.has_pre_guard) {
                        const uint16_t dst = alloc_reg();
                        emit(Inst{Op::BitOr, ValueType::Bool, dst, ir.pre_guard_reg, cond.reg, 0, 0, {}});
                        ir.pre_guard_reg = dst;
                    } else {
                        ir.pre_guard_reg = cond.reg;
                        ir.has_pre_guard = true;
                    }
                    if (!ir.has_guard) { ir.guard_reg = ir.pre_guard_reg; ir.has_guard = true; }
                } else {
                    if (ir.has_guard && (!ir.has_pre_guard || ir.guard_reg != ir.pre_guard_reg)) {
                        const uint16_t dst = alloc_reg();
                        emit(Inst{Op::BitOr, ValueType::Bool, dst, ir.guard_reg, cond.reg, 0, 0, {}});
                        ir.guard_reg = dst;
                    } else {
                        ir.guard_reg = cond.reg;
                        ir.has_guard = true;
                    }
                }
                return;
            }

            const auto name = cur.text;
            const int idx = find_var(name);
            if (idx < 0) throw "l01q::Compiler: reference to undefined variable in statement";
            advance();

            if (cur.kind == TokKind::Dot) {
                advance();
                if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected field or method name after '.'";
                const std::string_view member = cur.text;
                advance();

                auto& v = vars[static_cast<std::size_t>(idx)];
#if L01Q_HAS_HANDLES
                if (cur.kind == TokKind::LParen) {
                    parse_handle_stmt_call_ext(*this, v, member);
                    return;
                }
#endif
                if (v.type == ValueType::OutRec) {
                    expect(TokKind::Assign, "l01q::Compiler: expected '=' after out_rec field");
                    const ExprVal rhs = parse_expr();
                    expect(TokKind::Semi, "l01q::Compiler: expected ';' after out_rec field write");
                    if (in_fallback) {
                        uint16_t slot = 0;
                        bool found = false;
                        for (std::size_t fi = 0; fi < ir.fb_out_field_count; ++fi) {
                            if (ir.fb_out_fields[fi].name == member) { slot = ir.fb_out_fields[fi].reg; found = true; break; }
                        }
                        if (!found) {
                            if (ir.fb_out_field_count >= ir.fb_out_fields.size()) throw "l01q::Compiler: too many fallback out_rec fields";
                            slot = alloc_reg();
                            ir.fb_out_fields[ir.fb_out_field_count++] = RecFieldRef{FixedName<24>(member), slot};
                        }
                        emit(Inst{Op::Mov, ValueType::F64, slot, rhs.reg, 0, 0, 0, {}});
                    } else {
                        bool updated = false;
                        for (std::size_t fi = 0; fi < ir.out_field_count; ++fi) {
                            if (ir.out_fields[fi].name == member) { ir.out_fields[fi].reg = rhs.reg; updated = true; break; }
                        }
                        if (!updated) {
                            if (ir.out_field_count >= ir.out_fields.size()) throw "l01q::Compiler: too many out_rec fields written";
                            ir.out_fields[ir.out_field_count++] = RecFieldRef{FixedName<24>(member), rhs.reg};
                        }
                    }
                    return;
                }
#if L01Q_HAS_HANDLES
                if (!v.is_mut) throw "l01q::Compiler: cannot mutate field of immutable bitfield (declare with 'let mut')";
                const BitFieldField f = find_bf_field(v.bf_idx, member);
                expect(TokKind::Assign, "l01q::Compiler: expected '=' in bitfield field write");
                const ExprVal rhs = parse_expr();
                expect(TokKind::Semi, "l01q::Compiler: expected ';' after bitfield field write");
                emit(Inst{Op::BitInsert, ValueType::U64, v.reg, rhs.reg, f.offset, f.width, 0, {}});
                return;
#else
                throw "l01q::Compiler: unsupported member write";
#endif
            }

            if (!vars[static_cast<std::size_t>(idx)].is_mut) {
                throw "l01q::Compiler: cannot assign to immutable variable (declare with 'let mut')";
            }
            expect(TokKind::Assign, "l01q::Compiler: expected '=' in assignment statement");
            const ExprVal rhs = parse_expr();
            expect(TokKind::Semi, "l01q::Compiler: expected ';' after assignment");
            const auto& v = vars[static_cast<std::size_t>(idx)];
            emit(Inst{Op::Mov, v.type, v.reg, rhs.reg, 0, 0, 0, {}});
            return;
        }

        throw "l01q::Compiler: unexpected token at start of statement";
    }

    constexpr ExprVal parse_expr() {
        if (cur.kind == TokKind::If) return parse_branchless_if();
        return parse_bitor();
    }

    constexpr ExprVal parse_branchless_if() {
        expect(TokKind::If, "l01q::Compiler: expected 'if'");
        const ExprVal cond = parse_expr();
        expect(TokKind::LBrace, "l01q::Compiler: expected '{' after if condition");
        const ExprVal then_v = parse_expr();
        expect(TokKind::RBrace, "l01q::Compiler: expected '}' after if branch");
        expect(TokKind::Else, "l01q::Compiler: branchless 'if' requires an 'else' expression");
        expect(TokKind::LBrace, "l01q::Compiler: expected '{' after else");
        const ExprVal else_v = parse_expr();
        expect(TokKind::RBrace, "l01q::Compiler: expected '}' after else branch");

        if (cond.is_const) {
            ++ir.const_folds;
            return cond.const_val != 0 ? then_v : else_v;
        }
        const uint16_t dst = alloc_reg();
        emit(Inst{Op::Select, then_v.type, dst, cond.reg, then_v.reg, else_v.reg, 0, {}});
        ++ir.selects_emitted;
        return ExprVal{dst, then_v.type, false, 0};
    }

    constexpr ExprVal parse_bitor() {
        ExprVal lhs = parse_bitxor();
        while (cur.kind == TokKind::Pipe) {
            advance();
            const ExprVal rhs = parse_bitxor();
            if (lhs.is_const && rhs.is_const) { ++ir.const_folds; lhs = emit_imm(lhs.const_val | rhs.const_val, lhs.type); }
            else { const uint16_t dst = alloc_reg(); emit(Inst{Op::BitOr, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}}); lhs = ExprVal{dst, lhs.type, false, 0}; }
        }
        return lhs;
    }

    constexpr ExprVal parse_bitxor() {
        ExprVal lhs = parse_bitand();
        while (cur.kind == TokKind::Caret) {
            advance();
            const ExprVal rhs = parse_bitand();
            if (lhs.is_const && rhs.is_const) { ++ir.const_folds; lhs = emit_imm(lhs.const_val ^ rhs.const_val, lhs.type); }
            else { const uint16_t dst = alloc_reg(); emit(Inst{Op::BitXor, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}}); lhs = ExprVal{dst, lhs.type, false, 0}; }
        }
        return lhs;
    }

    constexpr ExprVal parse_bitand() {
        ExprVal lhs = parse_cmp();
        while (cur.kind == TokKind::Amp) {
            advance();
            const ExprVal rhs = parse_cmp();
            if (lhs.is_const && rhs.is_const) { ++ir.const_folds; lhs = emit_imm(lhs.const_val & rhs.const_val, lhs.type); }
            else { const uint16_t dst = alloc_reg(); emit(Inst{Op::BitAnd, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}}); lhs = ExprVal{dst, lhs.type, false, 0}; }
        }
        return lhs;
    }

    constexpr ExprVal parse_cmp() {
        ExprVal lhs = parse_shift();
        while (cur.kind == TokKind::EqEq || cur.kind == TokKind::BangEq ||
               cur.kind == TokKind::Lt   || cur.kind == TokKind::Le ||
               cur.kind == TokKind::Gt   || cur.kind == TokKind::Ge) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_shift();
            const ValueType cmp_t = (is_float_type(lhs.type) || is_float_type(rhs.type))
                ? ValueType::F64
                : ((is_signed_type(lhs.type) || is_signed_type(rhs.type)) ? ValueType::I64 : ValueType::U64);
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                bool res = false;
                if (is_float_type(cmp_t)) {
                    const double a = std::bit_cast<double>(lhs.const_val), b = std::bit_cast<double>(rhs.const_val);
                    if (opk == TokKind::EqEq) res = (a == b);
                    else if (opk == TokKind::BangEq) res = (a != b);
                    else if (opk == TokKind::Lt) res = (a < b);
                    else if (opk == TokKind::Le) res = (a <= b);
                    else if (opk == TokKind::Gt) res = (a > b);
                    else res = (a >= b);
                } else if (is_signed_type(cmp_t)) {
                    const int64_t a = static_cast<int64_t>(lhs.const_val), b = static_cast<int64_t>(rhs.const_val);
                    if (opk == TokKind::EqEq) res = (a == b);
                    else if (opk == TokKind::BangEq) res = (a != b);
                    else if (opk == TokKind::Lt) res = (a < b);
                    else if (opk == TokKind::Le) res = (a <= b);
                    else if (opk == TokKind::Gt) res = (a > b);
                    else res = (a >= b);
                } else {
                    const uint64_t a = lhs.const_val, b = rhs.const_val;
                    if (opk == TokKind::EqEq) res = (a == b);
                    else if (opk == TokKind::BangEq) res = (a != b);
                    else if (opk == TokKind::Lt) res = (a < b);
                    else if (opk == TokKind::Le) res = (a <= b);
                    else if (opk == TokKind::Gt) res = (a > b);
                    else res = (a >= b);
                }
                lhs = emit_imm(res ? 1ULL : 0ULL, ValueType::Bool);
            } else {
                const uint16_t dst = alloc_reg();
                Op op = Op::Eq;
                if (opk == TokKind::BangEq) op = Op::Ne;
                else if (opk == TokKind::Lt) op = Op::Lt;
                else if (opk == TokKind::Le) op = Op::Le;
                else if (opk == TokKind::Gt) op = Op::Gt;
                else if (opk == TokKind::Ge) op = Op::Ge;
                emit(Inst{op, cmp_t, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, ValueType::Bool, false, 0};
            }
        }
        return lhs;
    }

    constexpr ExprVal parse_shift() {
        ExprVal lhs = parse_add();
        while (cur.kind == TokKind::Shl || cur.kind == TokKind::Shr) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_add();
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                const uint64_t sh = rhs.const_val & 63ULL;
                lhs = emit_imm(opk == TokKind::Shl ? (lhs.const_val << sh) : (lhs.const_val >> sh), lhs.type);
            } else if (opk == TokKind::Shr && rhs.is_const) {
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::ShrImm, lhs.type, dst, lhs.reg, 0, 0, rhs.const_val & 63ULL, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{opk == TokKind::Shl ? Op::Shl : Op::Shr, lhs.type, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, lhs.type, false, 0};
            }
        }
        return lhs;
    }

    constexpr ExprVal parse_add() {
        ExprVal lhs = parse_mul();
        while (cur.kind == TokKind::Plus || cur.kind == TokKind::Minus) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_mul();
            const ValueType rt = (is_float_type(lhs.type) || is_float_type(rhs.type)) ? ValueType::F64 : lhs.type;
            if (lhs.is_const && rhs.is_const) {
                ++ir.const_folds;
                if (is_float_type(rt)) {
                    const double a = std::bit_cast<double>(lhs.const_val), b = std::bit_cast<double>(rhs.const_val);
                    lhs = emit_imm(std::bit_cast<uint64_t>(opk == TokKind::Plus ? (a + b) : (a - b)), ValueType::F64);
                } else {
                    lhs = emit_imm(opk == TokKind::Plus ? (lhs.const_val + rhs.const_val) : (lhs.const_val - rhs.const_val), rt);
                }
            } else {
                const uint16_t dst = alloc_reg();
                emit(Inst{opk == TokKind::Plus ? Op::Add : Op::Sub, rt, dst, lhs.reg, rhs.reg, 0, 0, {}});
                lhs = ExprVal{dst, rt, false, 0};
            }
        }
        return lhs;
    }

    constexpr ExprVal parse_mul() {
        ExprVal lhs = parse_unary();
        while (cur.kind == TokKind::Star || cur.kind == TokKind::Slash || cur.kind == TokKind::Percent) {
            const TokKind opk = cur.kind;
            advance();
            const ExprVal rhs = parse_unary();
            const ValueType rt = (is_float_type(lhs.type) || is_float_type(rhs.type)) ? ValueType::F64 : lhs.type;
            if (opk == TokKind::Star) {
                if (lhs.is_const && rhs.is_const) {
                    ++ir.const_folds;
                    if (is_float_type(rt)) {
                        lhs = emit_imm(std::bit_cast<uint64_t>(std::bit_cast<double>(lhs.const_val) * std::bit_cast<double>(rhs.const_val)), ValueType::F64);
                    } else {
                        lhs = emit_imm(lhs.const_val * rhs.const_val, rt);
                    }
                } else {
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::Mul, rt, dst, lhs.reg, rhs.reg, 0, 0, {}});
                    lhs = ExprVal{dst, rt, false, 0};
                }
            } else if (opk == TokKind::Slash && is_float_type(rt)) {
                if (lhs.is_const && rhs.is_const) {
                    ++ir.const_folds;
                    lhs = emit_imm(std::bit_cast<uint64_t>(std::bit_cast<double>(lhs.const_val) / std::bit_cast<double>(rhs.const_val)), ValueType::F64);
                } else {
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::FDiv, ValueType::F64, dst, lhs.reg, rhs.reg, 0, 0, {}});
                    lhs = ExprVal{dst, ValueType::F64, false, 0};
                }
            } else {
                if (!rhs.is_const) throw "l01q::Compiler: integer division/modulo divisor must be a compile-time constant";
                if (rhs.const_val == 0) throw "l01q::Compiler: division or modulo by zero";
                if (lhs.is_const) {
                    ++ir.const_folds;
                    lhs = emit_imm(opk == TokKind::Slash ? (lhs.const_val / rhs.const_val) : (lhs.const_val % rhs.const_val), lhs.type);
                } else if (std::has_single_bit(rhs.const_val)) {
                    const uint16_t dst = alloc_reg();
                    if (opk == TokKind::Slash) {
                        emit(Inst{Op::ShrImm, lhs.type, dst, lhs.reg, 0, 0, static_cast<uint64_t>(std::countr_zero(rhs.const_val)), {}});
                    } else {
                        emit(Inst{Op::AndImm, lhs.type, dst, lhs.reg, 0, 0, rhs.const_val - 1ULL, {}});
                    }
                    ++ir.magic_divs_emitted;
                    lhs = ExprVal{dst, lhs.type, false, 0};
                } else {
#if L01Q_HAS_MAGIC_DIV
                    const uint16_t dst = alloc_reg();
                    const MagicDiv64 m = MagicDiv64::make(rhs.const_val);
                    emit(Inst{opk == TokKind::Slash ? Op::MagicDivU64 : Op::MagicModU64, lhs.type, dst, lhs.reg, 0, 0, rhs.const_val, m});
                    ++ir.magic_divs_emitted;
                    lhs = ExprVal{dst, lhs.type, false, 0};
#else
                    throw "l01q::Compiler: non-power-of-2 integer division requires <l01q/magic_div.h>";
#endif
                }
            }
        }
        return lhs;
    }

    constexpr ExprVal parse_unary() {
        if (cur.kind == TokKind::Minus) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) {
                ++ir.const_folds;
                if (is_float_type(v.type)) return emit_imm(std::bit_cast<uint64_t>(-std::bit_cast<double>(v.const_val)), ValueType::F64);
                return emit_imm(static_cast<uint64_t>(-static_cast<int64_t>(v.const_val)), v.type);
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::Neg, v.type, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, v.type, false, 0};
        }
        if (cur.kind == TokKind::Tilde) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) { ++ir.const_folds; return emit_imm(~v.const_val, v.type); }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::BitNot, v.type, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, v.type, false, 0};
        }
        if (cur.kind == TokKind::Bang) {
            advance();
            const ExprVal v = parse_unary();
            if (v.is_const) { ++ir.const_folds; return emit_imm(v.const_val == 0 ? 1ULL : 0ULL, ValueType::Bool); }
            if (ir.inst_count > 0) {
                Inst& prev = ir.insts[ir.inst_count - 1];
                if (prev.dst == v.reg && is_float_type(prev.type)) {
                    if (prev.op == Op::Lt) { prev.op = Op::Nlt; return ExprVal{v.reg, ValueType::Bool, false, 0}; }
                    if (prev.op == Op::Le) { prev.op = Op::Nle; return ExprVal{v.reg, ValueType::Bool, false, 0}; }
                    if (prev.op == Op::Gt) { prev.op = Op::Ngt; return ExprVal{v.reg, ValueType::Bool, false, 0}; }
                    if (prev.op == Op::Ge) { prev.op = Op::Nge; return ExprVal{v.reg, ValueType::Bool, false, 0}; }
                }
            }
            const uint16_t dst = alloc_reg();
            emit(Inst{Op::LogNot, ValueType::Bool, dst, v.reg, 0, 0, 0, {}});
            return ExprVal{dst, ValueType::Bool, false, 0};
        }
        return parse_primary();
    }

    constexpr ExprVal parse_primary() {
        if (cur.kind == TokKind::If)    return parse_branchless_if();
        if (cur.kind == TokKind::Int)   { const uint64_t v = cur.int_val; advance(); return emit_imm(v, ValueType::U64); }
        if (cur.kind == TokKind::Float) { const uint64_t v = cur.int_val; advance(); return emit_imm(v, ValueType::F64); }
        if (cur.kind == TokKind::True || cur.kind == TokKind::False) { const uint64_t v = cur.int_val; advance(); return emit_imm(v, ValueType::Bool); }
        if (cur.kind == TokKind::LParen) {
            advance();
            const ExprVal v = parse_expr();
            expect(TokKind::RParen, "l01q::Compiler: expected ')'");
            return v;
        }
        if (cur.kind == TokKind::Ident) {
            const std::string_view name = cur.text;
            advance();

            if (cur.kind == TokKind::LParen) {
                advance();
                if (name == "select") {
                    const ExprVal c = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in select");
                    const ExprVal a = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in select");
                    const ExprVal b = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after select");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::Select, a.type, dst, c.reg, a.reg, b.reg, 0, {}});
                    ++ir.selects_emitted;
                    return ExprVal{dst, a.type, false, 0};
                }
                if (name == "min" || name == "max") {
                    const ExprVal a = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in min/max");
                    const ExprVal b = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after min/max");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{name == "min" ? Op::Min : Op::Max, a.type, dst, a.reg, b.reg, 0, 0, {}});
                    ++ir.selects_emitted;
                    return ExprVal{dst, a.type, false, 0};
                }
                if (name == "andnot") {
                    const ExprVal m = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in andnot");
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after andnot");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::AndNot, x.type, dst, m.reg, x.reg, 0, 0, {}});
                    return ExprVal{dst, x.type, false, 0};
                }
                if (name == "clamp") {
                    const ExprVal x  = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in clamp");
                    const ExprVal lo = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in clamp");
                    const ExprVal hi = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after clamp");
                    const uint16_t t = alloc_reg();   emit(Inst{Op::Max, x.type, t, x.reg, lo.reg, 0, 0, {}});
                    const uint16_t dst = alloc_reg(); emit(Inst{Op::Min, x.type, dst, t, hi.reg, 0, 0, {}});
                    ir.selects_emitted += 2;
                    return ExprVal{dst, x.type, false, 0};
                }
                if (name == "abs") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after abs");
                    const uint16_t dst = alloc_reg();
                    const ValueType rt = is_float_type(x.type) ? ValueType::F64 : ValueType::I64;
                    emit(Inst{Op::Abs, rt, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, rt, false, 0};
                }
                const std::string_view mname = name.starts_with("fast_") ? name.substr(5) : name;
                if (mname == "exp" || mname == "log" || mname == "sqrt" ||
                    mname == "erfc" || mname == "sin" || mname == "cos" ||
                    mname == "acos" ||
                    mname == "norm_cdf" || mname == "expm1" || mname == "rcp" ||
                    mname == "rsqrt" || mname == "qroot" ||
                    mname == "exp_small" || mname == "exp_neg_small") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after math intrinsic");
                    const uint16_t dst = alloc_reg();
                    Op op = Op::FastExp;
                    if (mname == "log")           op = Op::FastLog;
                    if (mname == "sqrt")          op = Op::FastSqrt;
                    if (mname == "erfc")          op = Op::FastErfc;
                    if (mname == "sin")           op = Op::FastSin;
                    if (mname == "cos")           op = Op::FastCos;
                    if (mname == "acos")          op = Op::FastAcos;
                    if (mname == "norm_cdf")      op = Op::FastNormCdf;
                    if (mname == "expm1")         op = Op::FastExpm1;
                    if (mname == "rcp")           op = Op::FastRcp;
                    if (mname == "rsqrt")         op = Op::FastRsqrt;
                    if (mname == "qroot")         op = Op::FastQroot;
                    if (mname == "exp_small")     op = Op::FastExpSmall;
                    if (mname == "exp_neg_small") op = Op::FastExpNegSmall;
                    emit(Inst{op, ValueType::F64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                if (mname == "atan2") {
                    const ExprVal y = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in atan2");
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after atan2");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::FastAtan2, ValueType::F64, dst, y.reg, x.reg, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                // Hardware float rounding intrinsics
                if (mname == "floor" || mname == "ceil" || mname == "round" || mname == "trunc") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after rounding intrinsic");
                    const uint16_t dst = alloc_reg();
                    Op op = Op::Floor;
                    if (mname == "ceil")  op = Op::Ceil;
                    if (mname == "round") op = Op::Round;
                    if (mname == "trunc") op = Op::Trunc;
                    emit(Inst{op, ValueType::F64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                if (mname == "fract") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after fract");
                    const uint16_t fl = emit_fop(Op::Floor, x.reg);
                    return ExprVal{emit_fop(Op::Sub, x.reg, fl), ValueType::F64, false, 0};
                }
                if (mname == "lerp" || mname == "mix") {
                    const ExprVal a = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in lerp/mix");
                    const ExprVal b = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in lerp/mix");
                    const ExprVal t = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after lerp/mix");
                    const uint16_t d = emit_fop(Op::Sub, b.reg, a.reg);
                    const uint16_t m = emit_fop(Op::Mul, d, t.reg);
                    return ExprVal{emit_fop(Op::Add, a.reg, m), ValueType::F64, false, 0};
                }
                if (mname == "smoothstep") {
                    const ExprVal e0 = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in smoothstep");
                    const ExprVal e1 = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in smoothstep");
                    const ExprVal x  = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after smoothstep");
                    const uint16_t num = emit_fop(Op::Sub, x.reg, e0.reg);
                    const uint16_t den = emit_fop(Op::Sub, e1.reg, e0.reg);
                    const uint16_t raw = emit_fop(Op::FDiv, num, den);
                    const uint16_t c0  = emit_fop(Op::Max, raw, emit_f64_imm(0.0));
                    const uint16_t t   = emit_fop(Op::Min, c0, emit_f64_imm(1.0));
                    const uint16_t t2  = emit_fop(Op::Mul, t, t);
                    const uint16_t s   = emit_fop(Op::Sub, emit_f64_imm(3.0), emit_fop(Op::Mul, emit_f64_imm(2.0), t));
                    return ExprVal{emit_fop(Op::Mul, t2, s), ValueType::F64, false, 0};
                }
                if (mname == "fma") {
                    const ExprVal a = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in fma");
                    const ExprVal b = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in fma");
                    const ExprVal c = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after fma");
                    return ExprVal{emit_fop(Op::Add, emit_fop(Op::Mul, a.reg, b.reg), c.reg), ValueType::F64, false, 0};
                }
                if (mname == "exp2") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after exp2");
                    return ExprVal{emit_fop(Op::FastExp, emit_fop(Op::Mul, x.reg, emit_f64_imm(0.69314718055994530942))), ValueType::F64, false, 0};
                }
                if (mname == "log2") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after log2");
                    return ExprVal{emit_fop(Op::Mul, emit_fop(Op::FastLog, x.reg), emit_f64_imm(1.44269504088896340736)), ValueType::F64, false, 0};
                }
                if (mname == "pow") {
                    const ExprVal x = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in pow");
                    const ExprVal y = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after pow");
                    return ExprVal{emit_fop(Op::FastExp, emit_fop(Op::Mul, y.reg, emit_fop(Op::FastLog, x.reg))), ValueType::F64, false, 0};
                }
                if (mname == "tan") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after tan");
                    return ExprVal{emit_fop(Op::FDiv, emit_fop(Op::FastSin, x.reg), emit_fop(Op::FastCos, x.reg)), ValueType::F64, false, 0};
                }
                if (mname == "asin") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after asin");
                    return ExprVal{emit_fop(Op::Sub, emit_f64_imm(1.57079632679489661923), emit_fop(Op::FastAcos, x.reg)), ValueType::F64, false, 0};
                }
                if (mname == "atan") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after atan");
                    return ExprVal{emit_fop(Op::FastAtan2, x.reg, emit_f64_imm(1.0)), ValueType::F64, false, 0};
                }
                if (mname == "tanh") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after tanh");
                    // Clamped Padé [5/4] rational approximation: branchless, zero overflow, smooth saturation
                    const uint16_t xc  = emit_fop(Op::Min, emit_fop(Op::Max, x.reg, emit_f64_imm(-4.97)), emit_f64_imm(4.97));
                    const uint16_t x2  = emit_fop(Op::Mul, xc, xc);
                    const uint16_t num = emit_fop(Op::Mul, xc, emit_fop(Op::Add, emit_f64_imm(945.0),
                                         emit_fop(Op::Mul, x2, emit_fop(Op::Add, emit_f64_imm(105.0), x2))));
                    const uint16_t den = emit_fop(Op::Add, emit_f64_imm(945.0),
                                         emit_fop(Op::Mul, x2, emit_fop(Op::Add, emit_f64_imm(420.0),
                                         emit_fop(Op::Mul, emit_f64_imm(15.0), x2))));
                    return ExprVal{emit_fop(Op::FDiv, num, den), ValueType::F64, false, 0};
                }
                if (mname == "sign") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after sign");
                    if (is_float_type(x.type)) {
                        const uint16_t z   = emit_f64_imm(0.0);
                        const uint16_t gt  = alloc_reg(); emit(Inst{Op::Gt, ValueType::F64, gt, x.reg, z, 0, 0, {}});
                        const uint16_t lt  = alloc_reg(); emit(Inst{Op::Lt, ValueType::F64, lt, x.reg, z, 0, 0, {}});
                        const uint16_t s1  = alloc_reg(); emit(Inst{Op::Select, ValueType::F64, s1, lt, emit_f64_imm(-1.0), z, 0, {}});
                        const uint16_t dst = alloc_reg(); emit(Inst{Op::Select, ValueType::F64, dst, gt, emit_f64_imm(1.0), s1, 0, {}});
                        ir.selects_emitted += 2;
                        return ExprVal{dst, ValueType::F64, false, 0};
                    } else {
                        const uint16_t z   = emit_imm(0, ValueType::I64).reg;
                        const uint16_t p1  = emit_imm(1, ValueType::I64).reg;
                        const uint16_t m1  = emit_imm(static_cast<uint64_t>(-1LL), ValueType::I64).reg;
                        const uint16_t gt  = alloc_reg(); emit(Inst{Op::Gt, ValueType::I64, gt, x.reg, z, 0, 0, {}});
                        const uint16_t lt  = alloc_reg(); emit(Inst{Op::Lt, ValueType::I64, lt, x.reg, z, 0, 0, {}});
                        const uint16_t s1  = alloc_reg(); emit(Inst{Op::Select, ValueType::I64, s1, lt, m1, z, 0, {}});
                        const uint16_t dst = alloc_reg(); emit(Inst{Op::Select, ValueType::I64, dst, gt, p1, s1, 0, {}});
                        ir.selects_emitted += 2;
                        return ExprVal{dst, ValueType::I64, false, 0};
                    }
                }
                if (mname == "copysign") {
                    const ExprVal x = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in copysign");
                    const ExprVal y = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after copysign");
                    const uint16_t ax  = emit_fop(Op::Abs, x.reg);
                    const uint16_t nax = emit_fop(Op::Neg, ax);
                    const uint16_t neg = alloc_reg(); emit(Inst{Op::Lt, ValueType::F64, neg, y.reg, emit_f64_imm(0.0), 0, 0, {}});
                    const uint16_t dst = alloc_reg(); emit(Inst{Op::Select, ValueType::F64, dst, neg, nax, ax, 0, {}});
                    ++ir.selects_emitted;
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                // Integer bit-manipulation & widening multiply intrinsics
                if (name == "clz" || name == "ctz" || name == "popcnt" || name == "bswap") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after bit intrinsic");
                    const uint16_t dst = alloc_reg();
                    Op op = Op::Clz;
                    if (name == "ctz")    op = Op::Ctz;
                    if (name == "popcnt") op = Op::Popcnt;
                    if (name == "bswap")  op = Op::Bswap;
                    emit(Inst{op, ValueType::U64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::U64, false, 0};
                }
                if (name == "rotl" || name == "rotr" || name == "mul_hi") {
                    const ExprVal a = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in integer intrinsic");
                    const ExprVal b = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after integer intrinsic");
                    const uint16_t dst = alloc_reg();
                    Op op = Op::MulHi;
                    if (name == "rotl") op = Op::Rotl;
                    if (name == "rotr") op = Op::Rotr;
                    emit(Inst{op, ValueType::U64, dst, a.reg, b.reg, 0, 0, {}});
                    return ExprVal{dst, ValueType::U64, false, 0};
                }
                if (name == "out_of_pos_range") {
                    const ExprVal x  = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in out_of_pos_range");
                    const ExprVal hi = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after out_of_pos_range");
                    if (!hi.is_const || !is_float_type(hi.type) || !(std::bit_cast<double>(hi.const_val) >= 0.0))
                        throw "l01q::Compiler: out_of_pos_range requires positive const f64";
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::OutPosRange, ValueType::Bool, dst, x.reg, 0, 0, hi.const_val, {}});
                    return ExprVal{dst, ValueType::Bool, false, 0};
                }
                if (name == "out_of_exp_range") {
                    const ExprVal x   = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in out_of_exp_range");
                    const ExprVal loe = parse_expr(); expect(TokKind::Comma, "l01q::Compiler: expected ',' in out_of_exp_range");
                    const ExprVal hie = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after out_of_exp_range");
                    if (!loe.is_const || !hie.is_const) throw "l01q::Compiler: out_of_exp_range requires const bounds";
                    const int64_t lo_i = static_cast<int64_t>(loe.const_val);
                    const int64_t hi_i = static_cast<int64_t>(hie.const_val);
                    if (lo_i < -1022 || hi_i > 1023 || lo_i > hi_i) throw "l01q::Compiler: bad exponent range";
                    const uint64_t lo_b = static_cast<uint64_t>(1023 + lo_i) << 52;
                    const uint64_t hi_b = static_cast<uint64_t>(1023 + hi_i) << 52;
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::OutExpRange, ValueType::Bool, dst, x.reg,
                              static_cast<uint16_t>(1023 + lo_i), 0, hi_b - lo_b, {}});
                    return ExprVal{dst, ValueType::Bool, false, 0};
                }
                if (name == "as_bool") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after as_bool");
                    return ExprVal{x.reg, ValueType::Bool, x.is_const, x.const_val};
                }
#if L01Q_HAS_LINALG
                {
                    ExprVal ext_out{};
                    if (try_parse_linalg_builtin(*this, name, ext_out)) return ext_out;
                }
#endif
#if L01Q_HAS_ANIM
                {
                    ExprVal ext_out{};
                    if (try_parse_anim_builtin(*this, name, ext_out)) return ext_out;
                }
#endif
                if (name == "f64") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after f64()");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::ToF64, ValueType::F64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
                if (name == "u64") {
                    const ExprVal x = parse_expr(); expect(TokKind::RParen, "l01q::Compiler: expected ')' after u64()");
                    const uint16_t dst = alloc_reg();
                    emit(Inst{Op::ToU64, ValueType::U64, dst, x.reg, 0, 0, 0, {}});
                    return ExprVal{dst, ValueType::U64, false, 0};
                }
#if L01Q_HAS_HANDLES
                const int8_t bfi = find_bitfield(name);
                if (bfi >= 0) {
                    const ExprVal x = parse_expr();
                    expect(TokKind::RParen, "l01q::Compiler: expected ')' after bitfield constructor");
                    return ExprVal{x.reg, ValueType::BitField, x.is_const, x.const_val, bfi};
                }
#endif
                throw "l01q::Compiler: unknown built-in function";
            }

            const int idx = find_var(name);
            if (idx < 0) throw "l01q::Compiler: reference to undefined variable";
            const auto& v = vars[static_cast<std::size_t>(idx)];

            if (cur.kind == TokKind::Dot) {
                advance();
                if (cur.kind != TokKind::Ident) throw "l01q::Compiler: expected field or method name after '.'";
                const std::string_view member = cur.text;
                advance();
#if L01Q_HAS_LINALG
                {
                    ExprVal ext_out{};
                    if (try_parse_linalg_member(*this, v, member, ext_out)) return ext_out;
                }
#endif
#if L01Q_HAS_ANIM
                {
                    ExprVal ext_out{};
                    if (try_parse_anim_member(*this, v, member, ext_out)) return ext_out;
                }
#endif
                if (v.type == ValueType::Lut2D) {
                    if (ir.has_lut2d) throw "l01q::Compiler: at most one lut.eval per kernel";
                    if (member != "eval") throw "l01q::Compiler: expected lut.eval(u, v[, d])";
                    expect(TokKind::LParen, "l01q::Compiler: expected '(' after lut.eval");
                    const ExprVal u = parse_expr();
                    expect(TokKind::Comma, "l01q::Compiler: expected ',' between lut.eval args");
                    const ExprVal v_arg = parse_expr();
                    uint16_t d_reg = 0;
                    if (cur.kind == TokKind::Comma) {
                        advance();
                        d_reg = parse_expr().reg;
                        ir.lut_has_denom = true;
                        ir.lut_d_reg     = d_reg;
                    }
                    expect(TokKind::RParen, "l01q::Compiler: expected ')' after lut.eval args");
                    const uint16_t val_reg = alloc_reg();
                    ir.has_lut2d      = true;
                    ir.lut_auto_guard = true;
                    ir.lut_pc         = static_cast<uint16_t>(ir.inst_count);
                    ir.lut_u_reg      = u.reg;
                    ir.lut_v_reg      = v_arg.reg;
                    ir.lut_val_reg    = val_reg;
                    ir.lut_ok_reg     = 0;
                    emit(Inst{Op::Lut2DEval, ValueType::F64, val_reg, u.reg, v_arg.reg, d_reg, 0, {}});
                    return ExprVal{val_reg, ValueType::F64, false, 0};
                }
#if L01Q_HAS_HANDLES
                if (cur.kind == TokKind::LParen) {
                    advance();
                    if (v.type == ValueType::SeqLockRx && member == "read") {
                        expect(TokKind::RParen, "l01q::Compiler: expected ')' after sq.read()");
                        const uint16_t dst = alloc_reg();
                        emit(Inst{Op::SeqRead, ValueType::U64, dst, static_cast<uint16_t>(v.param_idx), 0, 0, 0, {}});
                        return ExprVal{dst, ValueType::U64, false, 0};
                    }
                    throw "l01q::Compiler: unknown expression method call";
                }
#endif
                if (v.type == ValueType::InRec) {
                    const int existing = ir.find_in_field(member);
                    if (existing >= 0) return ExprVal{static_cast<uint16_t>(existing), ValueType::F64, false, 0};
                    if (ir.in_field_count >= kMaxRecFields) throw "l01q::Compiler: too many in_rec fields referenced";
                    const uint16_t dst = alloc_reg();
                    ir.in_fields[ir.in_field_count++] = RecFieldRef{FixedName<24>(member), dst};
                    return ExprVal{dst, ValueType::F64, false, 0};
                }
#if L01Q_HAS_HANDLES
                const BitFieldField f = find_bf_field(v.bf_idx, member);
                const uint16_t dst = alloc_reg();
                emit(Inst{Op::BitExtract, ValueType::U64, dst, v.reg, f.offset, f.width, 0, {}});
                return ExprVal{dst, ValueType::U64, false, 0};
#else
                throw "l01q::Compiler: unsupported field read";
#endif
            }

#if L01Q_HAS_LINALG
            return ExprVal{v.reg, v.type, v.is_const, v.const_val, v.bf_idx, v.vec_len, v.mat_dim, v.is_dq, v.elem_regs};
#else
            return ExprVal{v.reg, v.type, v.is_const, v.const_val, v.bf_idx};
#endif
        }

        throw "l01q::Compiler: unexpected token in expression";
    }
};

constexpr CompiledIR compile_ir(std::string_view src) {
    Compiler c(src);
    return c.compile_program();
}

/// Execute a single scalar IR instruction.
template <Inst I, std::size_t NRegs>
[[gnu::always_inline]] constexpr void exec_inst(std::array<uint64_t, NRegs>& r) noexcept {
    if constexpr (I.op == Op::Nop || I.op == Op::Ret) {
        // nothing
    } else if constexpr (I.op == Op::LoadImm) {
        r[I.dst] = I.imm;
    } else if constexpr (I.op == Op::Mov) {
        r[I.dst] = r[I.src1];
    } else if constexpr (I.op == Op::Add) {
        if constexpr (is_float_type(I.type)) r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) + std::bit_cast<double>(r[I.src2]));
        else r[I.dst] = r[I.src1] + r[I.src2];
    } else if constexpr (I.op == Op::Sub) {
        if constexpr (is_float_type(I.type)) r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) - std::bit_cast<double>(r[I.src2]));
        else r[I.dst] = r[I.src1] - r[I.src2];
    } else if constexpr (I.op == Op::Mul) {
        if constexpr (is_float_type(I.type)) r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) * std::bit_cast<double>(r[I.src2]));
        else r[I.dst] = r[I.src1] * r[I.src2];
    } else if constexpr (I.op == Op::FDiv) {
        r[I.dst] = std::bit_cast<uint64_t>(std::bit_cast<double>(r[I.src1]) / std::bit_cast<double>(r[I.src2]));
#if L01Q_HAS_MAGIC_DIV
    } else if constexpr (I.op == Op::MagicDivU64) {
        constexpr auto kMagic = I.magic;
        r[I.dst] = kMagic.div(r[I.src1]);
    } else if constexpr (I.op == Op::MagicModU64) {
        constexpr auto kMagic = I.magic;
        r[I.dst] = kMagic.mod(r[I.src1]);
#endif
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
    } else if constexpr (I.op == Op::AndNot) {
        r[I.dst] = (r[I.src1] != 0) ? 0ULL : r[I.src2];
    } else if constexpr (I.op == Op::Shl) {
        r[I.dst] = r[I.src1] << (r[I.src2] & 63ULL);
    } else if constexpr (I.op == Op::Shr) {
        r[I.dst] = r[I.src1] >> (r[I.src2] & 63ULL);
    } else if constexpr (I.op == Op::Neg) {
        if constexpr (is_float_type(I.type)) r[I.dst] = std::bit_cast<uint64_t>(-std::bit_cast<double>(r[I.src1]));
        else r[I.dst] = static_cast<uint64_t>(-static_cast<int64_t>(r[I.src1]));
    } else if constexpr (I.op == Op::BitNot) {
        r[I.dst] = ~r[I.src1];
    } else if constexpr (I.op == Op::LogNot) {
        r[I.dst] = (r[I.src1] == 0) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Eq) {
        r[I.dst] = (r[I.src1] == r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Ne) {
        r[I.dst] = (r[I.src1] != r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Lt) {
        if constexpr (is_float_type(I.type))       r[I.dst] = (std::bit_cast<double>(r[I.src1]) < std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        else if constexpr (is_signed_type(I.type)) r[I.dst] = (static_cast<int64_t>(r[I.src1]) < static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        else                                       r[I.dst] = (r[I.src1] < r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Le) {
        if constexpr (is_float_type(I.type))       r[I.dst] = (std::bit_cast<double>(r[I.src1]) <= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        else if constexpr (is_signed_type(I.type)) r[I.dst] = (static_cast<int64_t>(r[I.src1]) <= static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        else                                       r[I.dst] = (r[I.src1] <= r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Gt) {
        if constexpr (is_float_type(I.type))       r[I.dst] = (std::bit_cast<double>(r[I.src1]) > std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        else if constexpr (is_signed_type(I.type)) r[I.dst] = (static_cast<int64_t>(r[I.src1]) > static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        else                                       r[I.dst] = (r[I.src1] > r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Ge) {
        if constexpr (is_float_type(I.type))       r[I.dst] = (std::bit_cast<double>(r[I.src1]) >= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
        else if constexpr (is_signed_type(I.type)) r[I.dst] = (static_cast<int64_t>(r[I.src1]) >= static_cast<int64_t>(r[I.src2])) ? 1ULL : 0ULL;
        else                                       r[I.dst] = (r[I.src1] >= r[I.src2]) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Nlt) {
        r[I.dst] = !(std::bit_cast<double>(r[I.src1]) < std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Nle) {
        r[I.dst] = !(std::bit_cast<double>(r[I.src1]) <= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Ngt) {
        r[I.dst] = !(std::bit_cast<double>(r[I.src1]) > std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Nge) {
        r[I.dst] = !(std::bit_cast<double>(r[I.src1]) >= std::bit_cast<double>(r[I.src2])) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::OutPosRange) {
        r[I.dst] = (r[I.src1] > I.imm) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::OutExpRange) {
        const uint64_t lo_b = static_cast<uint64_t>(I.src2) << 52;
        r[I.dst] = ((r[I.src1] - lo_b) > I.imm) ? 1ULL : 0ULL;
    } else if constexpr (I.op == Op::Select) {
        r[I.dst] = l01q::select(r[I.src1] != 0, r[I.src2], r[I.src3]);
    } else if constexpr (I.op == Op::Min) {
        if constexpr (is_float_type(I.type)) {
            const double a = std::bit_cast<double>(r[I.src1]), b = std::bit_cast<double>(r[I.src2]);
            r[I.dst] = std::bit_cast<uint64_t>(a < b ? a : b);
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = static_cast<uint64_t>(l01q::min_bl(static_cast<int64_t>(r[I.src1]), static_cast<int64_t>(r[I.src2])));
        } else {
            r[I.dst] = l01q::min_bl(r[I.src1], r[I.src2]);
        }
    } else if constexpr (I.op == Op::Max) {
        if constexpr (is_float_type(I.type)) {
            const double a = std::bit_cast<double>(r[I.src1]), b = std::bit_cast<double>(r[I.src2]);
            r[I.dst] = std::bit_cast<uint64_t>(a > b ? a : b);
        } else if constexpr (is_signed_type(I.type)) {
            r[I.dst] = static_cast<uint64_t>(l01q::max_bl(static_cast<int64_t>(r[I.src1]), static_cast<int64_t>(r[I.src2])));
        } else {
            r[I.dst] = l01q::max_bl(r[I.src1], r[I.src2]);
        }
    } else if constexpr (I.op == Op::Abs) {
        if constexpr (is_float_type(I.type)) r[I.dst] = r[I.src1] & 0x7FFFFFFFFFFFFFFFULL;
        else r[I.dst] = static_cast<uint64_t>(l01q::abs_bl(static_cast<int64_t>(r[I.src1])));
    } else if constexpr (I.op == Op::FastExp) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_exp(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastLog) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_log(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastSqrt) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_sqrt(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastErfc) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_erfc(std::bit_cast<double>(r[I.src1])));
#if L01Q_HAS_QUANT_EXTRA
    } else if constexpr (I.op == Op::FastSin) {
        double s = 0.0, c = 0.0; l01q::quant::fast_sin_cos(std::bit_cast<double>(r[I.src1]), s, c);
        r[I.dst] = std::bit_cast<uint64_t>(s);
    } else if constexpr (I.op == Op::FastCos) {
        double s = 0.0, c = 0.0; l01q::quant::fast_sin_cos(std::bit_cast<double>(r[I.src1]), s, c);
        r[I.dst] = std::bit_cast<uint64_t>(c);
    } else if constexpr (I.op == Op::FastNormCdf) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_norm_cdf(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastExpm1) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_expm1(std::bit_cast<double>(r[I.src1])));
#endif
    } else if constexpr (I.op == Op::FastAcos) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_acos(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastAtan2) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_atan2(
            std::bit_cast<double>(r[I.src1]), std::bit_cast<double>(r[I.src2])));
    } else if constexpr (I.op == Op::FastRcp) {
        r[I.dst] = std::bit_cast<uint64_t>(1.0 / std::bit_cast<double>(r[I.src1]));
    } else if constexpr (I.op == Op::FastRsqrt) {
        r[I.dst] = std::bit_cast<uint64_t>(1.0 / l01q::quant::fast_sqrt(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastQroot) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_sqrt(l01q::quant::fast_sqrt(std::bit_cast<double>(r[I.src1]))));
    } else if constexpr (I.op == Op::FastExpSmall) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_exp(std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::FastExpNegSmall) {
        r[I.dst] = std::bit_cast<uint64_t>(l01q::quant::fast_exp(-std::bit_cast<double>(r[I.src1])));
    } else if constexpr (I.op == Op::Floor) {
        const double x = std::bit_cast<double>(r[I.src1]);
        if !consteval { r[I.dst] = std::bit_cast<uint64_t>(std::floor(x)); }
        else { const int64_t i = static_cast<int64_t>(x); r[I.dst] = std::bit_cast<uint64_t>(static_cast<double>((x < static_cast<double>(i)) ? (i - 1) : i)); }
    } else if constexpr (I.op == Op::Ceil) {
        const double x = std::bit_cast<double>(r[I.src1]);
        if !consteval { r[I.dst] = std::bit_cast<uint64_t>(std::ceil(x)); }
        else { const int64_t i = static_cast<int64_t>(x); r[I.dst] = std::bit_cast<uint64_t>(static_cast<double>((x > static_cast<double>(i)) ? (i + 1) : i)); }
    } else if constexpr (I.op == Op::Round) {
        const double x = std::bit_cast<double>(r[I.src1]);
        if !consteval { r[I.dst] = std::bit_cast<uint64_t>(std::nearbyint(x)); }
        else { r[I.dst] = std::bit_cast<uint64_t>(static_cast<double>(static_cast<int64_t>(x + (x >= 0.0 ? 0.5 : -0.5)))); }
    } else if constexpr (I.op == Op::Trunc) {
        const double x = std::bit_cast<double>(r[I.src1]);
        if !consteval { r[I.dst] = std::bit_cast<uint64_t>(std::trunc(x)); }
        else { r[I.dst] = std::bit_cast<uint64_t>(static_cast<double>(static_cast<int64_t>(x))); }
    } else if constexpr (I.op == Op::Clz) {
        r[I.dst] = static_cast<uint64_t>(std::countl_zero(r[I.src1]));
    } else if constexpr (I.op == Op::Ctz) {
        r[I.dst] = static_cast<uint64_t>(std::countr_zero(r[I.src1]));
    } else if constexpr (I.op == Op::Popcnt) {
        r[I.dst] = static_cast<uint64_t>(std::popcount(r[I.src1]));
    } else if constexpr (I.op == Op::Rotl) {
        r[I.dst] = std::rotl(r[I.src1], static_cast<int>(r[I.src2] & 63U));
    } else if constexpr (I.op == Op::Rotr) {
        r[I.dst] = std::rotr(r[I.src1], static_cast<int>(r[I.src2] & 63U));
    } else if constexpr (I.op == Op::Bswap) {
        r[I.dst] = std::byteswap(r[I.src1]);
    } else if constexpr (I.op == Op::MulHi) {
        __extension__ using u128 = unsigned __int128;
        r[I.dst] = static_cast<uint64_t>((static_cast<u128>(r[I.src1]) * static_cast<u128>(r[I.src2])) >> 64);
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
    }
}

template <CompiledIR IR, std::size_t StartPC, std::size_t NRegs, std::size_t... Offs>
[[gnu::always_inline]] constexpr void run_straight_line_range(
    std::array<uint64_t, NRegs>& regs, std::index_sequence<Offs...>) noexcept {
    (exec_inst<IR.insts[StartPC + Offs]>(regs), ...);
}

template <CompiledIR IR, std::size_t NRegs, std::size_t... PCs>
[[gnu::always_inline]] constexpr void run_straight_line_seq(
    std::array<uint64_t, NRegs>& regs, std::index_sequence<PCs...>) noexcept {
    (exec_inst<IR.insts[PCs]>(regs), ...);
}

template <CompiledIR IR>
consteval auto extract_fallback_insts() noexcept {
    constexpr std::size_t kCount = IR.has_fallback ? (IR.inst_count - IR.fallback_pc) : 0;
    std::array<Inst, (kCount > 0 ? kCount : 1)> out{};
    for (std::size_t i = 0; i < kCount; ++i) {
        out[i] = IR.insts[IR.fallback_pc + i];
    }
    return out;
}

/// Single shared non-template cold fallback executor (keeps binary & .rodata tiny: ~30 KB vs 175 KB).
[[gnu::noinline]] inline void run_fallback_ops(
    const Inst* __restrict insts, std::size_t count, std::size_t base_pc, uint64_t* __restrict r) noexcept {
    auto f64 = [&](uint16_t idx) noexcept { return std::bit_cast<double>(r[idx]); };
    auto setf = [&](uint16_t idx, double v) noexcept { r[idx] = std::bit_cast<uint64_t>(v); };
    for (std::size_t off = 0; off < count; ) {
        const Inst& ins = insts[off++];
        switch (ins.op) {
            case Op::Nop: break;
            case Op::Ret: return;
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
            case Op::FDiv:   setf(ins.dst, f64(ins.src1) / f64(ins.src2)); break;
            case Op::Neg:
                if (is_float_type(ins.type)) setf(ins.dst, -f64(ins.src1));
                else r[ins.dst] = static_cast<uint64_t>(-static_cast<int64_t>(r[ins.src1]));
                break;
            case Op::BitAnd: r[ins.dst] = r[ins.src1] & r[ins.src2]; break;
            case Op::BitOr:  r[ins.dst] = r[ins.src1] | r[ins.src2]; break;
            case Op::BitXor: r[ins.dst] = r[ins.src1] ^ r[ins.src2]; break;
            case Op::AndNot: r[ins.dst] = (r[ins.src1] != 0) ? 0ULL : r[ins.src2]; break;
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
            case Op::Min:    setf(ins.dst, f64(ins.src1) < f64(ins.src2) ? f64(ins.src1) : f64(ins.src2)); break;
            case Op::Max:    setf(ins.dst, f64(ins.src1) > f64(ins.src2) ? f64(ins.src1) : f64(ins.src2)); break;
            case Op::Abs:    r[ins.dst] = r[ins.src1] & 0x7FFFFFFFFFFFFFFFULL; break;
            case Op::FastExp:     setf(ins.dst, l01q::quant::fast_exp(f64(ins.src1))); break;
            case Op::FastLog:     setf(ins.dst, l01q::quant::fast_log(f64(ins.src1))); break;
            case Op::FastSqrt:    setf(ins.dst, l01q::quant::fast_sqrt(f64(ins.src1))); break;
            case Op::FastErfc:    setf(ins.dst, l01q::quant::fast_erfc(f64(ins.src1))); break;
            case Op::FastAcos:    setf(ins.dst, l01q::quant::fast_acos(f64(ins.src1))); break;
            case Op::FastAtan2:   setf(ins.dst, l01q::quant::fast_atan2(f64(ins.src1), f64(ins.src2))); break;
#if L01Q_HAS_QUANT_EXTRA
            case Op::FastNormCdf: setf(ins.dst, l01q::quant::fast_norm_cdf(f64(ins.src1))); break;
            case Op::FastExpm1:   setf(ins.dst, l01q::quant::fast_expm1(f64(ins.src1))); break;
#endif
            case Op::FastRcp:     setf(ins.dst, 1.0 / f64(ins.src1)); break;
            case Op::FastRsqrt:    setf(ins.dst, 1.0 / l01q::quant::fast_sqrt(f64(ins.src1))); break;
            case Op::FastQroot:    setf(ins.dst, l01q::quant::fast_sqrt(l01q::quant::fast_sqrt(f64(ins.src1)))); break;
            case Op::FastExpSmall:    setf(ins.dst, l01q::quant::fast_exp(f64(ins.src1))); break;
            case Op::FastExpNegSmall: setf(ins.dst, l01q::quant::fast_exp(-f64(ins.src1))); break;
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
            case Op::JumpIfZero:  if (r[ins.src1] == 0) off = static_cast<std::size_t>(ins.imm) - base_pc; break;
            case Op::Jump:        off = static_cast<std::size_t>(ins.imm) - base_pc; break;
#if L01Q_HAS_QUANT_MC
            case Op::GbmMoments: {
                const uint16_t a = ins.src1;
                const auto m = l01q::quant::discrete_gbm_moments(
                    f64(a), f64(a + 1), f64(a + 2), f64(a + 3), static_cast<int>(f64(a + 4)));
                setf(ins.dst, m.M1); setf(ins.dst + 1, m.V); setf(ins.dst + 2, m.D);
                break;
            }
            case Op::McGbm: {
                const uint16_t a = ins.src1;
                const auto [p, se] = l01q::quant::mc_simulate_gbm(
                    f64(a), f64(a + 1), f64(a + 2), f64(a + 3), f64(a + 4), f64(a + 5),
                    static_cast<int>(f64(a + 6)), f64(a + 7) > 0.0,
                    static_cast<int>(f64(a + 8)), static_cast<int>(f64(a + 9)));
                setf(ins.dst, p); setf(ins.dst + 1, se);
                break;
            }
#endif
            default: break;
        }
    }
}

template <CompiledIR IR, std::size_t NRegs>
[[gnu::always_inline]] inline void run_fallback_ir(std::array<uint64_t, NRegs>& r) noexcept {
    if constexpr (IR.has_fallback) {
        static constexpr auto kFbInsts = extract_fallback_insts<IR>();
        run_fallback_ops(kFbInsts.data(), IR.inst_count - IR.fallback_pc, IR.fallback_pc, r.data());
    }
}

#if L01Q_HAS_HANDLES
template <CompiledIR IR, std::size_t NRegs, typename ArgsTuple, std::size_t... PCs>
[[gnu::always_inline]] constexpr void run_straight_line_handles_seq(
    std::array<uint64_t, NRegs>& regs, ArgsTuple& handles, std::index_sequence<PCs...>) noexcept {
    (exec_inst_with_handles<IR.insts[PCs]>(regs, handles, [&]() { exec_inst<IR.insts[PCs]>(regs); }), ...);
}
#endif

} // namespace detail

/// A compiled L01Q program lowered via C++23 templates to straight-line native code.
template <CompiledIR IR>
struct Program {
    static constexpr CompiledIR ir = IR;

    template <std::size_t Idx, typename T>
    [[gnu::always_inline]] static constexpr uint64_t pack_arg(const T& v) noexcept {
        if constexpr (is_handle_type(IR.param_types[Idx])) return 0ULL;
        else if constexpr (std::is_same_v<std::remove_cvref_t<T>, double>) return std::bit_cast<uint64_t>(v);
        else return static_cast<uint64_t>(v);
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

#if L01Q_HAS_HANDLES
        detail::run_straight_line_handles_seq<IR>(regs, handles, std::make_index_sequence<IR.inst_count>{});
#else
        detail::run_straight_line_seq<IR>(regs, std::make_index_sequence<IR.inst_count>{});
#endif
        if constexpr (IR.ret_count == 4) {
            return std::tuple<double, double, double, double>{
                std::bit_cast<double>(regs[IR.ret_reg]),
                std::bit_cast<double>(regs[IR.ret_reg2]),
                std::bit_cast<double>(regs[IR.ret_reg3]),
                std::bit_cast<double>(regs[IR.ret_reg4])
            };
        } else if constexpr (IR.ret_count == 3) {
            return std::tuple<double, double, double>{
                std::bit_cast<double>(regs[IR.ret_reg]),
                std::bit_cast<double>(regs[IR.ret_reg2]),
                std::bit_cast<double>(regs[IR.ret_reg3])
            };
        } else if constexpr (IR.ret_count == 2) {
            return std::pair<double, double>{
                std::bit_cast<double>(regs[IR.ret_reg]),
                std::bit_cast<double>(regs[IR.ret_reg2])
            };
        } else if constexpr (IR.ret_type == ValueType::F64) {
            return std::bit_cast<double>(regs[IR.ret_reg]);
        } else {
            return regs[IR.ret_reg];
        }
    }

#if L01Q_HAS_SIMD_U64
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
                for (std::size_t l = 0; l < kLanes; ++l) vregs.r[p][l] = in_span[i + l];
                ++p;
            })(ins), ...);
            detail::run_straight_line_vec_seq<IR>(vregs, std::make_index_sequence<IR.inst_count>{});
            for (std::size_t l = 0; l < kLanes; ++l) out[i + l] = vregs.r[IR.ret_reg][l];
        }
        for (; i < n; ++i) out[i] = (*this)(ins[i]...);
    }
#endif
};

template <FixedString Source>
consteval auto compile() {
    constexpr CompiledIR compiled = detail::compile_ir(Source.view());
    return Program<compiled>{};
}

[[nodiscard]] constexpr AuditReport audit(const CompiledIR& ir) noexcept {
    AuditReport r{};
    r.instrs = static_cast<uint16_t>(ir.inst_count);
    r.regs = static_cast<uint16_t>(ir.reg_count);
    r.branches = 0;
    r.idivs = 0;
    r.magic_divs = static_cast<uint16_t>(ir.magic_divs_emitted);
    r.selects = static_cast<uint16_t>(ir.selects_emitted);
    r.const_folds = static_cast<uint16_t>(ir.const_folds);
    r.unrolled_iters = static_cast<uint16_t>(ir.unrolled_iters);
    r.split_pc = ir.split_pc;
    r.live_split_regs = ir.live_split_count;
    return r;
}

template <CompiledIR IR>
consteval AuditReport audit(const Program<IR>&) noexcept {
    return audit(IR);
}

} // namespace l01q
