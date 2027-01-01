#pragma once
// L01Q Linear Algebra built-ins: vec2/vec3/vec4, mat2/mat3/mat4, dot, cross, length, distance,
// normalize, reflect, project, refract, outer, mul, transpose, trace, det, inverse, rot2/rot_x/y/z.
// All operations expand at compile time into flat scalar IR (0 new opcodes; auto-SIMD).
// Define L01Q_NO_LINALG (or L01Q_MINIMAL) before including L01Q headers to omit this module.

#include <l01q/ir.h>
#include <l01q/lexer.h>

#include <array>
#include <cstdint>
#include <string_view>

namespace l01q::detail {

template <typename C, typename ValT>
constexpr bool try_parse_linalg_builtin(C& c, std::string_view name, ValT& out) {
    if (name == "vec2") {
        const ValT x = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec2");
        const ValT y = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after vec2");
        out = ValT::make_vec(2, {x.reg, y.reg, 0, 0});
        return true;
    }
    if (name == "vec3") {
        const ValT x = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec3");
        const ValT y = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec3");
        const ValT z = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after vec3");
        out = ValT::make_vec(3, {x.reg, y.reg, z.reg, 0});
        return true;
    }
    if (name == "vec4") {
        const ValT x = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec4");
        const ValT y = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec4");
        const ValT z = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in vec4");
        const ValT w = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after vec4");
        out = ValT::make_vec(4, {x.reg, y.reg, z.reg, w.reg});
        return true;
    }
    if (name == "dot") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dot");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dot");
        if (a.vec_len == 0 || a.vec_len != b.vec_len) {
            throw "l01q::Compiler: dot() requires two matching vec operands";
        }
        uint16_t acc = c.emit_fop(Op::Mul, a.elem_regs[0], b.elem_regs[0]);
        for (uint8_t k = 1; k < a.vec_len; ++k) {
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, a.elem_regs[k], b.elem_regs[k]));
        }
        out = ValT{acc, ValueType::F64, false, 0};
        return true;
    }
    if (name == "cross") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in cross");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after cross");
        if (a.vec_len != 3 || b.vec_len != 3) {
            throw "l01q::Compiler: cross() requires two vec3 operands";
        }
        auto comp = [&](uint8_t i1, uint8_t i2) -> uint16_t {
            return c.emit_fop(Op::Sub,
                c.emit_fop(Op::Mul, a.elem_regs[i1], b.elem_regs[i2]),
                c.emit_fop(Op::Mul, a.elem_regs[i2], b.elem_regs[i1]));
        };
        const uint16_t rx = comp(1, 2), ry = comp(2, 0), rz = comp(0, 1);
        out = ValT::make_vec(3, {rx, ry, rz, 0});
        return true;
    }
    if (name == "length") {
        const ValT v = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after length");
        if (v.vec_len == 0) throw "l01q::Compiler: length() requires a vec2, vec3, or vec4 operand";
        uint16_t acc = c.emit_fop(Op::Mul, v.elem_regs[0], v.elem_regs[0]);
        for (uint8_t k = 1; k < v.vec_len; ++k) {
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, v.elem_regs[k], v.elem_regs[k]));
        }
        out = ValT{c.emit_fop(Op::FastSqrt, acc), ValueType::F64, false, 0};
        return true;
    }
    if (name == "distance") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in distance");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after distance");
        if (a.vec_len == 0 || a.vec_len != b.vec_len) throw "l01q::Compiler: distance() requires two matching vec operands";
        uint16_t acc = 0;
        for (uint8_t k = 0; k < a.vec_len; ++k) {
            const uint16_t d = c.emit_fop(Op::Sub, a.elem_regs[k], b.elem_regs[k]);
            const uint16_t p = c.emit_fop(Op::Mul, d, d);
            acc = (k == 0) ? p : c.emit_fop(Op::Add, acc, p);
        }
        out = ValT{c.emit_fop(Op::FastSqrt, acc), ValueType::F64, false, 0};
        return true;
    }
    if (name == "normalize") {
        const ValT v = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after normalize");
        if (v.vec_len == 0) throw "l01q::Compiler: normalize() requires a vec2, vec3, or vec4 operand";
        uint16_t acc = c.emit_fop(Op::Mul, v.elem_regs[0], v.elem_regs[0]);
        for (uint8_t k = 1; k < v.vec_len; ++k) {
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, v.elem_regs[k], v.elem_regs[k]));
        }
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, acc, c.emit_f64_imm(1e-30)));
        std::array<uint16_t, 4> out_r{};
        for (uint8_t k = 0; k < v.vec_len; ++k) out_r[k] = c.emit_fop(Op::Mul, v.elem_regs[k], inv);
        out = ValT::make_vec(v.vec_len, out_r);
        return true;
    }
    if (name == "reflect") {
        const ValT inc = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in reflect");
        const ValT nrm = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after reflect");
        if (inc.vec_len == 0 || inc.vec_len != nrm.vec_len) throw "l01q::Compiler: reflect() requires two matching vec operands";
        uint16_t dp = c.emit_fop(Op::Mul, inc.elem_regs[0], nrm.elem_regs[0]);
        for (uint8_t k = 1; k < inc.vec_len; ++k) {
            dp = c.emit_fop(Op::Add, dp, c.emit_fop(Op::Mul, inc.elem_regs[k], nrm.elem_regs[k]));
        }
        const uint16_t k2 = c.emit_fop(Op::Mul, c.emit_f64_imm(2.0), dp);
        std::array<uint16_t, 4> out_r{};
        for (uint8_t k = 0; k < inc.vec_len; ++k) {
            out_r[k] = c.emit_fop(Op::Sub, inc.elem_regs[k], c.emit_fop(Op::Mul, k2, nrm.elem_regs[k]));
        }
        out = ValT::make_vec(inc.vec_len, out_r);
        return true;
    }
    if (name == "project") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in project");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after project");
        if (a.vec_len == 0 || a.vec_len != b.vec_len) throw "l01q::Compiler: project() requires two matching vec operands";
        uint16_t ab = c.emit_fop(Op::Mul, a.elem_regs[0], b.elem_regs[0]);
        uint16_t bb = c.emit_fop(Op::Mul, b.elem_regs[0], b.elem_regs[0]);
        for (uint8_t k = 1; k < a.vec_len; ++k) {
            ab = c.emit_fop(Op::Add, ab, c.emit_fop(Op::Mul, a.elem_regs[k], b.elem_regs[k]));
            bb = c.emit_fop(Op::Add, bb, c.emit_fop(Op::Mul, b.elem_regs[k], b.elem_regs[k]));
        }
        const uint16_t sc = c.emit_fop(Op::FDiv, ab, c.emit_fop(Op::Max, bb, c.emit_f64_imm(1e-30)));
        std::array<uint16_t, 4> out_r{};
        for (uint8_t k = 0; k < a.vec_len; ++k) out_r[k] = c.emit_fop(Op::Mul, b.elem_regs[k], sc);
        out = ValT::make_vec(a.vec_len, out_r);
        return true;
    }
    if (name == "refract") {
        const ValT inc = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in refract");
        const ValT nrm = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in refract");
        const ValT eta = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after refract");
        if (inc.vec_len == 0 || inc.vec_len != nrm.vec_len) throw "l01q::Compiler: refract() requires two matching vec operands";
        uint16_t dni = c.emit_fop(Op::Mul, nrm.elem_regs[0], inc.elem_regs[0]);
        for (uint8_t k = 1; k < inc.vec_len; ++k) {
            dni = c.emit_fop(Op::Add, dni, c.emit_fop(Op::Mul, nrm.elem_regs[k], inc.elem_regs[k]));
        }
        const uint16_t one = c.emit_f64_imm(1.0);
        const uint16_t zero = c.emit_f64_imm(0.0);
        const uint16_t k_val = c.emit_fop(Op::Sub, one, c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, eta.reg, eta.reg), c.emit_fop(Op::Sub, one, c.emit_fop(Op::Mul, dni, dni))));
        const uint16_t k_pos = c.emit_fop(Op::Max, k_val, zero);
        const uint16_t fac = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, eta.reg, dni), c.emit_fop(Op::FastSqrt, k_pos));
        const uint16_t tir = c.alloc_reg();
        c.emit(Inst{Op::Lt, ValueType::F64, tir, k_val, zero, 0, 0, {}});
        std::array<uint16_t, 4> out_r{};
        for (uint8_t k = 0; k < inc.vec_len; ++k) {
            const uint16_t raw = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, eta.reg, inc.elem_regs[k]), c.emit_fop(Op::Mul, fac, nrm.elem_regs[k]));
            out_r[k] = c.alloc_reg();
            c.emit(Inst{Op::Select, ValueType::F64, out_r[k], tir, zero, raw, 0, {}});
            ++c.ir.selects_emitted;
        }
        out = ValT::make_vec(inc.vec_len, out_r);
        return true;
    }
    if (name == "mat2" || name == "mat3" || name == "mat4") {
        const uint8_t dim = (name == "mat2") ? 2 : ((name == "mat3") ? 3 : 4);
        std::array<uint16_t, 16> mregs{};
        const ValT first = c.parse_expr();
        if (first.vec_len == dim) {
            for (uint8_t col = 0; col < dim; ++col) mregs[col] = first.elem_regs[col];
            for (uint8_t r = 1; r < dim; ++r) {
                c.expect(TokKind::Comma, "l01q::Compiler: expected ',' between matrix row vectors");
                const ValT rv = c.parse_expr();
                if (rv.vec_len != dim) throw "l01q::Compiler: matrix row vector dimension mismatch";
                for (uint8_t col = 0; col < dim; ++col) mregs[r * dim + col] = rv.elem_regs[col];
            }
        } else {
            mregs[0] = first.reg;
            for (uint8_t i = 1; i < dim * dim; ++i) {
                c.expect(TokKind::Comma, "l01q::Compiler: expected ',' between matrix elements");
                mregs[i] = c.parse_expr().reg;
            }
        }
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after matrix constructor");
        out = ValT::make_mat(dim, mregs);
        return true;
    }
    if (name == "rot2") {
        const ValT a = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after rot2");
        const uint16_t cs = c.emit_fop(Op::FastCos, a.reg);
        const uint16_t sn = c.emit_fop(Op::FastSin, a.reg);
        const uint16_t nsn = c.emit_fop(Op::Neg, sn);
        std::array<uint16_t, 16> m{}; m[0] = cs; m[1] = nsn; m[2] = sn; m[3] = cs;
        out = ValT::make_mat(2, m);
        return true;
    }
    if (name == "rot_x" || name == "rot_y" || name == "rot_z") {
        const ValT a = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after rot_x/y/z");
        const uint16_t cs = c.emit_fop(Op::FastCos, a.reg);
        const uint16_t sn = c.emit_fop(Op::FastSin, a.reg);
        const uint16_t nsn = c.emit_fop(Op::Neg, sn);
        const uint16_t z = c.emit_f64_imm(0.0);
        const uint16_t o = c.emit_f64_imm(1.0);
        std::array<uint16_t, 16> m{};
        if (name == "rot_x") { m[0]=o; m[1]=z;  m[2]=z;  m[3]=z; m[4]=cs; m[5]=nsn; m[6]=z;   m[7]=sn; m[8]=cs; }
        if (name == "rot_y") { m[0]=cs; m[1]=z; m[2]=sn; m[3]=z; m[4]=o;  m[5]=z;   m[6]=nsn; m[7]=z;  m[8]=cs; }
        if (name == "rot_z") { m[0]=cs; m[1]=nsn; m[2]=z; m[3]=sn; m[4]=cs; m[5]=z; m[6]=z;   m[7]=z;  m[8]=o;  }
        out = ValT::make_mat(3, m);
        return true;
    }
    if (name == "outer") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in outer");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after outer");
        if (a.vec_len == 0 || a.vec_len != b.vec_len) throw "l01q::Compiler: outer() requires two matching vec operands";
        const uint8_t d = a.vec_len;
        std::array<uint16_t, 16> m{};
        for (uint8_t r = 0; r < d; ++r)
            for (uint8_t col = 0; col < d; ++col)
                m[r * d + col] = c.emit_fop(Op::Mul, a.elem_regs[r], b.elem_regs[col]);
        out = ValT::make_mat(d, m);
        return true;
    }
    if (name == "transpose") {
        const ValT M = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after transpose");
        if (M.mat_dim == 0) throw "l01q::Compiler: transpose() requires a mat2, mat3, or mat4 operand";
        const uint8_t d = M.mat_dim;
        std::array<uint16_t, 16> m{};
        for (uint8_t r = 0; r < d; ++r)
            for (uint8_t col = 0; col < d; ++col)
                m[r * d + col] = M.elem_regs[col * d + r]; // 0 instructions emitted!
        out = ValT::make_mat(d, m);
        return true;
    }
    if (name == "trace") {
        const ValT M = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after trace");
        if (M.mat_dim == 0) throw "l01q::Compiler: trace() requires a mat2, mat3, or mat4 operand";
        uint16_t acc = M.elem_regs[0];
        for (uint8_t i = 1; i < M.mat_dim; ++i) acc = c.emit_fop(Op::Add, acc, M.elem_regs[i * M.mat_dim + i]);
        out = ValT{acc, ValueType::F64, false, 0};
        return true;
    }
    if (name == "mul") {
        const ValT A = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in mul");
        const ValT B = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after mul");
        if (A.mat_dim > 0 && B.vec_len == A.mat_dim) {
            const uint8_t d = A.mat_dim;
            std::array<uint16_t, 4> vr{};
            for (uint8_t r = 0; r < d; ++r) {
                uint16_t acc = c.emit_fop(Op::Mul, A.elem_regs[r * d], B.elem_regs[0]);
                for (uint8_t k = 1; k < d; ++k)
                    acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, A.elem_regs[r * d + k], B.elem_regs[k]));
                vr[r] = acc;
            }
            out = ValT::make_vec(d, vr);
            return true;
        }
        if (A.mat_dim > 0 && B.mat_dim == A.mat_dim) {
            const uint8_t d = A.mat_dim;
            std::array<uint16_t, 16> mr{};
            for (uint8_t r = 0; r < d; ++r) {
                for (uint8_t col = 0; col < d; ++col) {
                    uint16_t acc = c.emit_fop(Op::Mul, A.elem_regs[r * d], B.elem_regs[col]);
                    for (uint8_t k = 1; k < d; ++k)
                        acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, A.elem_regs[r * d + k], B.elem_regs[k * d + col]));
                    mr[r * d + col] = acc;
                }
            }
            out = ValT::make_mat(d, mr);
            return true;
        }
        throw "l01q::Compiler: mul() requires (matN, vecN) or (matN, matN) of matching dimensions";
    }
    if (name == "det") {
        const ValT M = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after det");
        const auto& m = M.elem_regs;
        auto det2 = [&](uint16_t a, uint16_t b, uint16_t cc, uint16_t d) {
            return c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, a, d), c.emit_fop(Op::Mul, b, cc));
        };
        if (M.mat_dim == 2) {
            out = ValT{det2(m[0], m[1], m[2], m[3]), ValueType::F64, false, 0};
            return true;
        }
        if (M.mat_dim == 3) {
            const uint16_t t0 = c.emit_fop(Op::Mul, m[0], det2(m[4], m[5], m[7], m[8]));
            const uint16_t t1 = c.emit_fop(Op::Mul, m[1], det2(m[3], m[5], m[6], m[8]));
            const uint16_t t2 = c.emit_fop(Op::Mul, m[2], det2(m[3], m[4], m[6], m[7]));
            out = ValT{c.emit_fop(Op::Add, c.emit_fop(Op::Sub, t0, t1), t2), ValueType::F64, false, 0};
            return true;
        }
        if (M.mat_dim == 4) {
            const uint16_t s0 = det2(m[0], m[1], m[4], m[5]);
            const uint16_t s1 = det2(m[0], m[2], m[4], m[6]);
            const uint16_t s2 = det2(m[0], m[3], m[4], m[7]);
            const uint16_t s3 = det2(m[1], m[2], m[5], m[6]);
            const uint16_t s4 = det2(m[1], m[3], m[5], m[7]);
            const uint16_t s5 = det2(m[2], m[3], m[6], m[7]);
            const uint16_t c5 = det2(m[10], m[11], m[14], m[15]);
            const uint16_t c4 = det2(m[9],  m[11], m[13], m[15]);
            const uint16_t c3 = det2(m[9],  m[10], m[13], m[14]);
            const uint16_t c2 = det2(m[8],  m[11], m[12], m[15]);
            const uint16_t c1 = det2(m[8],  m[10], m[12], m[14]);
            const uint16_t c0 = det2(m[8],  m[9],  m[12], m[13]);
            uint16_t acc = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, s0, c5), c.emit_fop(Op::Mul, s1, c4));
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, s2, c3));
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, s3, c2));
            acc = c.emit_fop(Op::Sub, acc, c.emit_fop(Op::Mul, s4, c1));
            acc = c.emit_fop(Op::Add, acc, c.emit_fop(Op::Mul, s5, c0));
            out = ValT{acc, ValueType::F64, false, 0};
            return true;
        }
        throw "l01q::Compiler: det() requires a mat2, mat3, or mat4 operand";
    }
    if (name == "inverse") {
        const ValT M = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after inverse");
        const auto& m = M.elem_regs;
        auto det2 = [&](uint16_t a, uint16_t b, uint16_t cc, uint16_t d) {
            return c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, a, d), c.emit_fop(Op::Mul, b, cc));
        };
        auto safe_inv = [&](uint16_t d) -> uint16_t {
            const uint16_t ad = c.emit_fop(Op::Abs, d);
            const uint16_t tiny = c.alloc_reg();
            c.emit(Inst{Op::Lt, ValueType::F64, tiny, ad, c.emit_f64_imm(1e-30), 0, 0, {}});
            const uint16_t denom = c.alloc_reg();
            c.emit(Inst{Op::Select, ValueType::F64, denom, tiny, c.emit_f64_imm(1.0), d, 0, {}});
            ++c.ir.selects_emitted;
            const uint16_t inv = c.emit_fop(Op::FDiv, c.emit_f64_imm(1.0), denom);
            const uint16_t res = c.alloc_reg();
            c.emit(Inst{Op::Select, ValueType::F64, res, tiny, c.emit_f64_imm(0.0), inv, 0, {}});
            ++c.ir.selects_emitted;
            return res;
        };
        if (M.mat_dim == 2) {
            const uint16_t inv_d = safe_inv(det2(m[0], m[1], m[2], m[3]));
            std::array<uint16_t, 16> o{};
            o[0] = c.emit_fop(Op::Mul, m[3], inv_d);
            o[1] = c.emit_fop(Op::Mul, c.emit_fop(Op::Neg, m[1]), inv_d);
            o[2] = c.emit_fop(Op::Mul, c.emit_fop(Op::Neg, m[2]), inv_d);
            o[3] = c.emit_fop(Op::Mul, m[0], inv_d);
            out = ValT::make_mat(2, o);
            return true;
        }
        if (M.mat_dim == 3) {
            const uint16_t a00 = det2(m[4], m[5], m[7], m[8]);
            const uint16_t a01 = det2(m[2], m[1], m[8], m[7]);
            const uint16_t a02 = det2(m[1], m[2], m[4], m[5]);
            const uint16_t a10 = det2(m[5], m[3], m[8], m[6]);
            const uint16_t a11 = det2(m[0], m[2], m[6], m[8]);
            const uint16_t a12 = det2(m[2], m[0], m[5], m[3]);
            const uint16_t a20 = det2(m[3], m[4], m[6], m[7]);
            const uint16_t a21 = det2(m[1], m[0], m[7], m[6]);
            const uint16_t a22 = det2(m[0], m[1], m[3], m[4]);
            const uint16_t d3  = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, m[0], a00), c.emit_fop(Op::Mul, m[1], a10)), c.emit_fop(Op::Mul, m[2], a20));
            const uint16_t inv_d = safe_inv(d3);
            std::array<uint16_t, 16> o{};
            o[0] = c.emit_fop(Op::Mul, a00, inv_d); o[1] = c.emit_fop(Op::Mul, a01, inv_d); o[2] = c.emit_fop(Op::Mul, a02, inv_d);
            o[3] = c.emit_fop(Op::Mul, a10, inv_d); o[4] = c.emit_fop(Op::Mul, a11, inv_d); o[5] = c.emit_fop(Op::Mul, a12, inv_d);
            o[6] = c.emit_fop(Op::Mul, a20, inv_d); o[7] = c.emit_fop(Op::Mul, a21, inv_d); o[8] = c.emit_fop(Op::Mul, a22, inv_d);
            out = ValT::make_mat(3, o);
            return true;
        }
        if (M.mat_dim == 4) {
            const uint16_t s0 = det2(m[0], m[1], m[4], m[5]);
            const uint16_t s1 = det2(m[0], m[2], m[4], m[6]);
            const uint16_t s2 = det2(m[0], m[3], m[4], m[7]);
            const uint16_t s3 = det2(m[1], m[2], m[5], m[6]);
            const uint16_t s4 = det2(m[1], m[3], m[5], m[7]);
            const uint16_t s5 = det2(m[2], m[3], m[6], m[7]);
            const uint16_t c5 = det2(m[10], m[11], m[14], m[15]);
            const uint16_t c4 = det2(m[9],  m[11], m[13], m[15]);
            const uint16_t c3 = det2(m[9],  m[10], m[13], m[14]);
            const uint16_t c2 = det2(m[8],  m[11], m[12], m[15]);
            const uint16_t c1 = det2(m[8],  m[10], m[12], m[14]);
            const uint16_t c0 = det2(m[8],  m[9],  m[12], m[13]);
            uint16_t d4 = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, s0, c5), c.emit_fop(Op::Mul, s1, c4));
            d4 = c.emit_fop(Op::Add, d4, c.emit_fop(Op::Mul, s2, c3));
            d4 = c.emit_fop(Op::Add, d4, c.emit_fop(Op::Mul, s3, c2));
            d4 = c.emit_fop(Op::Sub, d4, c.emit_fop(Op::Mul, s4, c1));
            d4 = c.emit_fop(Op::Add, d4, c.emit_fop(Op::Mul, s5, c0));
            const uint16_t inv_d = safe_inv(d4);
            auto adj = [&](uint16_t x1, uint16_t y1, uint16_t x2, uint16_t y2, uint16_t x3, uint16_t y3, bool neg_all) -> uint16_t {
                uint16_t v = c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, x1, y1), c.emit_fop(Op::Mul, x2, y2)), c.emit_fop(Op::Mul, x3, y3));
                if (neg_all) v = c.emit_fop(Op::Neg, v);
                return c.emit_fop(Op::Mul, v, inv_d);
            };
            std::array<uint16_t, 16> o{};
            o[0]  = adj(m[5],  c5, m[6],  c4, m[7],  c3, false);
            o[1]  = adj(m[1],  c5, m[2],  c4, m[3],  c3, true);
            o[2]  = adj(m[13], s5, m[14], s4, m[15], s3, false);
            o[3]  = adj(m[9],  s5, m[10], s4, m[11], s3, true);
            o[4]  = adj(m[4],  c5, m[6],  c2, m[7],  c1, true);
            o[5]  = adj(m[0],  c5, m[2],  c2, m[3],  c1, false);
            o[6]  = adj(m[12], s5, m[14], s2, m[15], s1, true);
            o[7]  = adj(m[8],  s5, m[10], s2, m[11], s1, false);
            o[8]  = adj(m[4],  c4, m[5],  c2, m[7],  c0, false);
            o[9]  = adj(m[0],  c4, m[1],  c2, m[3],  c0, true);
            o[10] = adj(m[12], s4, m[13], s2, m[15], s0, false);
            o[11] = adj(m[8],  s4, m[9],  s2, m[11], s0, true);
            o[12] = adj(m[4],  c3, m[5],  c1, m[6],  c0, true);
            o[13] = adj(m[0],  c3, m[1],  c1, m[2],  c0, false);
            o[14] = adj(m[12], s3, m[13], s1, m[14], s0, true);
            o[15] = adj(m[8],  s3, m[9],  s1, m[10], s0, false);
            out = ValT::make_mat(4, o);
            return true;
        }
        throw "l01q::Compiler: inverse() requires a mat2, mat3, or mat4 operand";
    }
    return false;
}

template <typename C, typename VarT, typename ValT>
constexpr bool try_parse_linalg_member(C& c, const VarT& v, std::string_view member, ValT& out) {
    if (v.vec_len > 0) {
        if (member == "x") { out = ValT{v.elem_regs[0], ValueType::F64, false, 0}; return true; }
        if (member == "y") { out = ValT{v.elem_regs[1], ValueType::F64, false, 0}; return true; }
        if (member == "z" && v.vec_len >= 3) { out = ValT{v.elem_regs[2], ValueType::F64, false, 0}; return true; }
        if (member == "w" && v.vec_len >= 4) { out = ValT{v.elem_regs[3], ValueType::F64, false, 0}; return true; }
        throw "l01q::Compiler: invalid vector component (expected .x, .y, .z, or .w)";
    }
    if (v.mat_dim > 0) {
        if (member.size() == 2 && member[0] == 'r' && member[1] >= '0' && member[1] < static_cast<char>('0' + v.mat_dim)) {
            const uint8_t row = static_cast<uint8_t>(member[1] - '0');
            std::array<uint16_t, 4> rr{};
            for (uint8_t col = 0; col < v.mat_dim; ++col) rr[col] = v.elem_regs[row * v.mat_dim + col];
            if (c.cur.kind == TokKind::Dot) {
                c.advance();
                if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected vector component after '.'";
                const std::string_view comp = c.cur.text;
                c.advance();
                if (comp == "x") { out = ValT{rr[0], ValueType::F64, false, 0}; return true; }
                if (comp == "y") { out = ValT{rr[1], ValueType::F64, false, 0}; return true; }
                if (comp == "z" && v.mat_dim >= 3) { out = ValT{rr[2], ValueType::F64, false, 0}; return true; }
                if (comp == "w" && v.mat_dim >= 4) { out = ValT{rr[3], ValueType::F64, false, 0}; return true; }
                throw "l01q::Compiler: invalid vector component (expected .x, .y, .z, or .w)";
            }
            out = ValT::make_vec(v.mat_dim, rr);
            return true;
        }
        if (member.size() == 3 && member[0] == 'm' &&
            member[1] >= '0' && member[1] < static_cast<char>('0' + v.mat_dim) &&
            member[2] >= '0' && member[2] < static_cast<char>('0' + v.mat_dim)) {
            const uint8_t row = static_cast<uint8_t>(member[1] - '0');
            const uint8_t col = static_cast<uint8_t>(member[2] - '0');
            out = ValT{v.elem_regs[row * v.mat_dim + col], ValueType::F64, false, 0};
            return true;
        }
        throw "l01q::Compiler: invalid matrix member (expected .r0..r3 or .m00..m33)";
    }
    return false;
}

} // namespace l01q::detail
