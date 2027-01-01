#pragma once
// L01Q Animation & 3D Transform built-ins:
//   - Affine & camera builders: translate, scale, shear2, shear3, trs, look_at, perspective, ortho
//   - Quaternions: qmul, qconj, qrot, qaxis, qeuler, nlerp, slerp, qmat3, qmat4, qtwist
//   - Dual quaternions: dq, dq_from_rt, dq_mul, dq_norm, dq_transform, dq_blend (.real / .dual)
// All operations expand at compile time into flat scalar IR (0 new opcodes; auto-SIMD).
// Define L01Q_NO_ANIM (or L01Q_NO_LINALG / L01Q_MINIMAL) before including L01Q headers to omit.

#include <l01q/ir.h>
#include <l01q/lexer.h>

#include <array>
#include <cstdint>
#include <string_view>

namespace l01q::detail {

template <typename C, typename ValT>
constexpr bool try_parse_anim_builtin(C& c, std::string_view name, ValT& out) {
    // ── Affine & Camera Matrix Builders ───────────────────────────────────────
    if (name == "translate") {
        const ValT a = c.parse_expr();
        uint16_t tx = 0, ty = 0, tz = 0;
        if (a.vec_len == 3) {
            tx = a.elem_regs[0]; ty = a.elem_regs[1]; tz = a.elem_regs[2];
        } else {
            tx = a.reg;
            c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in translate");
            ty = c.parse_expr().reg;
            c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in translate");
            tz = c.parse_expr().reg;
        }
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after translate");
        const uint16_t z = c.emit_f64_imm(0.0), o = c.emit_f64_imm(1.0);
        out = ValT::make_mat(4, {o,z,z,tx, z,o,z,ty, z,z,o,tz, z,z,z,o});
        return true;
    }
    if (name == "scale") {
        const ValT a = c.parse_expr();
        const uint16_t z = c.emit_f64_imm(0.0), o = c.emit_f64_imm(1.0);
        if (c.cur.kind == TokKind::RParen) {
            c.advance();
            if (a.vec_len == 2) {
                std::array<uint16_t, 16> m{}; m[0]=a.elem_regs[0]; m[1]=z; m[2]=z; m[3]=a.elem_regs[1];
                out = ValT::make_mat(2, m);
                return true;
            }
            if (a.vec_len == 3) {
                out = ValT::make_mat(4, {a.elem_regs[0],z,z,z, z,a.elem_regs[1],z,z, z,z,a.elem_regs[2],z, z,z,z,o});
                return true;
            }
            out = ValT::make_mat(4, {a.reg,z,z,z, z,a.reg,z,z, z,z,a.reg,z, z,z,z,o});
            return true;
        }
        c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in scale");
        const ValT b = c.parse_expr();
        if (c.cur.kind == TokKind::RParen) {
            c.advance();
            std::array<uint16_t, 16> m{}; m[0]=a.reg; m[1]=z; m[2]=z; m[3]=b.reg;
            out = ValT::make_mat(2, m);
            return true;
        }
        c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in scale");
        const ValT cc = c.parse_expr();
        c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after scale");
        out = ValT::make_mat(4, {a.reg,z,z,z, z,b.reg,z,z, z,z,cc.reg,z, z,z,z,o});
        return true;
    }
    if (name == "shear2") {
        const ValT sx = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear2");
        const ValT sy = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after shear2");
        const uint16_t o = c.emit_f64_imm(1.0);
        std::array<uint16_t, 16> m{}; m[0]=o; m[1]=sx.reg; m[2]=sy.reg; m[3]=o;
        out = ValT::make_mat(2, m);
        return true;
    }
    if (name == "shear3") {
        const ValT xy = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear3");
        const ValT xz = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear3");
        const ValT yx = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear3");
        const ValT yz = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear3");
        const ValT zx = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in shear3");
        const ValT zy = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after shear3");
        const uint16_t o = c.emit_f64_imm(1.0);
        std::array<uint16_t, 16> m{};
        m[0]=o; m[1]=xy.reg; m[2]=xz.reg;
        m[3]=yx.reg; m[4]=o; m[5]=yz.reg;
        m[6]=zx.reg; m[7]=zy.reg; m[8]=o;
        out = ValT::make_mat(3, m);
        return true;
    }
    if (name == "trs") {
        const ValT t = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in trs");
        const ValT q = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in trs");
        const ValT s = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after trs");
        if (t.vec_len != 3 || q.vec_len != 4 || s.vec_len != 3) throw "l01q::Compiler: trs(t, q, s) requires vec3 t, vec4 q, vec3 s";
        const uint16_t x = q.elem_regs[0], y = q.elem_regs[1], z = q.elem_regs[2], w = q.elem_regs[3];
        const uint16_t two = c.emit_f64_imm(2.0), one = c.emit_f64_imm(1.0), z0 = c.emit_f64_imm(0.0);
        const uint16_t x2 = c.emit_fop(Op::Mul, two, x), y2 = c.emit_fop(Op::Mul, two, y), z2 = c.emit_fop(Op::Mul, two, z);
        const uint16_t xx = c.emit_fop(Op::Mul, x, x2), yy = c.emit_fop(Op::Mul, y, y2), zz = c.emit_fop(Op::Mul, z, z2);
        const uint16_t xy = c.emit_fop(Op::Mul, x, y2), xz = c.emit_fop(Op::Mul, x, z2), yz = c.emit_fop(Op::Mul, y, z2);
        const uint16_t wx = c.emit_fop(Op::Mul, w, x2), wy = c.emit_fop(Op::Mul, w, y2), wz = c.emit_fop(Op::Mul, w, z2);
        const uint16_t sx = s.elem_regs[0], sy = s.elem_regs[1], sz = s.elem_regs[2];
        std::array<uint16_t, 16> m{};
        m[0]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, yy, zz)), sx);
        m[1]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, xy, wz), sy);
        m[2]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Add, xz, wy), sz);
        m[3]  = t.elem_regs[0];
        m[4]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Add, xy, wz), sx);
        m[5]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, xx, zz)), sy);
        m[6]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, yz, wx), sz);
        m[7]  = t.elem_regs[1];
        m[8]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, xz, wy), sx);
        m[9]  = c.emit_fop(Op::Mul, c.emit_fop(Op::Add, yz, wx), sy);
        m[10] = c.emit_fop(Op::Mul, c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, xx, yy)), sz);
        m[11] = t.elem_regs[2];
        m[12] = z0; m[13] = z0; m[14] = z0; m[15] = one;
        out = ValT::make_mat(4, m);
        return true;
    }
    if (name == "look_at") {
        const ValT eye = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in look_at");
        const ValT tgt = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in look_at");
        const ValT up  = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after look_at");
        if (eye.vec_len != 3 || tgt.vec_len != 3 || up.vec_len != 3) throw "l01q::Compiler: look_at(eye, target, up) requires three vec3 operands";
        auto norm3 = [&](uint16_t vx, uint16_t vy, uint16_t vz) -> std::array<uint16_t, 3> {
            const uint16_t l2 = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, vx, vx), c.emit_fop(Op::Mul, vy, vy)), c.emit_fop(Op::Mul, vz, vz));
            const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, l2, c.emit_f64_imm(1e-30)));
            return {c.emit_fop(Op::Mul, vx, inv), c.emit_fop(Op::Mul, vy, inv), c.emit_fop(Op::Mul, vz, inv)};
        };
        auto cross3 = [&](const std::array<uint16_t, 3>& a, const std::array<uint16_t, 3>& b) -> std::array<uint16_t, 3> {
            return {
                c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, a[1], b[2]), c.emit_fop(Op::Mul, a[2], b[1])),
                c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, a[2], b[0]), c.emit_fop(Op::Mul, a[0], b[2])),
                c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, a[0], b[1]), c.emit_fop(Op::Mul, a[1], b[0]))
            };
        };
        auto dot3 = [&](const std::array<uint16_t, 3>& a, const std::array<uint16_t, 3>& b) -> uint16_t {
            return c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, a[0], b[0]), c.emit_fop(Op::Mul, a[1], b[1])), c.emit_fop(Op::Mul, a[2], b[2]));
        };
        const auto f = norm3(c.emit_fop(Op::Sub, tgt.elem_regs[0], eye.elem_regs[0]),
                             c.emit_fop(Op::Sub, tgt.elem_regs[1], eye.elem_regs[1]),
                             c.emit_fop(Op::Sub, tgt.elem_regs[2], eye.elem_regs[2]));
        const auto sr = cross3(f, {up.elem_regs[0], up.elem_regs[1], up.elem_regs[2]});
        const auto s  = norm3(sr[0], sr[1], sr[2]);
        const auto u  = cross3(s, f);
        const std::array<uint16_t, 3> ev{eye.elem_regs[0], eye.elem_regs[1], eye.elem_regs[2]};
        const uint16_t z0 = c.emit_f64_imm(0.0), one = c.emit_f64_imm(1.0);
        out = ValT::make_mat(4, {
            s[0], s[1], s[2], c.emit_fop(Op::Neg, dot3(s, ev)),
            u[0], u[1], u[2], c.emit_fop(Op::Neg, dot3(u, ev)),
            c.emit_fop(Op::Neg, f[0]), c.emit_fop(Op::Neg, f[1]), c.emit_fop(Op::Neg, f[2]), dot3(f, ev),
            z0, z0, z0, one
        });
        return true;
    }
    if (name == "perspective") {
        const ValT fov = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in perspective");
        const ValT asp = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in perspective");
        const ValT nr  = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in perspective");
        const ValT fr  = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after perspective");
        const uint16_t half = c.emit_fop(Op::Mul, fov.reg, c.emit_f64_imm(0.5));
        const uint16_t f = c.emit_fop(Op::FDiv, c.emit_fop(Op::FastCos, half), c.emit_fop(Op::FastSin, half));
        const uint16_t nf = c.emit_fop(Op::FDiv, c.emit_f64_imm(1.0), c.emit_fop(Op::Sub, nr.reg, fr.reg));
        const uint16_t z0 = c.emit_f64_imm(0.0);
        out = ValT::make_mat(4, {
            c.emit_fop(Op::FDiv, f, asp.reg), z0, z0, z0,
            z0, f, z0, z0,
            z0, z0, c.emit_fop(Op::Mul, c.emit_fop(Op::Add, fr.reg, nr.reg), nf),
            c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, c.emit_f64_imm(2.0), c.emit_fop(Op::Mul, fr.reg, nr.reg)), nf),
            z0, z0, c.emit_f64_imm(-1.0), z0
        });
        return true;
    }
    if (name == "ortho") {
        const ValT l = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in ortho");
        const ValT r = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in ortho");
        const ValT b = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in ortho");
        const ValT t = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in ortho");
        const ValT n = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in ortho");
        const ValT f = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after ortho");
        const uint16_t one = c.emit_f64_imm(1.0), two = c.emit_f64_imm(2.0), z0 = c.emit_f64_imm(0.0);
        const uint16_t rl = c.emit_fop(Op::FDiv, one, c.emit_fop(Op::Sub, r.reg, l.reg));
        const uint16_t tb = c.emit_fop(Op::FDiv, one, c.emit_fop(Op::Sub, t.reg, b.reg));
        const uint16_t fn = c.emit_fop(Op::FDiv, one, c.emit_fop(Op::Sub, f.reg, n.reg));
        out = ValT::make_mat(4, {
            c.emit_fop(Op::Mul, two, rl), z0, z0, c.emit_fop(Op::Neg, c.emit_fop(Op::Mul, c.emit_fop(Op::Add, r.reg, l.reg), rl)),
            z0, c.emit_fop(Op::Mul, two, tb), z0, c.emit_fop(Op::Neg, c.emit_fop(Op::Mul, c.emit_fop(Op::Add, t.reg, b.reg), tb)),
            z0, z0, c.emit_fop(Op::Neg, c.emit_fop(Op::Mul, two, fn)), c.emit_fop(Op::Neg, c.emit_fop(Op::Mul, c.emit_fop(Op::Add, f.reg, n.reg), fn)),
            z0, z0, z0, one
        });
        return true;
    }

    // ── Quaternions (vec4(x, y, z, w)) ────────────────────────────────────────
    if (name == "qmul") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qmul");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qmul");
        if (a.vec_len != 4 || b.vec_len != 4) throw "l01q::Compiler: qmul() requires two vec4 quaternions";
        const uint16_t ax = a.elem_regs[0], ay = a.elem_regs[1], az = a.elem_regs[2], aw = a.elem_regs[3];
        const uint16_t bx = b.elem_regs[0], by = b.elem_regs[1], bz = b.elem_regs[2], bw = b.elem_regs[3];
        const uint16_t rx = c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, aw, bx), c.emit_fop(Op::Mul, ax, bw)), c.emit_fop(Op::Mul, ay, bz)), c.emit_fop(Op::Mul, az, by));
        const uint16_t ry = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, aw, by), c.emit_fop(Op::Mul, ax, bz)), c.emit_fop(Op::Mul, ay, bw)), c.emit_fop(Op::Mul, az, bx));
        const uint16_t rz = c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, aw, bz), c.emit_fop(Op::Mul, ax, by)), c.emit_fop(Op::Mul, ay, bx)), c.emit_fop(Op::Mul, az, bw));
        const uint16_t rw = c.emit_fop(Op::Sub, c.emit_fop(Op::Sub, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, aw, bw), c.emit_fop(Op::Mul, ax, bx)), c.emit_fop(Op::Mul, ay, by)), c.emit_fop(Op::Mul, az, bz));
        out = ValT::make_vec(4, {rx, ry, rz, rw});
        return true;
    }
    if (name == "qrot") {
        const ValT q = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qrot");
        const ValT v = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qrot");
        if (q.vec_len != 4 || v.vec_len != 3) throw "l01q::Compiler: qrot(q, v) requires vec4 quaternion and vec3 vector";
        const uint16_t qx = q.elem_regs[0], qy = q.elem_regs[1], qz = q.elem_regs[2], qw = q.elem_regs[3];
        const uint16_t vx = v.elem_regs[0], vy = v.elem_regs[1], vz = v.elem_regs[2];
        const uint16_t two = c.emit_f64_imm(2.0);
        const uint16_t tx = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qy, vz), c.emit_fop(Op::Mul, qz, vy)));
        const uint16_t ty = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qz, vx), c.emit_fop(Op::Mul, qx, vz)));
        const uint16_t tz = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qx, vy), c.emit_fop(Op::Mul, qy, vx)));
        const uint16_t cx = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qy, tz), c.emit_fop(Op::Mul, qz, ty));
        const uint16_t cy = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qz, tx), c.emit_fop(Op::Mul, qx, tz));
        const uint16_t cz = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, qx, ty), c.emit_fop(Op::Mul, qy, tx));
        const uint16_t rx = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vx, c.emit_fop(Op::Mul, qw, tx)), cx);
        const uint16_t ry = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vy, c.emit_fop(Op::Mul, qw, ty)), cy);
        const uint16_t rz = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vz, c.emit_fop(Op::Mul, qw, tz)), cz);
        out = ValT::make_vec(3, {rx, ry, rz, 0});
        return true;
    }
    if (name == "nlerp") {
        const ValT q1 = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in nlerp");
        const ValT q2 = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in nlerp");
        const ValT t  = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after nlerp");
        if (q1.vec_len != 4 || q2.vec_len != 4) throw "l01q::Compiler: nlerp(q1, q2, t) requires two vec4 quaternions";
        uint16_t dp = c.emit_fop(Op::Mul, q1.elem_regs[0], q2.elem_regs[0]);
        for (uint8_t k = 1; k < 4; ++k) dp = c.emit_fop(Op::Add, dp, c.emit_fop(Op::Mul, q1.elem_regs[k], q2.elem_regs[k]));
        const uint16_t neg = c.alloc_reg(); c.emit(Inst{Op::Lt, ValueType::F64, neg, dp, c.emit_f64_imm(0.0), 0, 0, {}});
        const uint16_t sgn = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, sgn, neg, c.emit_f64_imm(-1.0), c.emit_f64_imm(1.0), 0, {}});
        ++c.ir.selects_emitted;
        const uint16_t omt = c.emit_fop(Op::Sub, c.emit_f64_imm(1.0), t.reg);
        std::array<uint16_t, 4> b{};
        uint16_t len2 = 0;
        for (uint8_t k = 0; k < 4; ++k) {
            const uint16_t q2s = c.emit_fop(Op::Mul, q2.elem_regs[k], sgn);
            b[k] = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, q1.elem_regs[k], omt), c.emit_fop(Op::Mul, q2s, t.reg));
            const uint16_t p = c.emit_fop(Op::Mul, b[k], b[k]);
            len2 = (k == 0) ? p : c.emit_fop(Op::Add, len2, p);
        }
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, len2, c.emit_f64_imm(1e-30)));
        std::array<uint16_t, 4> o{};
        for (uint8_t k = 0; k < 4; ++k) o[k] = c.emit_fop(Op::Mul, b[k], inv);
        out = ValT::make_vec(4, o);
        return true;
    }
    if (name == "qconj") {
        const ValT q = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qconj");
        if (q.vec_len != 4) throw "l01q::Compiler: qconj(q) requires a vec4 quaternion";
        out = ValT::make_vec(4, {c.emit_fop(Op::Neg, q.elem_regs[0]), c.emit_fop(Op::Neg, q.elem_regs[1]), c.emit_fop(Op::Neg, q.elem_regs[2]), q.elem_regs[3]});
        return true;
    }
    if (name == "qaxis") {
        const ValT ax = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qaxis");
        const ValT ang = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qaxis");
        if (ax.vec_len != 3) throw "l01q::Compiler: qaxis(axis, angle) requires a vec3 axis";
        const uint16_t len2 = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, ax.elem_regs[0], ax.elem_regs[0]), c.emit_fop(Op::Mul, ax.elem_regs[1], ax.elem_regs[1])), c.emit_fop(Op::Mul, ax.elem_regs[2], ax.elem_regs[2]));
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, len2, c.emit_f64_imm(1e-30)));
        const uint16_t half = c.emit_fop(Op::Mul, ang.reg, c.emit_f64_imm(0.5));
        const uint16_t s = c.emit_fop(Op::Mul, c.emit_fop(Op::FastSin, half), inv);
        const uint16_t cs = c.emit_fop(Op::FastCos, half);
        out = ValT::make_vec(4, {c.emit_fop(Op::Mul, ax.elem_regs[0], s), c.emit_fop(Op::Mul, ax.elem_regs[1], s), c.emit_fop(Op::Mul, ax.elem_regs[2], s), cs});
        return true;
    }
    if (name == "qeuler") {
        const ValT rx = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qeuler");
        const ValT ry = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qeuler");
        const ValT rz = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qeuler");
        const uint16_t half = c.emit_f64_imm(0.5);
        const uint16_t hx = c.emit_fop(Op::Mul, rx.reg, half), hy = c.emit_fop(Op::Mul, ry.reg, half), hz = c.emit_fop(Op::Mul, rz.reg, half);
        const uint16_t cx = c.emit_fop(Op::FastCos, hx), sx = c.emit_fop(Op::FastSin, hx);
        const uint16_t cy = c.emit_fop(Op::FastCos, hy), sy = c.emit_fop(Op::FastSin, hy);
        const uint16_t cz = c.emit_fop(Op::FastCos, hz), sz = c.emit_fop(Op::FastSin, hz);
        const uint16_t ox = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, sx, cy), cz), c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, cx, sy), sz));
        const uint16_t oy = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, cx, sy), cz), c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, sx, cy), sz));
        const uint16_t oz = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, cx, cy), sz), c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, sx, sy), cz));
        const uint16_t ow = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, cx, cy), cz), c.emit_fop(Op::Mul, c.emit_fop(Op::Mul, sx, sy), sz));
        out = ValT::make_vec(4, {ox, oy, oz, ow});
        return true;
    }
    if (name == "slerp") {
        const ValT q1 = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in slerp");
        const ValT q2 = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in slerp");
        const ValT t  = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after slerp");
        if (q1.vec_len != 4 || q2.vec_len != 4) throw "l01q::Compiler: slerp(q1, q2, t) requires two vec4 quaternions";
        uint16_t dp = c.emit_fop(Op::Mul, q1.elem_regs[0], q2.elem_regs[0]);
        for (uint8_t k = 1; k < 4; ++k) dp = c.emit_fop(Op::Add, dp, c.emit_fop(Op::Mul, q1.elem_regs[k], q2.elem_regs[k]));
        const uint16_t neg = c.alloc_reg(); c.emit(Inst{Op::Lt, ValueType::F64, neg, dp, c.emit_f64_imm(0.0), 0, 0, {}});
        const uint16_t sgn = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, sgn, neg, c.emit_f64_imm(-1.0), c.emit_f64_imm(1.0), 0, {}});
        ++c.ir.selects_emitted;
        const uint16_t dp_pos = c.emit_fop(Op::Min, c.emit_fop(Op::Mul, dp, sgn), c.emit_f64_imm(1.0));
        const uint16_t theta = c.emit_fop(Op::FastAcos, dp_pos);
        const uint16_t inv_sin = c.emit_fop(Op::FDiv, c.emit_f64_imm(1.0), c.emit_fop(Op::Max, c.emit_fop(Op::FastSin, theta), c.emit_f64_imm(1e-12)));
        const uint16_t omt = c.emit_fop(Op::Sub, c.emit_f64_imm(1.0), t.reg);
        const uint16_t w1_s = c.emit_fop(Op::Mul, c.emit_fop(Op::FastSin, c.emit_fop(Op::Mul, omt, theta)), inv_sin);
        const uint16_t w2_s = c.emit_fop(Op::Mul, c.emit_fop(Op::FastSin, c.emit_fop(Op::Mul, t.reg, theta)), inv_sin);
        const uint16_t near_lin = c.alloc_reg(); c.emit(Inst{Op::Gt, ValueType::F64, near_lin, dp_pos, c.emit_f64_imm(0.9995), 0, 0, {}});
        const uint16_t w1 = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, w1, near_lin, omt, w1_s, 0, {}});
        const uint16_t w2 = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, w2, near_lin, t.reg, w2_s, 0, {}});
        c.ir.selects_emitted += 2;
        std::array<uint16_t, 4> b{};
        uint16_t len2 = 0;
        for (uint8_t k = 0; k < 4; ++k) {
            const uint16_t q2s = c.emit_fop(Op::Mul, q2.elem_regs[k], sgn);
            b[k] = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, q1.elem_regs[k], w1), c.emit_fop(Op::Mul, q2s, w2));
            const uint16_t p = c.emit_fop(Op::Mul, b[k], b[k]);
            len2 = (k == 0) ? p : c.emit_fop(Op::Add, len2, p);
        }
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, len2, c.emit_f64_imm(1e-30)));
        std::array<uint16_t, 4> o{};
        for (uint8_t k = 0; k < 4; ++k) o[k] = c.emit_fop(Op::Mul, b[k], inv);
        out = ValT::make_vec(4, o);
        return true;
    }
    if (name == "qmat3" || name == "qmat4") {
        const ValT q = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qmat3/qmat4");
        if (q.vec_len != 4) throw "l01q::Compiler: qmat3/qmat4 requires a vec4 quaternion";
        const uint16_t x = q.elem_regs[0], y = q.elem_regs[1], z = q.elem_regs[2], w = q.elem_regs[3];
        const uint16_t two = c.emit_f64_imm(2.0), one = c.emit_f64_imm(1.0);
        const uint16_t x2 = c.emit_fop(Op::Mul, two, x), y2 = c.emit_fop(Op::Mul, two, y), z2 = c.emit_fop(Op::Mul, two, z);
        const uint16_t xx = c.emit_fop(Op::Mul, x, x2), yy = c.emit_fop(Op::Mul, y, y2), zz = c.emit_fop(Op::Mul, z, z2);
        const uint16_t xy = c.emit_fop(Op::Mul, x, y2), xz = c.emit_fop(Op::Mul, x, z2), yz = c.emit_fop(Op::Mul, y, z2);
        const uint16_t wx = c.emit_fop(Op::Mul, w, x2), wy = c.emit_fop(Op::Mul, w, y2), wz = c.emit_fop(Op::Mul, w, z2);
        const uint16_t r00 = c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, yy, zz));
        const uint16_t r01 = c.emit_fop(Op::Sub, xy, wz);
        const uint16_t r02 = c.emit_fop(Op::Add, xz, wy);
        const uint16_t r10 = c.emit_fop(Op::Add, xy, wz);
        const uint16_t r11 = c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, xx, zz));
        const uint16_t r12 = c.emit_fop(Op::Sub, yz, wx);
        const uint16_t r20 = c.emit_fop(Op::Sub, xz, wy);
        const uint16_t r21 = c.emit_fop(Op::Add, yz, wx);
        const uint16_t r22 = c.emit_fop(Op::Sub, one, c.emit_fop(Op::Add, xx, yy));
        std::array<uint16_t, 16> m{};
        if (name == "qmat3") {
            m[0]=r00; m[1]=r01; m[2]=r02;
            m[3]=r10; m[4]=r11; m[5]=r12;
            m[6]=r20; m[7]=r21; m[8]=r22;
            out = ValT::make_mat(3, m);
            return true;
        }
        const uint16_t zr = c.emit_f64_imm(0.0);
        out = ValT::make_mat(4, {r00,r01,r02,zr, r10,r11,r12,zr, r20,r21,r22,zr, zr,zr,zr,one});
        return true;
    }
    if (name == "qtwist") {
        const ValT q = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in qtwist");
        const ValT ax = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after qtwist");
        if (q.vec_len != 4 || ax.vec_len != 3) throw "l01q::Compiler: qtwist(q, axis) requires vec4 quat and vec3 axis";
        const uint16_t ax_l2 = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, ax.elem_regs[0], ax.elem_regs[0]), c.emit_fop(Op::Mul, ax.elem_regs[1], ax.elem_regs[1])), c.emit_fop(Op::Mul, ax.elem_regs[2], ax.elem_regs[2]));
        const uint16_t ax_inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, ax_l2, c.emit_f64_imm(1e-30)));
        const uint16_t nx = c.emit_fop(Op::Mul, ax.elem_regs[0], ax_inv);
        const uint16_t ny = c.emit_fop(Op::Mul, ax.elem_regs[1], ax_inv);
        const uint16_t nz = c.emit_fop(Op::Mul, ax.elem_regs[2], ax_inv);
        const uint16_t proj = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, q.elem_regs[0], nx), c.emit_fop(Op::Mul, q.elem_regs[1], ny)), c.emit_fop(Op::Mul, q.elem_regs[2], nz));
        const uint16_t px = c.emit_fop(Op::Mul, nx, proj), py = c.emit_fop(Op::Mul, ny, proj), pz = c.emit_fop(Op::Mul, nz, proj);
        const uint16_t pw = q.elem_regs[3];
        const uint16_t l2 = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, px, px), c.emit_fop(Op::Mul, py, py)), c.emit_fop(Op::Add, c.emit_fop(Op::Mul, pz, pz), c.emit_fop(Op::Mul, pw, pw)));
        const uint16_t degen = c.alloc_reg(); c.emit(Inst{Op::Lt, ValueType::F64, degen, l2, c.emit_f64_imm(1e-24), 0, 0, {}});
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, l2, c.emit_f64_imm(1e-30)));
        const uint16_t z0 = c.emit_f64_imm(0.0), one = c.emit_f64_imm(1.0);
        const uint16_t ox = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, ox, degen, z0, c.emit_fop(Op::Mul, px, inv), 0, {}});
        const uint16_t oy = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, oy, degen, z0, c.emit_fop(Op::Mul, py, inv), 0, {}});
        const uint16_t oz = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, oz, degen, z0, c.emit_fop(Op::Mul, pz, inv), 0, {}});
        const uint16_t ow = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, ow, degen, one, c.emit_fop(Op::Mul, pw, inv), 0, {}});
        c.ir.selects_emitted += 4;
        out = ValT::make_vec(4, {ox, oy, oz, ow});
        return true;
    }

    // ── Dual Quaternions (real in elem_regs[0..3], dual in elem_regs[4..7]) ───
    if (name == "dq") {
        const ValT qr = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq");
        const ValT qd = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq");
        if (qr.vec_len != 4 || qd.vec_len != 4) throw "l01q::Compiler: dq(real, dual) requires two vec4 quaternions";
        std::array<uint16_t, 16> regs{};
        for (uint8_t k = 0; k < 4; ++k) { regs[k] = qr.elem_regs[k]; regs[4 + k] = qd.elem_regs[k]; }
        out = ValT::make_dq(regs);
        return true;
    }
    if (name == "dq_from_rt") {
        const ValT q = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq_from_rt");
        const ValT t = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq_from_rt");
        if (q.vec_len != 4 || t.vec_len != 3) throw "l01q::Compiler: dq_from_rt(q, t) requires vec4 quat and vec3 translation";
        const uint16_t qx = q.elem_regs[0], qy = q.elem_regs[1], qz = q.elem_regs[2], qw = q.elem_regs[3];
        const uint16_t tx = t.elem_regs[0], ty = t.elem_regs[1], tz = t.elem_regs[2];
        const uint16_t h = c.emit_f64_imm(0.5);
        const uint16_t dx = c.emit_fop(Op::Mul, h, c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, tx, qw), c.emit_fop(Op::Mul, ty, qz)), c.emit_fop(Op::Mul, tz, qy)));
        const uint16_t dy = c.emit_fop(Op::Mul, h, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, ty, qw), c.emit_fop(Op::Mul, tx, qz)), c.emit_fop(Op::Mul, tz, qx)));
        const uint16_t dz = c.emit_fop(Op::Mul, h, c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, tz, qw), c.emit_fop(Op::Mul, tx, qy)), c.emit_fop(Op::Mul, ty, qx)));
        const uint16_t dw = c.emit_fop(Op::Mul, c.emit_f64_imm(-0.5), c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, tx, qx), c.emit_fop(Op::Mul, ty, qy)), c.emit_fop(Op::Mul, tz, qz)));
        std::array<uint16_t, 16> regs{};
        regs[0]=qx; regs[1]=qy; regs[2]=qz; regs[3]=qw;
        regs[4]=dx; regs[5]=dy; regs[6]=dz; regs[7]=dw;
        out = ValT::make_dq(regs);
        return true;
    }
    if (name == "dq_mul") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq_mul");
        const ValT b = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq_mul");
        if (!a.is_dq || !b.is_dq) throw "l01q::Compiler: dq_mul(a, b) requires two dual quaternions";
        auto qm = [&](uint16_t ax, uint16_t ay, uint16_t az, uint16_t aw,
                      uint16_t bx, uint16_t by, uint16_t bz, uint16_t bw) -> std::array<uint16_t, 4> {
            const uint16_t rx = c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, aw, bx), c.emit_fop(Op::Mul, ax, bw)), c.emit_fop(Op::Mul, ay, bz)), c.emit_fop(Op::Mul, az, by));
            const uint16_t ry = c.emit_fop(Op::Add, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, aw, by), c.emit_fop(Op::Mul, ax, bz)), c.emit_fop(Op::Mul, ay, bw)), c.emit_fop(Op::Mul, az, bx));
            const uint16_t rz = c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Add, c.emit_fop(Op::Mul, aw, bz), c.emit_fop(Op::Mul, ax, by)), c.emit_fop(Op::Mul, ay, bx)), c.emit_fop(Op::Mul, az, bw));
            const uint16_t rw = c.emit_fop(Op::Sub, c.emit_fop(Op::Sub, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, aw, bw), c.emit_fop(Op::Mul, ax, bx)), c.emit_fop(Op::Mul, ay, by)), c.emit_fop(Op::Mul, az, bz));
            return {rx, ry, rz, rw};
        };
        const auto rr = qm(a.elem_regs[0], a.elem_regs[1], a.elem_regs[2], a.elem_regs[3],
                           b.elem_regs[0], b.elem_regs[1], b.elem_regs[2], b.elem_regs[3]);
        const auto d1 = qm(a.elem_regs[0], a.elem_regs[1], a.elem_regs[2], a.elem_regs[3],
                           b.elem_regs[4], b.elem_regs[5], b.elem_regs[6], b.elem_regs[7]);
        const auto d2 = qm(a.elem_regs[4], a.elem_regs[5], a.elem_regs[6], a.elem_regs[7],
                           b.elem_regs[0], b.elem_regs[1], b.elem_regs[2], b.elem_regs[3]);
        std::array<uint16_t, 16> regs{};
        for (uint8_t k = 0; k < 4; ++k) {
            regs[k] = rr[k];
            regs[4 + k] = c.emit_fop(Op::Add, d1[k], d2[k]);
        }
        out = ValT::make_dq(regs);
        return true;
    }
    if (name == "dq_norm") {
        const ValT d = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq_norm");
        if (!d.is_dq) throw "l01q::Compiler: dq_norm(d) requires a dual quaternion";
        uint16_t len2 = c.emit_fop(Op::Mul, d.elem_regs[0], d.elem_regs[0]);
        for (uint8_t k = 1; k < 4; ++k) len2 = c.emit_fop(Op::Add, len2, c.emit_fop(Op::Mul, d.elem_regs[k], d.elem_regs[k]));
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, len2, c.emit_f64_imm(1e-30)));
        std::array<uint16_t, 16> regs{};
        uint16_t rd = 0;
        for (uint8_t k = 0; k < 4; ++k) {
            regs[k] = c.emit_fop(Op::Mul, d.elem_regs[k], inv);
            const uint16_t dk = c.emit_fop(Op::Mul, d.elem_regs[4 + k], inv);
            regs[4 + k] = dk;
            const uint16_t p = c.emit_fop(Op::Mul, regs[k], dk);
            rd = (k == 0) ? p : c.emit_fop(Op::Add, rd, p);
        }
        for (uint8_t k = 0; k < 4; ++k) regs[4 + k] = c.emit_fop(Op::Sub, regs[4 + k], c.emit_fop(Op::Mul, regs[k], rd));
        out = ValT::make_dq(regs);
        return true;
    }
    if (name == "dq_transform") {
        const ValT d = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq_transform");
        const ValT p = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq_transform");
        if (!d.is_dq || p.vec_len != 3) throw "l01q::Compiler: dq_transform(dq, p) requires a dual quaternion and vec3";
        const uint16_t rx = d.elem_regs[0], ry = d.elem_regs[1], rz = d.elem_regs[2], rw = d.elem_regs[3];
        const uint16_t dx = d.elem_regs[4], dy = d.elem_regs[5], dz = d.elem_regs[6], dw = d.elem_regs[7];
        const uint16_t vx = p.elem_regs[0], vy = p.elem_regs[1], vz = p.elem_regs[2];
        const uint16_t two = c.emit_f64_imm(2.0);
        const uint16_t tx = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, ry, vz), c.emit_fop(Op::Mul, rz, vy)));
        const uint16_t ty = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rz, vx), c.emit_fop(Op::Mul, rx, vz)));
        const uint16_t tz = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rx, vy), c.emit_fop(Op::Mul, ry, vx)));
        const uint16_t rpx = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vx, c.emit_fop(Op::Mul, rw, tx)), c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, ry, tz), c.emit_fop(Op::Mul, rz, ty)));
        const uint16_t rpy = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vy, c.emit_fop(Op::Mul, rw, ty)), c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rz, tx), c.emit_fop(Op::Mul, rx, tz)));
        const uint16_t rpz = c.emit_fop(Op::Add, c.emit_fop(Op::Add, vz, c.emit_fop(Op::Mul, rw, tz)), c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rx, ty), c.emit_fop(Op::Mul, ry, tx)));
        const uint16_t crx = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, ry, dz), c.emit_fop(Op::Mul, rz, dy));
        const uint16_t cry = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rz, dx), c.emit_fop(Op::Mul, rx, dz));
        const uint16_t crz = c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rx, dy), c.emit_fop(Op::Mul, ry, dx));
        const uint16_t tr_x = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rw, dx), c.emit_fop(Op::Mul, dw, rx)), crx));
        const uint16_t tr_y = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rw, dy), c.emit_fop(Op::Mul, dw, ry)), cry));
        const uint16_t tr_z = c.emit_fop(Op::Mul, two, c.emit_fop(Op::Add, c.emit_fop(Op::Sub, c.emit_fop(Op::Mul, rw, dz), c.emit_fop(Op::Mul, dw, rz)), crz));
        out = ValT::make_vec(3, {c.emit_fop(Op::Add, rpx, tr_x), c.emit_fop(Op::Add, rpy, tr_y), c.emit_fop(Op::Add, rpz, tr_z), 0});
        return true;
    }
    if (name == "dq_blend") {
        const ValT a = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq_blend");
        const ValT b = c.parse_expr(); c.expect(TokKind::Comma, "l01q::Compiler: expected ',' in dq_blend");
        const ValT t = c.parse_expr(); c.expect(TokKind::RParen, "l01q::Compiler: expected ')' after dq_blend");
        if (!a.is_dq || !b.is_dq) throw "l01q::Compiler: dq_blend(a, b, t) requires two dual quaternions";
        uint16_t dp = c.emit_fop(Op::Mul, a.elem_regs[0], b.elem_regs[0]);
        for (uint8_t k = 1; k < 4; ++k) dp = c.emit_fop(Op::Add, dp, c.emit_fop(Op::Mul, a.elem_regs[k], b.elem_regs[k]));
        const uint16_t neg = c.alloc_reg(); c.emit(Inst{Op::Lt, ValueType::F64, neg, dp, c.emit_f64_imm(0.0), 0, 0, {}});
        const uint16_t sgn = c.alloc_reg(); c.emit(Inst{Op::Select, ValueType::F64, sgn, neg, c.emit_f64_imm(-1.0), c.emit_f64_imm(1.0), 0, {}});
        ++c.ir.selects_emitted;
        const uint16_t omt = c.emit_fop(Op::Sub, c.emit_f64_imm(1.0), t.reg);
        const uint16_t ts = c.emit_fop(Op::Mul, t.reg, sgn);
        std::array<uint16_t, 16> regs{};
        uint16_t len2 = 0;
        for (uint8_t k = 0; k < 4; ++k) {
            regs[k]     = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, a.elem_regs[k],     omt), c.emit_fop(Op::Mul, b.elem_regs[k],     ts));
            regs[4 + k] = c.emit_fop(Op::Add, c.emit_fop(Op::Mul, a.elem_regs[4 + k], omt), c.emit_fop(Op::Mul, b.elem_regs[4 + k], ts));
            const uint16_t p = c.emit_fop(Op::Mul, regs[k], regs[k]);
            len2 = (k == 0) ? p : c.emit_fop(Op::Add, len2, p);
        }
        const uint16_t inv = c.emit_fop(Op::FastRsqrt, c.emit_fop(Op::Max, len2, c.emit_f64_imm(1e-30)));
        uint16_t rd = 0;
        for (uint8_t k = 0; k < 4; ++k) {
            regs[k]     = c.emit_fop(Op::Mul, regs[k], inv);
            regs[4 + k] = c.emit_fop(Op::Mul, regs[4 + k], inv);
            const uint16_t p = c.emit_fop(Op::Mul, regs[k], regs[4 + k]);
            rd = (k == 0) ? p : c.emit_fop(Op::Add, rd, p);
        }
        for (uint8_t k = 0; k < 4; ++k) regs[4 + k] = c.emit_fop(Op::Sub, regs[4 + k], c.emit_fop(Op::Mul, regs[k], rd));
        out = ValT::make_dq(regs);
        return true;
    }
    return false;
}

template <typename C, typename VarT, typename ValT>
constexpr bool try_parse_anim_member(C& c, const VarT& v, std::string_view member, ValT& out) {
    if (v.is_dq) {
        if (member == "real" || member == "dual") {
            const std::size_t base = (member == "real") ? 0 : 4;
            std::array<uint16_t, 4> qr{v.elem_regs[base], v.elem_regs[base + 1], v.elem_regs[base + 2], v.elem_regs[base + 3]};
            if (c.cur.kind == TokKind::Dot) {
                c.advance();
                if (c.cur.kind != TokKind::Ident) throw "l01q::Compiler: expected vector component after '.'";
                const std::string_view comp = c.cur.text;
                c.advance();
                if (comp == "x") { out = ValT{qr[0], ValueType::F64, false, 0}; return true; }
                if (comp == "y") { out = ValT{qr[1], ValueType::F64, false, 0}; return true; }
                if (comp == "z") { out = ValT{qr[2], ValueType::F64, false, 0}; return true; }
                if (comp == "w") { out = ValT{qr[3], ValueType::F64, false, 0}; return true; }
                throw "l01q::Compiler: invalid quaternion component (expected .x, .y, .z, or .w)";
            }
            out = ValT::make_vec(4, qr);
            return true;
        }
        throw "l01q::Compiler: invalid dual quaternion member (expected .real or .dual)";
    }
    return false;
}

} // namespace l01q::detail
