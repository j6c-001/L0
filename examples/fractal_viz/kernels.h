#pragma once
// L01Q consteval-compiled 4-wide AVX2 SimdF64 fractal kernels (4 iterations unrolled per call).
// Each kernel advances 4 complex pixels simultaneously with branchless lane freezing
// (escaped lanes freeze their z, iter, and orbit-trap distance for smooth continuous coloring).

#include <l01q/l01q.h>

namespace fractal {

// 1. Classic Mandelbrot: z = z^2 + c
inline constexpr auto kMandelbrot4 = l01q::compile<R"(
fn mandelbrot4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;
    let cr = p.cr;  let ci = p.ci;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let zr1 = select(a0, zr0 * zr0 - zi0 * zi0 + cr, zr0);
    let zi1 = select(a0, 2.0 * zr0 * zi0 + ci, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.15 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let zr2 = select(a1, zr1 * zr1 - zi1 * zi1 + cr, zr1);
    let zi2 = select(a1, 2.0 * zr1 * zi1 + ci, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.15 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let zr3 = select(a2, zr2 * zr2 - zi2 * zi2 + cr, zr2);
    let zi3 = select(a2, 2.0 * zr2 * zi2 + ci, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.15 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let zr4 = select(a3, zr3 * zr3 - zi3 * zi3 + cr, zr3);
    let zi4 = select(a3, 2.0 * zr3 * zi3 + ci, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.15 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + kr * 0.0; out.zi = zi4 + ki * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

// 2. Interactive Julia Set: z = z^2 + k (morph kr, ki live with Right-Drag or sliders!)
inline constexpr auto kJulia4 = l01q::compile<R"(
fn julia4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let zr1 = select(a0, zr0 * zr0 - zi0 * zi0 + kr, zr0);
    let zi1 = select(a0, 2.0 * zr0 * zi0 + ki, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.15 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let zr2 = select(a1, zr1 * zr1 - zi1 * zi1 + kr, zr1);
    let zi2 = select(a1, 2.0 * zr1 * zi1 + ki, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.15 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let zr3 = select(a2, zr2 * zr2 - zi2 * zi2 + kr, zr2);
    let zi3 = select(a2, 2.0 * zr2 * zi2 + ki, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.15 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let zr4 = select(a3, zr3 * zr3 - zi3 * zi3 + kr, zr3);
    let zi4 = select(a3, 2.0 * zr3 * zi3 + ki, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.15 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + p.cr * 0.0; out.zi = zi4 + p.ci * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

// 3. Burning Ship: z = (|Re(z)| + i|Im(z)|)^2 + c
inline constexpr auto kBurningShip4 = l01q::compile<R"(
fn burning_ship4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;
    let cr = p.cr;  let ci = p.ci;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let ar0 = abs(zr0); let ai0 = abs(zi0);
    let zr1 = select(a0, ar0 * ar0 - ai0 * ai0 + cr, zr0);
    let zi1 = select(a0, 2.0 * ar0 * ai0 + ci, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.12 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let ar1 = abs(zr1); let ai1 = abs(zi1);
    let zr2 = select(a1, ar1 * ar1 - ai1 * ai1 + cr, zr1);
    let zi2 = select(a1, 2.0 * ar1 * ai1 + ci, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.12 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let ar2 = abs(zr2); let ai2 = abs(zi2);
    let zr3 = select(a2, ar2 * ar2 - ai2 * ai2 + cr, zr2);
    let zi3 = select(a2, 2.0 * ar2 * ai2 + ci, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.12 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let ar3 = abs(zr3); let ai3 = abs(zi3);
    let zr4 = select(a3, ar3 * ar3 - ai3 * ai3 + cr, zr3);
    let zi4 = select(a3, 2.0 * ar3 * ai3 + ci, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.12 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + kr * 0.0; out.zi = zi4 + ki * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

// 4. Tricorn (Mandelbar): z = conj(z)^2 + c
inline constexpr auto kTricorn4 = l01q::compile<R"(
fn tricorn4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;
    let cr = p.cr;  let ci = p.ci;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let zr1 = select(a0, zr0 * zr0 - zi0 * zi0 + cr, zr0);
    let zi1 = select(a0, -2.0 * zr0 * zi0 + ci, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.15 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let zr2 = select(a1, zr1 * zr1 - zi1 * zi1 + cr, zr1);
    let zi2 = select(a1, -2.0 * zr1 * zi1 + ci, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.15 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let zr3 = select(a2, zr2 * zr2 - zi2 * zi2 + cr, zr2);
    let zi3 = select(a2, -2.0 * zr2 * zi2 + ci, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.15 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let zr4 = select(a3, zr3 * zr3 - zi3 * zi3 + cr, zr3);
    let zi4 = select(a3, -2.0 * zr3 * zi3 + ci, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.15 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + kr * 0.0; out.zi = zi4 + ki * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

// 5. Multibrot Cubic: z = z^3 + c
inline constexpr auto kMultibrot3_4 = l01q::compile<R"(
fn multibrot3_4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;
    let cr = p.cr;  let ci = p.ci;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let r2_0 = zr0 * zr0; let i2_0 = zi0 * zi0;
    let zr1 = select(a0, zr0 * (r2_0 - 3.0 * i2_0) + cr, zr0);
    let zi1 = select(a0, zi0 * (3.0 * r2_0 - i2_0) + ci, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.15 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let r2_1 = zr1 * zr1; let i2_1 = zi1 * zi1;
    let zr2 = select(a1, zr1 * (r2_1 - 3.0 * i2_1) + cr, zr1);
    let zi2 = select(a1, zi1 * (3.0 * r2_1 - i2_1) + ci, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.15 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let r2_2 = zr2 * zr2; let i2_2 = zi2 * zi2;
    let zr3 = select(a2, zr2 * (r2_2 - 3.0 * i2_2) + cr, zr2);
    let zi3 = select(a2, zi2 * (3.0 * r2_2 - i2_2) + ci, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.15 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let r2_3 = zr3 * zr3; let i2_3 = zi3 * zi3;
    let zr4 = select(a3, zr3 * (r2_3 - 3.0 * i2_3) + cr, zr3);
    let zi4 = select(a3, zi3 * (3.0 * r2_3 - i2_3) + ci, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.15 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + kr * 0.0; out.zi = zi4 + ki * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

// 6. Celtic Fractal: z = |Re(z^2)| + i * Im(z^2) + c
inline constexpr auto kCeltic4 = l01q::compile<R"(
fn celtic4(p: in_rec, kr: f64, ki: f64, out: out_rec) -> u64 {
    let bail = 256.0;
    let zr0 = p.zr; let zi0 = p.zi; let it0 = p.it; let tr0 = p.trap;
    let cr = p.cr;  let ci = p.ci;

    let a0 = (zr0 * zr0 + zi0 * zi0) < bail;
    let zr1 = select(a0, abs(zr0 * zr0 - zi0 * zi0) + cr, zr0);
    let zi1 = select(a0, 2.0 * zr0 * zi0 + ci, zi0);
    let it1 = select(a0, it0 + 1.0, it0);
    let tr1 = select(a0, min(tr0, min(abs(zr1), abs(zi1)) + 0.15 * (zr1 * zr1 + zi1 * zi1)), tr0);

    let a1 = (zr1 * zr1 + zi1 * zi1) < bail;
    let zr2 = select(a1, abs(zr1 * zr1 - zi1 * zi1) + cr, zr1);
    let zi2 = select(a1, 2.0 * zr1 * zi1 + ci, zi1);
    let it2 = select(a1, it1 + 1.0, it1);
    let tr2 = select(a1, min(tr1, min(abs(zr2), abs(zi2)) + 0.15 * (zr2 * zr2 + zi2 * zi2)), tr1);

    let a2 = (zr2 * zr2 + zi2 * zi2) < bail;
    let zr3 = select(a2, abs(zr2 * zr2 - zi2 * zi2) + cr, zr2);
    let zi3 = select(a2, 2.0 * zr2 * zi2 + ci, zi2);
    let it3 = select(a2, it2 + 1.0, it2);
    let tr3 = select(a2, min(tr2, min(abs(zr3), abs(zi3)) + 0.15 * (zr3 * zr3 + zi3 * zi3)), tr2);

    let a3 = (zr3 * zr3 + zi3 * zi3) < bail;
    let zr4 = select(a3, abs(zr3 * zr3 - zi3 * zi3) + cr, zr3);
    let zi4 = select(a3, 2.0 * zr3 * zi3 + ci, zi3);
    let it4 = select(a3, it3 + 1.0, it3);
    let tr4 = select(a3, min(tr3, min(abs(zr4), abs(zi4)) + 0.15 * (zr4 * zr4 + zi4 * zi4)), tr3);

    out.zr = zr4 + kr * 0.0; out.zi = zi4 + ki * 0.0; out.it = it4; out.trap = tr4;
    return 0;
}
)">();

} // namespace fractal
