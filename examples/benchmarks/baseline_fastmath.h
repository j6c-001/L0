#pragma once
// =============================================================================
// Standard Compiler Auto-Vectorization (-O3 -ffast-math -fopenmp-simd / libmvec)
// + Hardware Roofline Calibration (STREAM Triad GB/s & Peak FMA GFLOP/s)
// Compiled in its own translation unit with -ffast-math so the host compiler
// can emit full AVX2/SIMD128 + glibc libmvec vector calls without affecting
// IEEE-754 accuracy checks in the main benchmark harness.
// =============================================================================

namespace l01qbench {

struct RooflineMetrics {
    double stream_triad_gbs = 0.0;   // Memory bandwidth (GB/s) via STREAM Triad
    double peak_fma_gflops  = 0.0;   // Compute peak (GFLOP/s) via independent FMA chains
};

RooflineMetrics measure_roofline() noexcept;

void fastmath_mat4_vec4(
    int n,
    const float* __restrict x, const float* __restrict y,
    const float* __restrict z, const float* __restrict w,
    float* __restrict ox, float* __restrict oy,
    float* __restrict oz, float* __restrict ow) noexcept;

void fastmath_black_scholes(
    int n,
    const float* __restrict s, const float* __restrict k,
    const float* __restrict r, const float* __restrict v,
    const float* __restrict t, float* __restrict out_price) noexcept;

void fastmath_bicubic(
    int n,
    const float* __restrict u, const float* __restrict v,
    float* __restrict out_vol) noexcept;

void fastmath_sdf_raymarch(
    int n,
    const float* __restrict dx, const float* __restrict dy,
    const float* __restrict dz, float* __restrict out_dist) noexcept;

void fastmath_waveshaper(
    int n,
    const float* __restrict in_s, float* __restrict out_y) noexcept;

} // namespace l01qbench
