#include "baseline_fastmath.h"

#include <l01q/bench.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

namespace l01qbench {

RooflineMetrics measure_roofline() noexcept {
    RooflineMetrics m{};

    // 1. STREAM Triad: a[i] = b[i] + scalar * c[i] (3 * 4B = 12B/elem, 16 MB working set -> DRAM/L3)
    {
#if defined(__EMSCRIPTEN__)
        constexpr std::size_t kN = 1024 * 1024; // 4 MB per array
        constexpr int kIters = 6;
#else
        constexpr std::size_t kN = 4 * 1024 * 1024; // 16 MB per array (exceeds typical L3)
        constexpr int kIters = 10;
#endif
        std::vector<float> a(kN, 0.0f), b(kN, 1.5f), c(kN, 2.25f);
        const float scalar = 3.0f;
        float* __restrict pa = a.data();
        const float* __restrict pb = b.data();
        const float* __restrict pc = c.data();

        // Warmup
        for (std::size_t i = 0; i < kN; ++i) pa[i] = pb[i] + scalar * pc[i];
        l01q::do_not_optimize(pa[0]);

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
            #pragma omp simd
#endif
            for (std::size_t i = 0; i < kN; ++i) {
                pa[i] = pb[i] + scalar * pc[i];
            }
            l01q::do_not_optimize(pa[it & 15]);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        // 2 reads + 1 write = 12 bytes/elem (3 arrays)
        const double bytes = static_cast<double>(kN) * 12.0 * static_cast<double>(kIters);
        m.stream_triad_gbs = (sec > 0.0) ? (bytes / (sec * 1e9)) : 0.0;
    }

    // 2. Peak Single-Core F32 FMA GFLOP/s (8 independent vector streams to saturate FMA ports)
    {
        constexpr int kLanes = 64;
        alignas(64) float acc[kLanes];
        alignas(64) float mul[kLanes];
        alignas(64) float add[kLanes];
        for (int i = 0; i < kLanes; ++i) {
            acc[i] = 1.0f + 0.001f * static_cast<float>(i);
            mul[i] = 0.9999991f;
            add[i] = 0.0000013f;
        }
#if defined(__EMSCRIPTEN__)
        constexpr int kSteps = 200000;
#else
        constexpr int kSteps = 1000000;
#endif
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < kSteps; ++s) {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
            #pragma omp simd
#endif
            for (int i = 0; i < kLanes; ++i) {
                acc[i] = acc[i] * mul[i] + add[i];
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        l01q::do_not_optimize(acc[0]);
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        // 2 FLOPs per FMA (1 mul + 1 add)
        const double flops = static_cast<double>(kSteps) * static_cast<double>(kLanes) * 2.0;
        m.peak_fma_gflops = (sec > 0.0) ? (flops / (sec * 1e9)) : 0.0;
    }

    return m;
}

void fastmath_mat4_vec4(
    int n,
    const float* __restrict x, const float* __restrict y,
    const float* __restrict z, const float* __restrict w,
    float* __restrict ox, float* __restrict oy,
    float* __restrict oz, float* __restrict ow) noexcept {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
    #pragma omp simd
#endif
    for (int i = 0; i < n; ++i) {
        const float vx = x[i], vy = y[i], vz = z[i], vw = w[i];
        ox[i] =  0.8660254f * vx - 0.5000000f * vy + 0.1250000f * vz + 1.5000000f * vw;
        oy[i] =  0.5000000f * vx + 0.8660254f * vy - 0.2500000f * vz - 0.7500000f * vw;
        oz[i] = -0.1250000f * vx + 0.2500000f * vy + 0.9600000f * vz + 0.2500000f * vw;
        ow[i] =  0.0500000f * vx - 0.0250000f * vy + 0.1000000f * vz + 1.0000000f * vw;
    }
}

void fastmath_black_scholes(
    int n,
    const float* __restrict s, const float* __restrict k,
    const float* __restrict r, const float* __restrict v,
    const float* __restrict t, float* __restrict out_price) noexcept {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
    #pragma omp simd
#endif
    for (int i = 0; i < n; ++i) {
        const float si = s[i], ki = k[i], ri = r[i], vi = v[i], ti = t[i];
        const float vt = vi * std::sqrt(ti);
        const float d1 = (std::log(si / ki) + (ri + 0.5f * vi * vi) * ti) / vt;
        const float d2 = d1 - vt;
        const float nd1 = 0.5f * std::erfc(-d1 * kInvSqrt2);
        const float nd2 = 0.5f * std::erfc(-d2 * kInvSqrt2);
        out_price[i] = si * nd1 - ki * std::exp(-ri * ti) * nd2;
    }
}

void fastmath_bicubic(
    int n,
    const float* __restrict u, const float* __restrict v,
    float* __restrict out_vol) noexcept {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
    #pragma omp simd
#endif
    for (int i = 0; i < n; ++i) {
        const float x = u[i], y = v[i];
        const float r0 = 0.2200f + x * (-0.0850f + x * (0.0420f + x * (-0.0080f)));
        const float r1 = -0.0310f + x * ( 0.0190f + x * (-0.0070f + x * ( 0.0015f)));
        const float r2 =  0.0140f + x * (-0.0060f + x * ( 0.0025f + x * (-0.0004f)));
        const float r3 = -0.0030f + x * ( 0.0012f + x * (-0.0005f + x * ( 0.0001f)));
        out_vol[i] = r0 + y * (r1 + y * (r2 + y * r3));
    }
}

void fastmath_sdf_raymarch(
    int n,
    const float* __restrict dx, const float* __restrict dy,
    const float* __restrict dz, float* __restrict out_dist) noexcept {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
    #pragma omp simd
#endif
    for (int i = 0; i < n; ++i) {
        float t = 0.25f;
        const float rdx = dx[i], rdy = dy[i], rdz = dz[i];
        for (int s = 0; s < 12; ++s) {
            const float px = rdx * t;
            const float py = rdy * t;
            const float pz = rdz * t - 4.0f;
            const float d_sphere = std::sqrt(px * px + py * py + pz * pz) - 1.35f;
            const float d_floor  = py + 1.8f + 0.15f * std::sin(px * 1.5f) * std::cos(pz * 1.5f);
            const float d = d_sphere < d_floor ? d_sphere : d_floor;
            const float clamped = d < 0.0f ? 0.0f : (d > 2.5f ? 2.5f : d);
            t += clamped;
        }
        out_dist[i] = t;
    }
}

void fastmath_waveshaper(
    int n,
    const float* __restrict in_s, float* __restrict out_y) noexcept {
#if defined(_OPENMP) || defined(__GNUC__) || defined(__clang__)
    #pragma omp simd
#endif
    for (int i = 0; i < n; ++i) {
        const float raw = in_s[i] * 2.4f;
        const float x = raw < -4.0f ? -4.0f : (raw > 4.0f ? 4.0f : raw);
        const float e2x = std::exp(2.0f * x);
        const float sat = (e2x - 1.0f) / (e2x + 1.0f);
        const float harm = 0.08f * std::sin(x * 3.14159265f);
        const float y = sat + harm;
        out_y[i] = y < -1.0f ? -1.0f : (y > 1.0f ? 1.0f : y);
    }
}

} // namespace l01qbench
