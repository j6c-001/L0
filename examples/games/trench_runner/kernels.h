#pragma once

#include <l01q/l01q.h>
#include <l01q/batch.h>

#include <cmath>

namespace trench {

// =============================================================================
// Consteval-compiled L01Q CPU 3D SDF Raymarcher (18 unrolled steps, 0 branches!)
// Runs 8 pixels simultaneously in AVX2 SimdF32 via l01q::run_soa<l01q::SimdF32>.
// =============================================================================

constexpr auto kRaymarchPixel = l01q::compile<R"(
    fn raymarch_pixel(
        ray: in_rec,
        cx: f64, cy: f64, cz: f64,
        bx: f64, by: f64, bz: f64,
        bolt_on: f64,
        out: out_rec
    ) -> u64 {
        let mut t: f64 = 0.4;
        let mut bolt_glow: f64 = 0.0;

        unroll for step in 0..18 {
            let px = cx + ray.dx * t;
            let py = cy + ray.dy * t;
            let pz = cz + ray.dz * t;

            // Curved synthwave canyon trench SDF
            let curve = fast_sin(pz * 0.14) * 3.0;
            let rx = px - curve;
            let d_walls = 5.4 - abs(rx);
            let floor_h = -2.5 + fast_sin(pz * 0.35) * 0.45 + fast_cos(rx * 0.55) * 0.30;
            let d_floor = py - floor_h;
            let d_ceil  = 4.2 - py;

            // Repeating overhanging canyon arches / pillars
            let d_arch = 2.05 + fast_sin(pz * 0.40) * fast_cos(rx * 0.62) * 1.45;
            let d_scene = min(min(d_walls, min(d_floor, d_ceil)), d_arch);

            // Accumulate volumetric glow around plasma bolt
            let dbx = px - bx;
            let dby = py - by;
            let dbz = pz - bz;
            let bdist2 = dbx * dbx + dby * dby + dbz * dbz;
            bolt_glow = bolt_glow + bolt_on * fast_rcp(1.0 + bdist2 * 3.5) * 0.18;

            t = t + clamp(d_scene, 0.0, 2.8);
        }

        // Shade final hit point branchlessly
        let hx = cx + ray.dx * t;
        let hy = cy + ray.dy * t;
        let hz = cz + ray.dz * t;
        let hcurve = fast_sin(hz * 0.14) * 3.0;
        let hrx = hx - hcurve;

        // Neon synthwave grid lines on canyon surfaces
        let gz = abs(fast_sin(hz * 1.8));
        let gx = abs(fast_sin(hrx * 1.8));
        let grid_z = if gz > 0.94 { 1.0 } else { 0.0 };
        let grid_x = if gx > 0.94 { 1.0 } else { 0.0 };
        let grid = max(grid_z, grid_x);

        // Height-based palette (cyan floor -> magenta walls -> deep violet sky)
        let h01 = clamp((hy + 2.6) * 0.18, 0.0, 1.0);
        let fog = fast_exp(-t * 0.058);

        let base_r = (0.10 + 0.75 * h01 + 0.55 * grid) * fog + 0.08 * (1.0 - fog);
        let base_g = (0.78 - 0.55 * h01 + 0.45 * grid) * fog + 0.03 * (1.0 - fog);
        let base_b = (0.95 - 0.15 * h01 + 0.35 * grid) * fog + 0.18 * (1.0 - fog);

        // Add plasma bolt bloom
        let glow = clamp(bolt_glow, 0.0, 1.4);
        out.r = clamp(base_r + glow * 1.15, 0.0, 1.0);
        out.g = clamp(base_g + glow * 0.95, 0.0, 1.0);
        out.b = clamp(base_b + glow * 0.35, 0.0, 1.0);
        return 0;
    }
)">();

static_assert(l01q::audit(kRaymarchPixel).branches == 0 && l01q::audit(kRaymarchPixel).idivs == 0);

/// Exact matching SDF in C++ for ship & bolt collision detection.
inline float trench_sdf_scalar(float px, float py, float pz) noexcept {
    const float curve = std::sin(pz * 0.14f) * 3.0f;
    const float rx = px - curve;
    const float d_walls = 5.4f - std::fabs(rx);
    const float floor_h = -2.5f + std::sin(pz * 0.35f) * 0.45f + std::cos(rx * 0.55f) * 0.30f;
    const float d_floor = py - floor_h;
    const float d_ceil  = 4.2f - py;
    const float d_arch  = 2.05f + std::sin(pz * 0.40f) * std::cos(rx * 0.62f) * 1.45f;
    return std::fmin(std::fmin(d_walls, std::fmin(d_floor, d_ceil)), d_arch);
}

/// Scalar C++ reference raymarcher (for live B-key FPS comparison!).
inline void raymarch_scalar(
    int n,
    const float* __restrict rdx, const float* __restrict rdy, const float* __restrict rdz,
    float cx, float cy, float cz,
    float bx, float by, float bz,
    float bolt_on,
    float* __restrict out_r, float* __restrict out_g, float* __restrict out_b) noexcept {
    for (int i = 0; i < n; ++i) {
        const float dx = rdx[i], dy = rdy[i], dz = rdz[i];
        float t = 0.4f;
        float bolt_glow = 0.0f;
        for (int step = 0; step < 18; ++step) {
            const float px = cx + dx * t;
            const float py = cy + dy * t;
            const float pz = cz + dz * t;
            const float d_scene = trench_sdf_scalar(px, py, pz);
            const float dbx = px - bx, dby = py - by, dbz = pz - bz;
            const float bdist2 = dbx * dbx + dby * dby + dbz * dbz;
            bolt_glow += bolt_on * (1.0f / (1.0f + bdist2 * 3.5f)) * 0.18f;
            t += std::fmax(0.0f, std::fmin(2.8f, d_scene));
        }
        const float hx = cx + dx * t;
        const float hy = cy + dy * t;
        const float hz = cz + dz * t;
        const float hrx = hx - std::sin(hz * 0.14f) * 3.0f;
        const float grid = (std::fabs(std::sin(hz * 1.8f)) > 0.94f || std::fabs(std::sin(hrx * 1.8f)) > 0.94f) ? 1.0f : 0.0f;
        const float h01 = std::fmax(0.0f, std::fmin(1.0f, (hy + 2.6f) * 0.18f));
        const float fog = std::exp(-t * 0.058f);
        const float glow = std::fmax(0.0f, std::fmin(1.4f, bolt_glow));

        const float base_r = (0.10f + 0.75f * h01 + 0.55f * grid) * fog + 0.08f * (1.0f - fog);
        const float base_g = (0.78f - 0.55f * h01 + 0.45f * grid) * fog + 0.03f * (1.0f - fog);
        const float base_b = (0.95f - 0.15f * h01 + 0.35f * grid) * fog + 0.18f * (1.0f - fog);

        out_r[i] = std::fmax(0.0f, std::fmin(1.0f, base_r + glow * 1.15f));
        out_g[i] = std::fmax(0.0f, std::fmin(1.0f, base_g + glow * 0.95f));
        out_b[i] = std::fmax(0.0f, std::fmin(1.0f, base_b + glow * 0.35f));
    }
}

} // namespace trench
