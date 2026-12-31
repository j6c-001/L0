#pragma once

#include <l01q/l01q.h>
#include <l01q/batch.h>

#include <cmath>
#include <cstdint>

namespace boids {

// =============================================================================
// 1. Consteval-Audited L01Q Kernels (0 branches, 0 hardware idivs)
// =============================================================================

/// 8-wide AVX2 Goertzel step across all 8 audio frequency bands simultaneously!
/// Computes: s = sample + coeff * s1 - s2 (all 8 bands in 1 AVX2 FMA step!).
constexpr auto kAudioGoertzelStep = l01q::compile<R"(
    fn goertzel_step(b: in_rec, sample: f64, out: out_rec) -> u64 {
        let s = sample + b.coeff * b.s1 - b.s2;
        out.s2 = b.s1;
        out.s1 = s;
        return 0;
    }
)">();

/// 8-wide AVX2 Goertzel final band energy magnitude:
/// mag = fast_sqrt(max(s1*s1 + s2*s2 - coeff*s1*s2, 0.0)) * norm
constexpr auto kAudioGoertzelMag = l01q::compile<R"(
    fn goertzel_mag(b: in_rec, out: out_rec) -> u64 {
        let p = b.s1 * b.s1 + b.s2 * b.s2 - b.coeff * b.s1 * b.s2;
        out.mag = fast_sqrt(max(p, 0.0)) * b.norm;
        return 0;
    }
)">();

/// 8-wide AVX2 Per-Species Audio Modulation & Routing Kernel (0 branches, 0 idivs!).
/// Computes each species' live audio envelope in either:
///   - ABS mode (mode < 0.5): tracks band_val * amt directly
///   - ADD mode (mode >= 0.5): accumulates transient hits + decays via fast_exp(-dt * decay)
/// Then branchlessly routes that modulation to the species' chosen target parameter:
///   0=BLOOM, 1=SEP, 2=COH, 3=ALI, 4=SPD, 5=FEAR
constexpr auto kSpeciesAudioMod = l01q::compile<R"(
    fn species_audio_mod(s: in_rec, dt: f64, out: out_rec) -> u64 {
        // Compute ABS vs ADD-with-decay envelope branchlessly
        let dec = fast_exp(-dt * max(s.decay, 0.2));
        let env_add = clamp(s.env * dec + s.burst * s.amt * 0.85, 0.0, 2.5);
        let env_abs = clamp(s.band * s.amt, 0.0, 2.5);
        let is_add  = s.mode > 0.5;
        let m       = if is_add { env_add } else { env_abs };

        // Branchless target routing (tgt: 0=BLOM, 1=SEP, 2=COH, 3=ALI, 4=SPD, 5=FEAR)
        let t0 = abs(s.tgt - 0.0) < 0.5;
        let t1 = abs(s.tgt - 1.0) < 0.5;
        let t2 = abs(s.tgt - 2.0) < 0.5;
        let t3 = abs(s.tgt - 3.0) < 0.5;
        let t4 = abs(s.tgt - 4.0) < 0.5;
        let t5 = abs(s.tgt - 5.0) < 0.5;

        out.env   = m;
        out.bloom = if t0 { s.base_bloom * (0.25 + m * 2.2) } else { s.base_bloom * 0.35 };
        out.sep   = if t1 { s.base_sep   * (0.65 + m * 2.8) } else { s.base_sep };
        out.coh   = if t2 { s.base_coh   * max(0.08, 1.35 - m * 0.95) } else { s.base_coh };
        out.ali   = if t3 { s.base_ali   * (0.50 + m * 1.4) } else { s.base_ali };
        out.spd   = if t4 { s.base_spd   * (0.75 + m * 0.95) } else { s.base_spd };
        out.fear  = if t5 { s.base_fear  * (0.35 + m * 2.4) } else { s.base_fear };
        return 0;
    }
)">();

/// 8-wide AVX2 3D Boids neighbor interaction kernel (runs 8 boids simultaneously!).
/// Calm steady-state: tight-ish aligned ribbons.
/// On musical bursts (driven by `sens` + band energy): cohesion relaxes and separation
/// + radial bloom surge so flocks dramatically spread apart, then smoothly regroup!
constexpr auto kBoidNeighborAccum = l01q::compile<R"(
    fn boid_neighbor(b: in_rec, out: out_rec) -> u64 {
        let valid = b.valid > 0.5;
        let dx = b.nx - b.x;
        let dy = b.ny - b.y;
        let dz = b.nz - b.z;
        let d2 = dx * dx + dy * dy + dz * dz + 0.35;
        let inv_d = fast_rsqrt(d2);
        let dist  = d2 * inv_d;

        let same = b.same > 0.5;
        let in_sep = dist < b.sep_r;
        let in_vis = dist < b.vis_r;

        // Smooth separation (gentle in steady state, dramatic expansion on music bursts)
        let sep_falloff = max(b.sep_r - dist, 0.0) * inv_d;
        let sep_w = if (valid & in_sep) { b.sep_w * sep_falloff * inv_d } else { 0.0 };
        let sfx = -dx * sep_w;
        let sfy = -dy * sep_w;
        let sfz = -dz * sep_w;

        // Same-species alignment + cohesion (keeps each species in a tight-ish sculptural ribbon!)
        let flock_ok = valid & same & in_vis;
        let coh_ok   = flock_ok & (dist > b.sep_r * 1.10);
        let ali_w = if flock_ok { b.ali_w } else { 0.0 };
        let coh_w = if coh_ok   { b.coh_w * inv_d } else { 0.0 };

        // Localized inter-species fear/hunt (parts flocks like a clean wake instead of chaos)
        let fear_r = b.vis_r * 0.95;
        let cross_ok = valid & (!same) & (dist < fear_r);
        let fear_falloff = max(fear_r - dist, 0.0) * inv_d;
        let cross_w = if cross_ok { b.pair_fear * fear_falloff * inv_d } else { 0.0 };

        out.fx = b.fx + sfx + (b.nvx - b.vx) * ali_w + dx * (coh_w + cross_w);
        out.fy = b.fy + sfy + (b.nvy - b.vy) * ali_w + dy * (coh_w + cross_w);
        out.fz = b.fz + sfz + (b.nvz - b.vz) * ali_w + dz * (coh_w + cross_w);
        return 0;
    }
)">();

/// 8-wide AVX2 3D Boids integration + multi-pattern 3D choreography (Figure-8 Lissajous,
/// DNA Helix, Toroidal Donut Vortex, Twin-Lobe Butterfly, Constellations) + musical bloom!
constexpr auto kBoidIntegrateBank = l01q::compile<R"(
    fn boid_integrate(b: in_rec, dt: f64, time: f64, sens: f64, mid: f64, beat: f64, out: out_rec) -> u64 {
        let band  = clamp(b.band_e * sens, 0.0, 2.5);
        let burst = clamp(b.burst_e * sens, 0.0, 2.5);

        // 1. Pull toward species' animated 3D choreography guide point (gx, gy, gz) + tangent flow (tx, ty, tz)
        let gdx = b.gx - b.x;
        let gdy = b.gy - b.y;
        let gdz = b.gz - b.z;
        let gd2 = gdx * gdx + gdy * gdy + gdz * gdz + 4.0;
        let g_inv = fast_rsqrt(gd2);
        let g_dist = gd2 * g_inv;
        // Relax guide pull during musical bursts so the flock dramatically spreads apart!
        let guide_pull = b.guide_w * max(0.15, 1.0 - burst * 0.70) * min(g_dist * 0.045, 2.2);

        // Local swirl around the guide point using cross(guide_dir, guide_axis)
        let to_g = vec3(gdx * g_inv, gdy * g_inv, gdz * g_inv);
        let axis = vec3(b.tx, b.ty, b.tz);
        let swirl = cross(to_g, axis);
        let swirl_mag = b.vortex_w * (0.65 + mid * sens * 0.90);

        // 2. Dramatic outward radial bloom from the flock's own centroid on musical hits!
        let cx_dx = b.x - b.cx;
        let cx_dy = b.y - b.cy;
        let cx_dz = b.z - b.cz;
        let c_inv = fast_rsqrt(cx_dx * cx_dx + cx_dy * cx_dy + cx_dz * cx_dz + 2.0);
        let bloom = burst * b.pulse_w;

        // Subtle organic 3D curl undulation
        let curl_x = fast_sin(time * 1.3 + b.y * 0.045) * (3.0 + band * 5.0);
        let curl_y = fast_cos(time * 1.5 + b.x * 0.040 + b.z * 0.040) * (3.0 + band * 5.0);
        let curl_z = fast_sin(time * 1.1 + b.x * 0.045) * (3.0 + band * 5.0);

        // Soft spherical boundary containment
        let d2 = b.x * b.x + b.y * b.y + b.z * b.z + 0.01;
        let inv_d = fast_rsqrt(d2);
        let dist  = d2 * inv_d;
        let over  = max(dist - 94.0, 0.0);
        let bound_f = over * over * 0.14;

        let raw_ax = b.fx + to_g.x * guide_pull + swirl.x * swirl_mag + cx_dx * c_inv * bloom + curl_x - b.x * inv_d * bound_f;
        let raw_ay = b.fy + to_g.y * guide_pull + swirl.y * swirl_mag + cx_dy * c_inv * bloom + curl_y - b.y * inv_d * bound_f;
        let raw_az = b.fz + to_g.z * guide_pull + swirl.z * swirl_mag + cx_dz * c_inv * bloom + curl_z - b.z * inv_d * bound_f;

        let max_acc = 105.0 + burst * 170.0;
        let a2 = raw_ax * raw_ax + raw_ay * raw_ay + raw_az * raw_az + 1e-4;
        let a_inv = fast_rsqrt(a2);
        let a_mag = a2 * a_inv;
        let a_scale = if a_mag > max_acc { max_acc * a_inv } else { 1.0 };

        let vx0 = b.vx + raw_ax * a_scale * dt;
        let vy0 = b.vy + raw_ay * a_scale * dt;
        let vz0 = b.vz + raw_az * a_scale * dt;
        let spd2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0 + 1e-4;
        let inv_s = fast_rsqrt(spd2);
        let spd = spd2 * inv_s;
        let max_s = b.max_spd * (0.95 + burst * 0.55 + beat * sens * 0.25);
        let min_s = b.max_spd * 0.55;
        let scale_v = clamp(spd, min_s, max_s) * inv_s;

        let nvx = vx0 * scale_v;
        let nvy = vy0 * scale_v;
        let nvz = vz0 * scale_v;

        out.x  = b.x + nvx * dt;
        out.y  = b.y + nvy * dt;
        out.z  = b.z + nvz * dt;
        out.vx = nvx;
        out.vy = nvy;
        out.vz = nvz;
        return 0;
    }
)">();

static_assert(l01q::audit(kAudioGoertzelStep).branches == 0 && l01q::audit(kAudioGoertzelStep).idivs == 0);
static_assert(l01q::audit(kAudioGoertzelMag).branches == 0 && l01q::audit(kAudioGoertzelMag).idivs == 0);
static_assert(l01q::audit(kSpeciesAudioMod).branches == 0 && l01q::audit(kSpeciesAudioMod).idivs == 0);
static_assert(l01q::audit(kBoidNeighborAccum).branches == 0 && l01q::audit(kBoidNeighborAccum).idivs == 0);
static_assert(l01q::audit(kBoidIntegrateBank).branches == 0 && l01q::audit(kBoidIntegrateBank).idivs == 0);

// =============================================================================
// 2. Scalar C++ Reference Implementations (for live B-key benchmark comparison!)
// =============================================================================

inline void boid_neighbor_scalar(
    int begin, int end,
    const float* x, const float* y, const float* z,
    const float* vx, const float* vy, const float* vz,
    const float* nx, const float* ny, const float* nz,
    const float* nvx, const float* nvy, const float* nvz,
    const float* valid, const float* same,
    const float* sep_r, const float* vis_r,
    const float* sep_w, const float* ali_w, const float* coh_w, const float* pair_fear,
    float* fx, float* fy, float* fz) noexcept {
    for (int i = begin; i < end; ++i) {
        if (valid[i] <= 0.5f) continue;
        const float dx = nx[i] - x[i], dy = ny[i] - y[i], dz = nz[i] - z[i];
        const float d2 = dx * dx + dy * dy + dz * dz + 0.35f;
        const float inv_d = 1.0f / std::sqrt(d2);
        const float dist = d2 * inv_d;
        if (dist < sep_r[i]) {
            const float sf = (sep_r[i] - dist) * inv_d;
            const float sw = sep_w[i] * sf * inv_d;
            fx[i] -= dx * sw; fy[i] -= dy * sw; fz[i] -= dz * sw;
        }
        if (same[i] > 0.5f) {
            if (dist < vis_r[i]) {
                const float cw = (dist > sep_r[i] * 1.10f) ? (coh_w[i] * inv_d) : 0.0f;
                fx[i] += (nvx[i] - vx[i]) * ali_w[i] + dx * cw;
                fy[i] += (nvy[i] - vy[i]) * ali_w[i] + dy * cw;
                fz[i] += (nvz[i] - vz[i]) * ali_w[i] + dz * cw;
            }
        } else {
            const float fr = vis_r[i] * 0.95f;
            if (dist < fr) {
                const float ff = (fr - dist) * inv_d;
                const float cw = pair_fear[i] * ff * inv_d;
                fx[i] += dx * cw; fy[i] += dy * cw; fz[i] += dz * cw;
            }
        }
    }
}

inline void boid_integrate_scalar(
    int begin, int end,
    float* x, float* y, float* z,
    float* vx, float* vy, float* vz,
    const float* fx, const float* fy, const float* fz,
    const float* vortex_w, const float* pulse_w, const float* guide_w, const float* max_spd,
    const float* band_e, const float* burst_e,
    const float* cx, const float* cy, const float* cz,
    const float* gx, const float* gy, const float* gz,
    const float* tx, const float* ty, const float* tz,
    float dt, float time, float sens, float mid, float beat) noexcept {
    for (int i = begin; i < end; ++i) {
        const float band  = std::fmax(0.0f, std::fmin(2.5f, band_e[i] * sens));
        const float burst = std::fmax(0.0f, std::fmin(2.5f, burst_e[i] * sens));

        const float gdx = gx[i] - x[i], gdy = gy[i] - y[i], gdz = gz[i] - z[i];
        const float gd  = std::sqrt(gdx * gdx + gdy * gdy + gdz * gdz + 4.0f);
        const float tgx = gdx / gd, tgy = gdy / gd, tgz = gdz / gd;
        const float gpull = guide_w[i] * std::fmax(0.15f, 1.0f - burst * 0.70f) * std::fmin(gd * 0.045f, 2.2f);

        const float swx = tgy * tz[i] - tgz * ty[i];
        const float swy = tgz * tx[i] - tgx * tz[i];
        const float swz = tgx * ty[i] - tgy * tx[i];
        const float smag = vortex_w[i] * (0.65f + mid * sens * 0.90f);

        const float cdx = x[i] - cx[i], cdy = y[i] - cy[i], cdz = z[i] - cz[i];
        const float cinv = 1.0f / std::sqrt(cdx * cdx + cdy * cdy + cdz * cdz + 2.0f);
        const float bloom = burst * pulse_w[i];

        const float curx = std::sin(time * 1.3f + y[i] * 0.045f) * (3.0f + band * 5.0f);
        const float cury = std::cos(time * 1.5f + x[i] * 0.040f + z[i] * 0.040f) * (3.0f + band * 5.0f);
        const float curz = std::sin(time * 1.1f + x[i] * 0.045f) * (3.0f + band * 5.0f);

        const float dist = std::sqrt(x[i] * x[i] + y[i] * y[i] + z[i] * z[i] + 0.01f);
        const float over = std::fmax(dist - 94.0f, 0.0f);
        const float bf = over * over * 0.14f;

        const float raw_ax = fx[i] + tgx * gpull + swx * smag + cdx * cinv * bloom + curx - (x[i] / dist) * bf;
        const float raw_ay = fy[i] + tgy * gpull + swy * smag + cdy * cinv * bloom + cury - (y[i] / dist) * bf;
        const float raw_az = fz[i] + tgz * gpull + swz * smag + cdz * cinv * bloom + curz - (z[i] / dist) * bf;
        const float max_acc = 105.0f + burst * 170.0f;
        const float amag = std::sqrt(raw_ax * raw_ax + raw_ay * raw_ay + raw_az * raw_az + 1e-4f);
        const float asc = (amag > max_acc) ? (max_acc / amag) : 1.0f;

        const float vx0 = vx[i] + raw_ax * asc * dt;
        const float vy0 = vy[i] + raw_ay * asc * dt;
        const float vz0 = vz[i] + raw_az * asc * dt;
        const float spd = std::sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0 + 1e-4f);
        const float max_s = max_spd[i] * (0.95f + burst * 0.55f + beat * sens * 0.25f);
        const float min_s = max_spd[i] * 0.55f;
        const float sv = std::fmax(min_s, std::fmin(max_s, spd)) / spd;

        vx[i] = vx0 * sv; vy[i] = vy0 * sv; vz[i] = vz0 * sv;
        x[i] += vx[i] * dt; y[i] += vy[i] * dt; z[i] += vz[i] * dt;
    }
}

} // namespace boids
