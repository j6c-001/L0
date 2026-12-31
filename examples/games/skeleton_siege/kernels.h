#pragma once

#include <l01q/l01q.h>
#include <l01q/batch.h>

#include <cmath>
#include <cstdint>

namespace siege {

// =============================================================================
// 1. Consteval-Audited L01Q Game Kernels (0 branches, 0 hardware idivs)
// =============================================================================

/// 8-wide AVX2 parallel distance-field relaxation over the closed-world nav grid.
/// Re-routes the entire arena immediately when any destructible barricade shatters!
constexpr auto kNavRelax = l01q::compile<R"(
    fn nav_relax(c: in_rec, out: out_rec) -> u64 {
        let best_ns = min(c.dn, c.ds);
        let best_ew = min(c.de, c.dw);
        let best_n  = min(best_ns, best_ew) + 1.0;
        let cand    = min(c.d, best_n);
        out.d = if c.blocked > 0.5 { 1e5 } else { cand };
        return 0;
    }
)">();

/// 8-wide AVX2 flow-field gradient vector (fx, fz) from relaxed distance field.
constexpr auto kNavGradient = l01q::compile<R"(
    fn nav_grad(c: in_rec, out: out_rec) -> u64 {
        let gx = c.dw - c.de;
        let gz = c.dn - c.ds;
        let len2 = gx * gx + gz * gz + 1e-6;
        let inv = fast_rsqrt(len2);
        let blocked = c.blocked > 0.5;
        out.fx = if blocked { 0.0 } else { gx * inv };
        out.fz = if blocked { 0.0 } else { gz * inv };
        return 0;
    }
)">();

/// 8-wide AVX2 NPC AI steering + archetype range/strafe + facing yaw + animation blend/phase.
constexpr auto kNpcSteer = l01q::compile<R"(
    fn npc_steer(n: in_rec, px: f64, pz: f64, dt: f64, time: f64, out: out_rec) -> u64 {
        let alive = n.hp > 0.0;
        let dx = px - n.x;
        let dz = pz - n.z;
        let dist2 = dx * dx + dz * dz + 0.01;
        let inv_d = fast_rsqrt(dist2);
        let dist  = dist2 * inv_d;
        let to_x  = dx * inv_d;
        let to_z  = dz * inv_d;

        // If within preferred firing range and has LOS, strafe; otherwise follow L01Q flow field
        let in_range = (dist < n.pref_r) & (n.los > 0.5);
        let strafe_s = if fast_sin(time * 1.4 + n.seed) > 0.0 { 1.0 } else { -1.0 };
        let sx = -to_z * strafe_s * 0.55;
        let sz =  to_x * strafe_s * 0.55;

        let dir_x = if in_range { sx } else { n.fx };
        let dir_z = if in_range { sz } else { n.fz };

        let target_spd = if in_range { n.max_spd * 0.45 } else { n.max_spd };
        let damp = 1.0 - min(dt * 6.0, 0.5);
        let nvx = n.vx * damp + (dir_x * target_spd) * min(dt * 6.0, 0.5);
        let nvz = n.vz * damp + (dir_z * target_spd) * min(dt * 6.0, 0.5);
        let nx  = n.x + nvx * dt;
        let nz  = n.z + nvz * dt;

        // Face player when in range / LOS, otherwise face movement direction
        let aim_x = if n.los > 0.5 { to_x } else { nvx };
        let aim_z = if n.los > 0.5 { to_z } else { nvz };
        let yaw = fast_atan2(aim_x, aim_z);

        // Compute Idle <-> Walk <-> Run animation weights and synchronized stride phase
        let cur_spd = fast_sqrt(nvx * nvx + nvz * nvz);
        let move_w = clamp(cur_spd / 6.0, 0.0, 1.0);
        let blend = clamp((cur_spd - 8.0) / 14.0, 0.0, 1.0);
        let stride_rate = 0.75 + blend * 0.65;
        let nphase = n.phase + dt * stride_rate * (0.25 + min(cur_spd / 16.0, 1.25));

        out.x      = if alive { nx } else { n.x };
        out.z      = if alive { nz } else { n.z };
        out.vx     = if alive { nvx } else { 0.0 };
        out.vz     = if alive { nvz } else { 0.0 };
        out.yaw    = if alive { yaw } else { n.yaw };
        out.blend  = if alive { blend } else { 0.0 };
        out.phase  = if alive { nphase } else { n.phase };
        out.move_w = if alive { move_w } else { 0.0 };
        return 0;
    }
)">();

/// 8-wide AVX2 analytical 2-Bone Arm IK (Shoulder -> Elbow -> Hand) using
/// fast_acos, fast_sin, fast_cos, fast_sqrt, fast_rsqrt, and vec3/dot/cross!
/// Points the aiming arm & weapon toward the 3D target (tx, ty, tz).
constexpr auto kArmIK2Bone = l01q::compile<R"(
    fn arm_ik_2bone(a: in_rec, out: out_rec) -> u64 {
        let s = vec3(a.sx, a.sy, a.sz);
        let t = vec3(a.tx, a.ty, a.tz);
        let to_t = vec3(t.x - s.x, t.y - s.y, t.z - s.z);
        let d2 = dot(to_t, to_t) + 1e-6;
        let inv_d = fast_rsqrt(d2);
        let raw_d = d2 * inv_d;

        // Direction from shoulder to target
        let dir = vec3(to_t.x * inv_d, to_t.y * inv_d, to_t.z * inv_d);

        // Clamp reach to slightly less than (L1 + L2) for natural elbow bend
        let l1 = a.l1;
        let l2 = a.l2;
        let reach = clamp(raw_d, abs(l1 - l2) + 0.05, (l1 + l2) * 0.96);

        // Law of cosines for shoulder angle alpha
        let cos_a = clamp((l1 * l1 + reach * reach - l2 * l2) / max(2.0 * l1 * reach, 1e-4), -1.0, 1.0);
        let ang_a = fast_acos(cos_a);
        let ca = fast_cos(ang_a);
        let sa = fast_sin(ang_a);

        // Bend pole vector: downward + slightly outward so elbow drops naturally
        let up = vec3(0.0, -1.0, 0.0);
        let side = cross(dir, up);
        let s_len2 = dot(side, side) + 1e-6;
        let s_inv  = fast_rsqrt(s_len2);
        let side_n = vec3(side.x * s_inv, side.y * s_inv, side.z * s_inv);
        let pole   = cross(side_n, dir);

        // Elbow & hand positions in world space
        let ex = s.x + (dir.x * ca + pole.x * sa) * l1;
        let ey = s.y + (dir.y * ca + pole.y * sa) * l1;
        let ez = s.z + (dir.z * ca + pole.z * sa) * l1;

        let hx = s.x + dir.x * reach;
        let hy = s.y + dir.y * reach;
        let hz = s.z + dir.z * reach;

        // Blend IK result by aim_weight (0 = pure BVH animation, 1 = full Arm IK)
        let w = clamp(a.w, 0.0, 1.0);
        let om = 1.0 - w;
        out.ex = om * a.orig_ex + w * ex;
        out.ey = om * a.orig_ey + w * ey;
        out.ez = om * a.orig_ez + w * ez;
        out.hx = om * a.orig_hx + w * hx;
        out.hy = om * a.orig_hy + w * hy;
        out.hz = om * a.orig_hz + w * hz;
        return 0;
    }
)">();

/// 8-wide AVX2 3D ballistic projectile step.
constexpr auto kBullet3DStep = l01q::compile<R"(
    fn bullet3d_step(b: in_rec, dt: f64, out: out_rec) -> u64 {
        let alive = b.life > 0.0;
        let nx = b.x + b.vx * dt;
        let ny = b.y + b.vy * dt;
        let nz = b.z + b.vz * dt;
        let nl = max(b.life - dt, 0.0);
        out.x    = if alive { nx } else { b.x };
        out.y    = if alive { ny } else { b.y };
        out.z    = if alive { nz } else { b.z };
        out.life = if alive { nl } else { 0.0 };
        return 0;
    }
)">();

/// 8-wide AVX2 3D explosion & bone-shard particle physics (gravity, floor bounce, fast_exp drag).
constexpr auto kParticle3DStep = l01q::compile<R"(
    fn particle3d_step(p: in_rec, dt: f64, out: out_rec) -> u64 {
        let alive = p.life > 0.0;
        let damp = fast_exp(-dt * 1.4);
        let vx1 = p.vx * damp;
        let vy1 = (p.vy - 36.0 * dt) * damp;
        let vz1 = p.vz * damp;

        let nx = p.x + vx1 * dt;
        let raw_y = p.y + vy1 * dt;
        let nz = p.z + vz1 * dt;

        // Branchless floor bounce at y = 0.2
        let hit_floor = raw_y < 0.2;
        let ny  = if hit_floor { 0.2 } else { raw_y };
        let nvy = if hit_floor { abs(vy1) * 0.45 } else { vy1 };
        let nvx = if hit_floor { vx1 * 0.72 } else { vx1 };
        let nvz = if hit_floor { vz1 * 0.72 } else { vz1 };
        let nl  = max(p.life - dt, 0.0);

        out.x    = if alive { nx } else { p.x };
        out.y    = if alive { ny } else { p.y };
        out.z    = if alive { nz } else { p.z };
        out.vx   = if alive { nvx } else { 0.0 };
        out.vy   = if alive { nvy } else { 0.0 };
        out.vz   = if alive { nvz } else { 0.0 };
        out.life = if alive { nl } else { 0.0 };
        return 0;
    }
)">();

static_assert(l01q::audit(kNavRelax).branches == 0 && l01q::audit(kNavRelax).idivs == 0);
static_assert(l01q::audit(kNavGradient).branches == 0 && l01q::audit(kNavGradient).idivs == 0);
static_assert(l01q::audit(kNpcSteer).branches == 0 && l01q::audit(kNpcSteer).idivs == 0);
static_assert(l01q::audit(kArmIK2Bone).branches == 0 && l01q::audit(kArmIK2Bone).idivs == 0);
static_assert(l01q::audit(kBullet3DStep).branches == 0 && l01q::audit(kBullet3DStep).idivs == 0);
static_assert(l01q::audit(kParticle3DStep).branches == 0 && l01q::audit(kParticle3DStep).idivs == 0);

// =============================================================================
// 2. Scalar C++ Reference Implementations (for live B-key FPS comparison!)
// =============================================================================

inline void nav_relax_scalar(
    int n, const float* d, const float* dn, const float* ds, const float* de, const float* dw,
    const float* blocked, float* out_d) noexcept {
    for (int i = 0; i < n; ++i) {
        if (blocked[i] > 0.5f) { out_d[i] = 1e5f; continue; }
        const float bn = std::fmin(std::fmin(dn[i], ds[i]), std::fmin(de[i], dw[i])) + 1.0f;
        out_d[i] = std::fmin(d[i], bn);
    }
}

inline void nav_grad_scalar(
    int n, const float* dn, const float* ds, const float* de, const float* dw,
    const float* blocked, float* fx, float* fz) noexcept {
    for (int i = 0; i < n; ++i) {
        if (blocked[i] > 0.5f) { fx[i] = 0.0f; fz[i] = 0.0f; continue; }
        const float gx = dw[i] - de[i];
        const float gz = dn[i] - ds[i];
        const float inv = 1.0f / std::sqrt(gx * gx + gz * gz + 1e-6f);
        fx[i] = gx * inv;
        fz[i] = gz * inv;
    }
}

inline void npc_steer_scalar(
    int n,
    float* x, float* z, float* vx, float* vz, float* yaw, float* blend, float* phase, float* move_w,
    const float* hp, const float* fx, const float* fz, const float* los,
    const float* pref_r, const float* max_spd, const float* seed,
    float px, float pz, float dt, float time) noexcept {
    const float alpha = std::fmin(dt * 6.0f, 0.5f);
    const float damp  = 1.0f - alpha;
    for (int i = 0; i < n; ++i) {
        if (hp[i] <= 0.0f) { vx[i] = vz[i] = blend[i] = move_w[i] = 0.0f; continue; }
        const float dx = px - x[i], dz = pz - z[i];
        const float dist = std::sqrt(dx * dx + dz * dz + 0.01f);
        const float to_x = dx / dist, to_z = dz / dist;
        const bool in_range = (dist < pref_r[i]) && (los[i] > 0.5f);
        const float ss = (std::sin(time * 1.4f + seed[i]) > 0.0f) ? 1.0f : -1.0f;
        const float dir_x = in_range ? (-to_z * ss * 0.55f) : fx[i];
        const float dir_z = in_range ? ( to_x * ss * 0.55f) : fz[i];
        const float tspd  = in_range ? (max_spd[i] * 0.45f) : max_spd[i];
        vx[i] = vx[i] * damp + dir_x * tspd * alpha;
        vz[i] = vz[i] * damp + dir_z * tspd * alpha;
        x[i] += vx[i] * dt;
        z[i] += vz[i] * dt;
        yaw[i] = (los[i] > 0.5f) ? std::atan2(to_x, to_z) : std::atan2(vx[i], vz[i]);
        const float spd = std::sqrt(vx[i] * vx[i] + vz[i] * vz[i]);
        move_w[i] = std::fmax(0.0f, std::fmin(1.0f, spd / 6.0f));
        blend[i] = std::fmax(0.0f, std::fmin(1.0f, (spd - 8.0f) / 14.0f));
        phase[i] += dt * (0.75f + blend[i] * 0.65f) * (0.25f + std::fmin(spd / 16.0f, 1.25f));
    }
}

inline void arm_ik_2bone_scalar(
    int n,
    const float* sx, const float* sy, const float* sz,
    const float* tx, const float* ty, const float* tz,
    const float* l1, const float* l2, const float* w,
    float* ex, float* ey, float* ez,
    float* hx, float* hy, float* hz) noexcept {
    for (int i = 0; i < n; ++i) {
        const float dx = tx[i] - sx[i], dy = ty[i] - sy[i], dz = tz[i] - sz[i];
        const float raw_d = std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float dirx = dx / raw_d, diry = dy / raw_d, dirz = dz / raw_d;
        const float reach = std::fmax(std::fabs(l1[i] - l2[i]) + 0.05f, std::fmin((l1[i] + l2[i]) * 0.96f, raw_d));
        const float cos_a = std::fmax(-1.0f, std::fmin(1.0f, (l1[i]*l1[i] + reach*reach - l2[i]*l2[i]) / std::fmax(2.0f * l1[i] * reach, 1e-4f)));
        const float ang = std::acos(cos_a);
        const float ca = std::cos(ang), sa = std::sin(ang);
        // cross(dir, (0,-1,0)) = (dirz, 0, -dirx)
        const float sl = std::sqrt(dirz * dirz + dirx * dirx + 1e-6f);
        const float snx = dirz / sl, snz = -dirx / sl;
        // cross(side_n, dir)
        const float px = -snz * diry;
        const float py = snz * dirx - snx * dirz;
        const float pz = snx * diry;
        const float nex = sx[i] + (dirx * ca + px * sa) * l1[i];
        const float ney = sy[i] + (diry * ca + py * sa) * l1[i];
        const float nez = sz[i] + (dirz * ca + pz * sa) * l1[i];
        const float nhx = sx[i] + dirx * reach;
        const float nhy = sy[i] + diry * reach;
        const float nhz = sz[i] + dirz * reach;
        const float wi = std::fmax(0.0f, std::fmin(1.0f, w[i]));
        const float om = 1.0f - wi;
        ex[i] = om * ex[i] + wi * nex; ey[i] = om * ey[i] + wi * ney; ez[i] = om * ez[i] + wi * nez;
        hx[i] = om * hx[i] + wi * nhx; hy[i] = om * hy[i] + wi * nhy; hz[i] = om * hz[i] + wi * nhz;
    }
}

inline void bullet3d_step_scalar(
    int n, float* x, float* y, float* z,
    const float* vx, const float* vy, const float* vz, float* life, float dt) noexcept {
    for (int i = 0; i < n; ++i) {
        if (life[i] <= 0.0f) continue;
        x[i] += vx[i] * dt; y[i] += vy[i] * dt; z[i] += vz[i] * dt;
        life[i] = std::fmax(life[i] - dt, 0.0f);
    }
}

inline void particle3d_step_scalar(
    int n, float* x, float* y, float* z,
    float* vx, float* vy, float* vz, float* life, float dt) noexcept {
    const float damp = std::exp(-dt * 1.4f);
    for (int i = 0; i < n; ++i) {
        if (life[i] <= 0.0f) { vx[i] = vy[i] = vz[i] = 0.0f; continue; }
        vx[i] *= damp;
        vy[i] = (vy[i] - 36.0f * dt) * damp;
        vz[i] *= damp;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
        if (y[i] < 0.2f) {
            y[i] = 0.2f;
            vy[i] = std::fabs(vy[i]) * 0.45f;
            vx[i] *= 0.72f;
            vz[i] *= 0.72f;
        }
        life[i] = std::fmax(life[i] - dt, 0.0f);
    }
}

} // namespace siege
