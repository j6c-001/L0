#pragma once

#include <l01q/l01q.h>
#include <l01q/batch.h>

#include <cmath>
#include <cstdint>

namespace horde {

// =============================================================================
// Consteval-compiled L01Q Simulation Kernels (strictly branchless, zero idiv)
// =============================================================================

/// 8-wide AVX2 enemy steering + organic swirl + velocity damping + integration.
constexpr auto kEnemySteer = l01q::compile<R"(
    fn enemy_steer(e: in_rec, hx: f64, hy: f64, dt: f64, time: f64, out: out_rec) -> u64 {
        let alive = e.hp > 0.0;
        let dx = hx - e.x;
        let dy = hy - e.y;
        let dist2 = dx * dx + dy * dy + 1.0;
        let inv_d = fast_rsqrt(dist2);
        let dir_x = dx * inv_d;
        let dir_y = dy * inv_d;

        // Tangential organic swarm swirl
        let swirl = fast_sin(time * 2.3 + e.phase) * 0.42;
        let ax = (dir_x - dir_y * swirl) * e.spd;
        let ay = (dir_y + dir_x * swirl) * e.spd;

        let drag = 1.0 - min(dt * 3.8, 0.5);
        let nvx = e.vx * drag + ax * dt * 3.8;
        let nvy = e.vy * drag + ay * dt * 3.8;
        let nx = e.x + nvx * dt;
        let ny = e.y + nvy * dt;

        out.x  = if alive { nx } else { e.x };
        out.y  = if alive { ny } else { e.y };
        out.vx = if alive { nvx } else { 0.0 };
        out.vy = if alive { nvy } else { 0.0 };
        return 0;
    }
)">();

/// 8-wide AVX2 homing projectile steering using fast_atan2, fast_sin, fast_cos.
constexpr auto kBulletStep = l01q::compile<R"(
    fn bullet_step(b: in_rec, dt: f64, out: out_rec) -> u64 {
        let alive = b.life > 0.0;
        let cur_ang = fast_atan2(b.vy, b.vx);
        let tgt_ang = fast_atan2(b.ty - b.y, b.tx - b.x);
        let raw_diff = tgt_ang - cur_ang;
        // Branchless wrap angle diff into [-pi, pi]
        let pi = 3.14159265358979323846;
        let two_pi = 6.28318530717958647692;
        let d1 = if raw_diff > pi { raw_diff - two_pi } else { raw_diff };
        let diff = if d1 < -pi { d1 + two_pi } else { d1 };
        let turn = clamp(diff, -dt * 9.0, dt * 9.0);
        let ang = cur_ang + turn;

        let spd = 620.0;
        let nvx = fast_cos(ang) * spd;
        let nvy = fast_sin(ang) * spd;
        let nx = b.x + nvx * dt;
        let ny = b.y + nvy * dt;
        let nl = max(b.life - dt, 0.0);

        out.x    = if alive { nx } else { b.x };
        out.y    = if alive { ny } else { b.y };
        out.vx   = if alive { nvx } else { 0.0 };
        out.vy   = if alive { nvy } else { 0.0 };
        out.life = if alive { nl } else { 0.0 };
        return 0;
    }
)">();

/// 8-wide AVX2 particle physics with exponential drag + alpha fade (fast_exp).
constexpr auto kParticleStep = l01q::compile<R"(
    fn particle_step(p: in_rec, dt: f64, out: out_rec) -> u64 {
        let alive = p.life > 0.0;
        let damp = fast_exp(-dt * 2.8);
        let nvx = p.vx * damp;
        let nvy = p.vy * damp;
        let nx = p.x + nvx * dt;
        let ny = p.y + nvy * dt;
        let nl = max(p.life - dt, 0.0);

        out.x    = if alive { nx } else { p.x };
        out.y    = if alive { ny } else { p.y };
        out.vx   = if alive { nvx } else { 0.0 };
        out.vy   = if alive { nvy } else { 0.0 };
        out.life = if alive { nl } else { 0.0 };
        return 0;
    }
)">();

static_assert(l01q::audit(kEnemySteer).branches == 0 && l01q::audit(kEnemySteer).idivs == 0);
static_assert(l01q::audit(kBulletStep).branches == 0 && l01q::audit(kBulletStep).idivs == 0);
static_assert(l01q::audit(kParticleStep).branches == 0 && l01q::audit(kParticleStep).idivs == 0);

// =============================================================================
// Scalar C++ Reference Implementations (for live B-key FPS comparison!)
// =============================================================================

inline void enemy_steer_scalar(
    int n,
    float* __restrict x, float* __restrict y,
    float* __restrict vx, float* __restrict vy,
    const float* __restrict hp, const float* __restrict spd, const float* __restrict phase,
    float hx, float hy, float dt, float time) noexcept {
    const float drag = 1.0f - std::fmin(dt * 3.8f, 0.5f);
    for (int i = 0; i < n; ++i) {
        if (hp[i] <= 0.0f) { vx[i] = 0.0f; vy[i] = 0.0f; continue; }
        const float dx = hx - x[i];
        const float dy = hy - y[i];
        const float inv_d = 1.0f / std::sqrt(dx * dx + dy * dy + 1.0f);
        const float dir_x = dx * inv_d;
        const float dir_y = dy * inv_d;
        const float swirl = std::sin(time * 2.3f + phase[i]) * 0.42f;
        const float ax = (dir_x - dir_y * swirl) * spd[i];
        const float ay = (dir_y + dir_x * swirl) * spd[i];
        vx[i] = vx[i] * drag + ax * dt * 3.8f;
        vy[i] = vy[i] * drag + ay * dt * 3.8f;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
    }
}

inline void bullet_step_scalar(
    int n,
    float* __restrict x, float* __restrict y,
    float* __restrict vx, float* __restrict vy,
    float* __restrict life,
    const float* __restrict tx, const float* __restrict ty,
    float dt) noexcept {
    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    for (int i = 0; i < n; ++i) {
        if (life[i] <= 0.0f) { vx[i] = 0.0f; vy[i] = 0.0f; continue; }
        const float cur_ang = std::atan2(vy[i], vx[i]);
        const float tgt_ang = std::atan2(ty[i] - y[i], tx[i] - x[i]);
        float diff = tgt_ang - cur_ang;
        if (diff > kPi) diff -= kTwoPi;
        if (diff < -kPi) diff += kTwoPi;
        const float turn = std::fmax(-dt * 9.0f, std::fmin(dt * 9.0f, diff));
        const float ang = cur_ang + turn;
        vx[i] = std::cos(ang) * 620.0f;
        vy[i] = std::sin(ang) * 620.0f;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        life[i] = std::fmax(life[i] - dt, 0.0f);
    }
}

inline void particle_step_scalar(
    int n,
    float* __restrict x, float* __restrict y,
    float* __restrict vx, float* __restrict vy,
    float* __restrict life, float dt) noexcept {
    for (int i = 0; i < n; ++i) {
        if (life[i] <= 0.0f) { vx[i] = 0.0f; vy[i] = 0.0f; continue; }
        const float damp = std::exp(-dt * 2.8f);
        vx[i] *= damp;
        vy[i] *= damp;
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        life[i] = std::fmax(life[i] - dt, 0.0f);
    }
}

} // namespace horde
