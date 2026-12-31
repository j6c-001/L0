// L01Q Horde Survivor WebAssembly Bridge
// Runs the exact consteval L01Q kernels: kEnemySteer, kBulletStep, kParticleStep!

#include "../kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

constexpr int kMaxEnemies = 12000;
constexpr int kMaxBullets = 128;
constexpr int kMaxParts   = 1024;
constexpr float kWorldW = 1200.0f, kWorldH = 720.0f;

int g_n_enemies = 4000;
std::array<float, kMaxEnemies> ex{}, ey{}, evx{}, evy{}, ehp{}, espd{}, ephase{};
std::array<float, kMaxBullets> bx{}, by{}, bvx{}, bvy{}, btx{}, bty{}, blife{};
std::array<float, kMaxParts>   px{}, py{}, pvx{}, pvy{}, plife{};

float g_hx = kWorldW * 0.5f, g_hy = kWorldH * 0.5f;
float g_hp = 100.0f, g_time = 0.0f, g_fire_cd = 0.0f;
int g_kills = 0, g_next_b = 0, g_next_p = 0;
std::mt19937 g_rng{42};

void spawn_enemy(int i) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    const int edge = static_cast<int>(g_rng() & 3u);
    if (edge == 0)      { ex[i] = u01(g_rng) * kWorldW; ey[i] = -20.0f; }
    else if (edge == 1) { ex[i] = u01(g_rng) * kWorldW; ey[i] = kWorldH + 20.0f; }
    else if (edge == 2) { ex[i] = -20.0f;               ey[i] = u01(g_rng) * kWorldH; }
    else                { ex[i] = kWorldW + 20.0f;      ey[i] = u01(g_rng) * kWorldH; }
    evx[i] = 0.0f; evy[i] = 0.0f;
    ehp[i] = 1.0f;
    espd[i] = 65.0f + u01(g_rng) * 85.0f;
    ephase[i] = u01(g_rng) * 6.283185f;
}

void spawn_burst(float x, float y) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int k = 0; k < 6; ++k) {
        const int i = g_next_p++ % kMaxParts;
        const float a = u01(g_rng) * 6.283185f;
        const float s = 80.0f + u01(g_rng) * 200.0f;
        px[i] = x; py[i] = y;
        pvx[i] = std::cos(a) * s; pvy[i] = std::sin(a) * s;
        plife[i] = 0.55f;
    }
}

} // namespace

L01Q_EXPORT void horde_reset(int count) {
    g_n_enemies = std::clamp(count, 500, kMaxEnemies);
    g_hx = kWorldW * 0.5f; g_hy = kWorldH * 0.5f;
    g_hp = 100.0f; g_time = 0.0f; g_fire_cd = 0.0f; g_kills = 0;
    ehp.fill(0.0f); blife.fill(0.0f); plife.fill(0.0f);
    for (int i = 0; i < g_n_enemies; ++i) spawn_enemy(i);
}

L01Q_EXPORT void horde_step(float dt, int in_l, int in_r, int in_u, int in_d) {
    dt = std::clamp(dt, 0.001f, 0.05f);
    g_time += dt;
    if (g_hp <= 0.0f) return;

    float mx = static_cast<float>(in_r - in_l);
    float my = static_cast<float>(in_d - in_u);
    const float ml = std::hypot(mx, my);
    if (ml > 0.01f) { mx /= ml; my /= ml; }
    g_hx = std::clamp(g_hx + mx * 270.0f * dt, 16.0f, kWorldW - 16.0f);
    g_hy = std::clamp(g_hy + my * 270.0f * dt, 16.0f, kWorldH - 16.0f);

    // 1. L01Q Enemy Swarm Steering
    l01q::run_soa<l01q::SimdF32>(
        horde::kEnemySteer, g_n_enemies,
        l01q::soa_fields(l01q::soa_in<"x">(ex.data()), l01q::soa_in<"y">(ey.data()),
                       l01q::soa_in<"vx">(evx.data()), l01q::soa_in<"vy">(evy.data()),
                       l01q::soa_in<"hp">(ehp.data()), l01q::soa_in<"spd">(espd.data()),
                       l01q::soa_in<"phase">(ephase.data())),
        l01q::soa_fields(l01q::soa_out<"x">(ex.data()), l01q::soa_out<"y">(ey.data()),
                       l01q::soa_out<"vx">(evx.data()), l01q::soa_out<"vy">(evy.data())),
        g_hx, g_hy, dt, g_time);

    // Auto-fire 4 homing missiles every 0.14s toward nearest enemies
    g_fire_cd -= dt;
    if (g_fire_cd <= 0.0f) {
        g_fire_cd = 0.14f;
        for (int shot = 0; shot < 4; ++shot) {
            int best = -1;
            float best_d2 = 1e12f;
            for (int i = shot; i < g_n_enemies; i += 17) {
                if (ehp[i] <= 0.0f) continue;
                const float dx = ex[i] - g_hx, dy = ey[i] - g_hy;
                const float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best = i; }
            }
            if (best >= 0) {
                const int bi = g_next_b++ % kMaxBullets;
                const float a = std::atan2(ey[best] - g_hy, ex[best] - g_hx) + (shot - 1.5f) * 0.25f;
                bx[bi] = g_hx; by[bi] = g_hy;
                bvx[bi] = std::cos(a) * 620.0f; bvy[bi] = std::sin(a) * 620.0f;
                btx[bi] = ex[best]; bty[bi] = ey[best];
                blife[bi] = 1.1f;
            }
        }
    }

    // 2. L01Q Homing Bullet Steering
    l01q::run_soa<l01q::SimdF32>(
        horde::kBulletStep, kMaxBullets,
        l01q::soa_fields(l01q::soa_in<"x">(bx.data()), l01q::soa_in<"y">(by.data()),
                       l01q::soa_in<"vx">(bvx.data()), l01q::soa_in<"vy">(bvy.data()),
                       l01q::soa_in<"tx">(btx.data()), l01q::soa_in<"ty">(bty.data()),
                       l01q::soa_in<"life">(blife.data())),
        l01q::soa_fields(l01q::soa_out<"x">(bx.data()), l01q::soa_out<"y">(by.data()),
                       l01q::soa_out<"vx">(bvx.data()), l01q::soa_out<"vy">(bvy.data()),
                       l01q::soa_out<"life">(blife.data())),
        dt);

    // 3. L01Q Particle Physics
    l01q::run_soa<l01q::SimdF32>(
        horde::kParticleStep, kMaxParts,
        l01q::soa_fields(l01q::soa_in<"x">(px.data()), l01q::soa_in<"y">(py.data()),
                       l01q::soa_in<"vx">(pvx.data()), l01q::soa_in<"vy">(pvy.data()),
                       l01q::soa_in<"life">(plife.data())),
        l01q::soa_fields(l01q::soa_out<"x">(px.data()), l01q::soa_out<"y">(py.data()),
                       l01q::soa_out<"vx">(pvx.data()), l01q::soa_out<"vy">(pvy.data()),
                       l01q::soa_out<"life">(plife.data())),
        dt);

    // Bullet-enemy blast collisions + player damage
    for (int bi = 0; bi < kMaxBullets; ++bi) {
        if (blife[bi] <= 0.0f) continue;
        for (int ei = 0; ei < g_n_enemies; ++ei) {
            if (ehp[ei] <= 0.0f) continue;
            const float dx = ex[ei] - bx[bi], dy = ey[ei] - by[bi];
            if (dx * dx + dy * dy < 320.0f) {
                ehp[ei] = 0.0f;
                ++g_kills;
                spawn_burst(ex[ei], ey[ei]);
                spawn_enemy(ei);
                blife[bi] = 0.0f;
                break;
            }
        }
    }
    for (int ei = 0; ei < g_n_enemies; ++ei) {
        const float dx = ex[ei] - g_hx, dy = ey[ei] - g_hy;
        if (dx * dx + dy * dy < 160.0f) {
            g_hp = std::max(0.0f, g_hp - 18.0f * dt);
            spawn_enemy(ei);
        }
    }
}

L01Q_EXPORT int horde_n_enemies()  { return g_n_enemies; }
L01Q_EXPORT int horde_kills()      { return g_kills; }
L01Q_EXPORT float horde_hp()       { return g_hp; }
L01Q_EXPORT float horde_hx()       { return g_hx; }
L01Q_EXPORT float horde_hy()       { return g_hy; }
L01Q_EXPORT float* horde_ex()      { return ex.data(); }
L01Q_EXPORT float* horde_ey()      { return ey.data(); }
L01Q_EXPORT float* horde_bx()      { return bx.data(); }
L01Q_EXPORT float* horde_by()      { return by.data(); }
L01Q_EXPORT float* horde_blife()   { return blife.data(); }
L01Q_EXPORT float* horde_px()      { return px.data(); }
L01Q_EXPORT float* horde_py()      { return py.data(); }
L01Q_EXPORT float* horde_plife()   { return plife.data(); }
