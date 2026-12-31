// L01Q Trench Runner WebAssembly Bridge
// Runs the exact consteval 18-step SDF raymarcher `trench::kRaymarchPixel` into an RGBA8 buffer.

#include "../kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

constexpr int kW = 240, kH = 135, kPix = kW * kH;
std::array<float, kPix> g_rdx{}, g_rdy{}, g_rdz{};
std::array<float, kPix> g_out_r{}, g_out_g{}, g_out_b{};
std::array<uint8_t, kPix * 4> g_rgba{};

float g_sx = 0.0f, g_sy = 0.2f, g_sz = 0.0f;
float g_vx = 0.0f, g_vy = 0.0f;
float g_bx = 0.0f, g_by = 0.0f, g_bz = 0.0f, g_bolt_on = 0.0f;
float g_speed = 14.0f, g_dist = 0.0f, g_flash = 0.0f;
bool g_dead = false;
bool g_rays_ready = false;

void init_rays() {
    if (g_rays_ready) return;
    const float aspect = static_cast<float>(kW) / static_cast<float>(kH);
    for (int y = 0; y < kH; ++y) {
        const float ny = (1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(kH));
        for (int x = 0; x < kW; ++x) {
            const float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(kW) - 1.0f) * aspect;
            const float len = std::sqrt(nx * nx + ny * ny + 1.35f * 1.35f);
            const int i = y * kW + x;
            g_rdx[i] = nx / len;
            g_rdy[i] = ny / len;
            g_rdz[i] = 1.35f / len;
        }
    }
    g_rays_ready = true;
}

} // namespace

L01Q_EXPORT void trench_reset() {
    init_rays();
    g_sx = 0.0f; g_sy = 0.2f; g_sz = 0.0f;
    g_vx = 0.0f; g_vy = 0.0f;
    g_bolt_on = 0.0f;
    g_speed = 14.0f; g_dist = 0.0f; g_flash = 0.0f;
    g_dead = false;
}

L01Q_EXPORT int trench_width()  { return kW; }
L01Q_EXPORT int trench_height() { return kH; }
L01Q_EXPORT int trench_dead()   { return g_dead ? 1 : 0; }
L01Q_EXPORT float trench_dist() { return g_dist; }
L01Q_EXPORT float trench_speed() { return g_speed; }

L01Q_EXPORT uint8_t* trench_step(float dt, int in_left, int in_right, int in_up, int in_down, int in_fire) {
    init_rays();
    dt = std::clamp(dt, 0.001f, 0.05f);
    g_flash = std::max(0.0f, g_flash - dt * 2.5f);

    if (!g_dead) {
        const float ax = static_cast<float>(in_right - in_left) * 28.0f;
        const float ay = static_cast<float>(in_up - in_down) * 22.0f;
        g_vx = g_vx * std::exp(-dt * 6.0f) + ax * dt;
        g_vy = g_vy * std::exp(-dt * 6.0f) + ay * dt;
        g_sx += g_vx * dt;
        g_sy += g_vy * dt;
        g_speed = std::min(34.0f, g_speed + dt * 0.45f);
        g_sz += g_speed * dt;
        g_dist += g_speed * dt;

        if (in_fire && g_bolt_on <= 0.0f) {
            g_bx = g_sx; g_by = g_sy - 0.15f; g_bz = g_sz + 1.2f;
            g_bolt_on = 1.0f;
        }
        if (g_bolt_on > 0.0f) {
            g_bz += (g_speed + 48.0f) * dt;
            if (g_bz - g_sz > 42.0f || trench::trench_sdf_scalar(g_bx, g_by, g_bz) < 0.2f) {
                g_bolt_on = 0.0f;
            }
        }

        if (trench::trench_sdf_scalar(g_sx, g_sy, g_sz) < 0.35f) {
            g_dead = true;
            g_flash = 1.0f;
        }
    }

    // Run L01Q consteval 18-step SDF raymarcher across all 320x180 pixels!
    l01q::run_soa<l01q::SimdF32>(
        trench::kRaymarchPixel, kPix,
        l01q::soa_fields(l01q::soa_in<"dx">(g_rdx.data()), l01q::soa_in<"dy">(g_rdy.data()), l01q::soa_in<"dz">(g_rdz.data())),
        l01q::soa_fields(l01q::soa_out<"r">(g_out_r.data()), l01q::soa_out<"g">(g_out_g.data()), l01q::soa_out<"b">(g_out_b.data())),
        g_sx, g_sy, g_sz, g_bx, g_by, g_bz, g_bolt_on);

    for (int i = 0; i < kPix; ++i) {
        const float r = std::clamp(g_out_r[i] + g_flash * 0.7f, 0.0f, 1.0f);
        const float g = std::clamp(g_out_g[i] * (1.0f - g_flash * 0.5f), 0.0f, 1.0f);
        const float b = std::clamp(g_out_b[i] * (1.0f - g_flash * 0.5f), 0.0f, 1.0f);
        g_rgba[i * 4 + 0] = static_cast<uint8_t>(r * 255.0f);
        g_rgba[i * 4 + 1] = static_cast<uint8_t>(g * 255.0f);
        g_rgba[i * 4 + 2] = static_cast<uint8_t>(b * 255.0f);
        g_rgba[i * 4 + 3] = 255;
    }
    return g_rgba.data();
}
