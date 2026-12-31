// WebAssembly Bridge for L01Q High-Throughput 64-Cell SWAR Game of Life
// Runs 512x256 (131,072 cells) at 64 cells/call using L01Q consteval bitwise kernels
// or a live-edited .l01q rule compiled via l01q::compile_runtime() into an 18-bit SWAR rule mask.

#include "../life_core.h"
#include <l01q/runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

constexpr int kW = 512, kH = 256, kCells = kW * kH;
life::BitGrid<kW, kH> g_grid{};
std::array<uint8_t, kCells> g_trail{};
std::array<uint8_t, kCells * 4> g_rgba{};
uint32_t g_custom_mask = (1U << 3) | (1U << (9 + 4)) | (1U << (9 + 5)) | (1U << (9 + 6)) | (1U << (9 + 7)) | (1U << (9 + 8)); // Coral B3/S45678
std::string g_err{};
uint64_t g_seed = 1337;

void reset_trails() noexcept {
    g_trail.fill(0);
}

} // namespace

L01Q_EXPORT int life_width()  { return kW; }
L01Q_EXPORT int life_height() { return kH; }
L01Q_EXPORT uint64_t life_generation() { return g_grid.generation; }
L01Q_EXPORT uint32_t life_popcount() { return static_cast<uint32_t>(g_grid.popcount()); }
L01Q_EXPORT const char* life_default_rule() { return life::kDefaultCustomRuleSrc; }

L01Q_EXPORT void life_clear() {
    g_grid.clear();
    reset_trails();
}

L01Q_EXPORT void life_seed_preset(int preset) {
    reset_trails();
    if (preset == 0) {
        // Classic showcase: 2 Gosper Glider Guns + Pulsar + R-Pentomino
        g_grid.clear();
        g_grid.stamp_gosper_gun(32, 32);
        g_grid.stamp_gosper_gun(240, 24);
        g_grid.stamp_pulsar(160, 140);
        g_grid.stamp_r_pentomino(380, 130);
    } else if (preset == 1) {
        // Random 28% primordial soup
        g_grid.randomize(++g_seed * 0x9E3779B97F4A7C15ULL, 28);
    } else if (preset == 2) {
        // Acorn Methuselah (evolves for 5,206 generations!)
        g_grid.clear();
        g_grid.stamp_acorn(kW / 2 - 3, kH / 2 - 1);
    } else if (preset == 3) {
        // Dense center seed (great for HighLife / Seeds / Coral)
        g_grid.clear();
        for (int dy = -12; dy <= 12; ++dy) {
            for (int dx = -12; dx <= 12; ++dx) {
                g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
                if ((g_seed & 3ULL) == 0) g_grid.set_cell(kW / 2 + dx, kH / 2 + dy, true);
            }
        }
    }
}

/// Stamp a pattern or paint a brush at grid coordinates (x, y).
/// tool: 0=Brush(3x3), 1=Glider, 2=Gosper Gun, 3=Pulsar, 4=R-Pentomino, 5=Acorn, 6=Erase(5x5)
L01Q_EXPORT void life_stamp(int tool, int x, int y) {
    if (tool == 0) {
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                g_grid.set_cell(x + dx, y + dy, true);
    } else if (tool == 1) {
        g_grid.stamp_glider(x - 1, y - 1);
    } else if (tool == 2) {
        g_grid.stamp_gosper_gun(x - 18, y - 4);
    } else if (tool == 3) {
        g_grid.stamp_pulsar(x, y);
    } else if (tool == 4) {
        g_grid.stamp_r_pentomino(x - 1, y - 1);
    } else if (tool == 5) {
        g_grid.stamp_acorn(x - 3, y - 1);
    } else if (tool == 6) {
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx)
                g_grid.set_cell(x + dx, y + dy, false);
    }
}

/// Live-compile a custom .l01q cell_rule(alive: f64, n: f64) -> f64 and bake its 18-bit SWAR mask.
L01Q_EXPORT const char* life_compile_rule(const char* src) {
    auto res = l01q::compile_runtime(src ? src : "");
    if (!res) {
        g_err = std::string("ERR: ") + res.error().message;
        return g_err.c_str();
    }
    if (res->ir.param_count != 2 || res->ir.ret_count != 1) {
        g_err = "ERR: expected fn(alive: f64, n: f64) -> f64";
        return g_err.c_str();
    }
    uint32_t mask = 0;
    for (int alive = 0; alive <= 1; ++alive) {
        for (int n = 0; n <= 8; ++n) {
            const std::array<uint64_t, 2> args = {{
                std::bit_cast<uint64_t>(static_cast<double>(alive)),
                std::bit_cast<uint64_t>(static_cast<double>(n)),
            }};
            const auto out = res->eval(args);
            if (out.as_f64(0) > 0.5) {
                mask |= (1U << static_cast<unsigned>(alive * 9 + n));
            }
        }
    }
    g_custom_mask = mask;
    return "OK";
}

/// Advance `steps` generations (1..64) using the chosen rule mode:
/// mode: 0 = L01Q kConway64, 1 = L01Q kHighLife64, 2 = L01Q kSeeds64, 3 = Live .l01q Custom SWAR Mask
L01Q_EXPORT uint8_t* life_step_and_render(int mode, int steps) {
    steps = std::clamp(steps, 0, 128);
    for (int s = 0; s < steps; ++s) {
        if (mode == 0)      g_grid.step_l0_swar<life::kConway64>();
        else if (mode == 1) g_grid.step_l0_swar<life::kHighLife64>();
        else if (mode == 2) g_grid.step_l0_swar<life::kSeeds64>();
        else                g_grid.step_rule_mask(g_custom_mask);
    }

    // Render 512x256 bitboard -> RGBA8 with glowing cyan-violet phosphor decay trails
    const uint64_t* words = g_grid.cur.data();
    uint8_t* tr = g_trail.data();
    uint8_t* px = g_rgba.data();

    for (int widx = 0; widx < static_cast<int>(life::BitGrid<kW, kH>::kTotalWords); ++widx) {
        uint64_t w = words[widx];
        const int base = widx << 6;
        for (int b = 0; b < 64; ++b) {
            const int idx = base + b;
            const bool alive = ((w >> b) & 1ULL) != 0;
            uint8_t v = tr[idx];
            if (alive) {
                v = 255;
            } else if (v > 0) {
                v = (v > 18) ? static_cast<uint8_t>(v - 18) : 0;
            }
            tr[idx] = v;

            const int p = idx << 2;
            if (alive) {
                px[p + 0] = 96;
                px[p + 1] = 235;
                px[p + 2] = 255;
                px[p + 3] = 255;
            } else if (v > 0) {
                px[p + 0] = static_cast<uint8_t>(16 + (v >> 2));
                px[p + 1] = static_cast<uint8_t>(12 + (v >> 3));
                px[p + 2] = static_cast<uint8_t>(38 + (v >> 1));
                px[p + 3] = 255;
            } else {
                px[p + 0] = 7;
                px[p + 1] = 10;
                px[p + 2] = 18;
                px[p + 3] = 255;
            }
        }
    }
    return g_rgba.data();
}
