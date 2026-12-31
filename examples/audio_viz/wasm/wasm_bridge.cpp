// L01Q Audio Viz WebAssembly Bridge
// Compiles live .l01q geometry kernels via l01q::compile_runtime() and evaluates all 64 bands
// into a flat float buffer: 64 * 8 floats = (x0, y0, x1, y1, thick, r, g, b) per band.

#include <l01q/runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

constexpr int kBands = 64;
l01q::RuntimeProgram g_prog{};
bool g_has_prog = false;
std::string g_status = "No kernel loaded";

std::array<float, kBands> g_smooth{}, g_peak{}, g_flux{};
std::array<float, kBands * 8> g_out{};

} // namespace

L01Q_EXPORT const char* viz_compile(const char* src_cstr) {
    const std::string_view src = src_cstr ? std::string_view(src_cstr) : std::string_view{};
    auto res = l01q::compile_runtime(src);
    if (!res) {
        char eb[192];
        std::snprintf(eb, sizeof(eb), "ERR L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
        g_status = eb;
        return g_status.c_str();
    }
    if (res->ir.param_count != 6 || res->ir.ret_count != 8) {
        g_status = "ERR: need 6 f64 params & 8-tuple (x0,y0,x1,y1,thick,r,g,b)";
        return g_status.c_str();
    }
    g_prog = *res;
    g_has_prog = true;
    const auto rep = g_prog.audit();
    char okb[128];
    std::snprintf(okb, sizeof(okb), "OK (%u insts, %u regs, %u br)", rep.instrs, rep.regs, rep.branches);
    g_status = okb;
    return g_status.c_str();
}

L01Q_EXPORT float* viz_step(const float* raw_mags, float dt, float gain, float smooth_amt, float time_sec) {
    const float alpha_down = std::clamp(1.0f - smooth_amt, 0.05f, 0.90f);
    const float alpha_up   = std::min(1.0f, alpha_down * 2.4f);
    float bass_acc = 0.0f;

    for (int b = 0; b < kBands; ++b) {
        const float v = std::clamp(raw_mags[b] * gain, 0.0f, 1.8f);
        const float prev = g_smooth[b];
        g_smooth[b] += (v - prev) * (v > prev ? alpha_up : alpha_down);
        const float diff = std::max(0.0f, v - prev * 1.10f);
        g_flux[b] = std::max(g_flux[b] * std::exp(-dt * 9.0f), std::min(1.5f, diff * 2.4f));
        g_peak[b] = std::max(g_smooth[b], std::max(0.0f, g_peak[b] - dt * 0.45f));
        if (b < 8) bass_acc += g_smooth[b];
    }
    const float bass_e = bass_acc * (1.0f / 8.0f);

    if (!g_has_prog) return g_out.data();

    for (int b = 0; b < kBands; ++b) {
        const double u = static_cast<double>(b) / static_cast<double>(kBands - 1);
        const std::array<uint64_t, 6> args = {
            std::bit_cast<uint64_t>(u),
            std::bit_cast<uint64_t>(static_cast<double>(g_smooth[b])),
            std::bit_cast<uint64_t>(static_cast<double>(g_flux[b])),
            std::bit_cast<uint64_t>(static_cast<double>(g_peak[b])),
            std::bit_cast<uint64_t>(static_cast<double>(bass_e)),
            std::bit_cast<uint64_t>(static_cast<double>(time_sec))
        };
        const auto res = g_prog.eval(args);
        const int o = b * 8;
        for (int k = 0; k < 8; ++k) g_out[o + k] = static_cast<float>(res.as_f64(static_cast<std::size_t>(k)));
    }
    return g_out.data();
}
