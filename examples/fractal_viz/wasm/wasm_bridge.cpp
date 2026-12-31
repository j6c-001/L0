// L01Q Fractal Viz WebAssembly Bridge
// Renders the 6 consteval L01Q fractals + live-editable .l01q custom fractals & live .l01q palettes
// into a progressive RGBA8 buffer for HTML5 Canvas putImageData.

#include "../kernels.h"
#include <l01q/runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

constexpr int kLutT = 256, kLutTrap = 32;
std::array<uint32_t, kLutT * kLutTrap> g_lut{};

l01q::RuntimeProgram g_pal{}, g_frac{};
bool g_has_pal = false, g_has_frac = false;
std::string g_status;

int g_w = 0, g_h = 0;
std::vector<float> g_field_t, g_field_trap;
std::vector<uint8_t> g_rgba;

} // namespace

L01Q_EXPORT const char* frac_compile_palette(const char* src) {
    auto res = l01q::compile_runtime(src ? std::string_view(src) : std::string_view{});
    if (!res) {
        char eb[192];
        std::snprintf(eb, sizeof(eb), "PAL ERR L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
        g_status = eb;
        return g_status.c_str();
    }
    if (res->ir.param_count != 4 || res->ir.ret_count != 3) {
        g_status = "PAL ERR: need 4 params & (r,g,b) return";
        return g_status.c_str();
    }
    g_pal = *res;
    g_has_pal = true;
    g_status = "OK";
    return g_status.c_str();
}

L01Q_EXPORT const char* frac_compile_custom(const char* src) {
    auto res = l01q::compile_runtime(src ? std::string_view(src) : std::string_view{});
    if (!res) {
        char eb[192];
        std::snprintf(eb, sizeof(eb), "FRAC ERR L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
        g_status = eb;
        return g_status.c_str();
    }
    if (res->ir.param_count != 6 || res->ir.ret_count != 2) {
        g_status = "FRAC ERR: need 6 params & (zr,zi) return";
        return g_status.c_str();
    }
    g_frac = *res;
    g_has_frac = true;
    g_status = "OK";
    return g_status.c_str();
}

L01Q_EXPORT void frac_resize(int w, int h) {
    if (w == g_w && h == g_h) return;
    g_w = std::max(32, w);
    g_h = std::max(32, h);
    const std::size_t n = static_cast<std::size_t>(g_w) * static_cast<std::size_t>(g_h);
    g_field_t.assign(n, -1.0f);
    g_field_trap.assign(n, 0.0f);
    g_rgba.assign(n * 4, 255);
}

L01Q_EXPORT void frac_compute(
    int fidx, int is_custom, int init_z_is_c, int scale, int max_iter,
    double cx, double cy, double view_h, double kr, double ki) {
    if (g_w <= 0 || g_h <= 0) return;
    const int gw = std::max(4, (g_w + scale - 1) / scale);
    const int gh = std::max(4, (g_h + scale - 1) / scale);
    const double aspect = static_cast<double>(g_w) / static_cast<double>(g_h);
    const double view_w = view_h * aspect;
    const double x_min = cx - view_w * 0.5;
    const double y_min = cy - view_h * 0.5;
    const double dx = view_w / static_cast<double>(gw);
    const double dy = view_h / static_cast<double>(gh);
    const bool use_custom = (is_custom != 0) && g_has_frac;

    for (int gy = 0; gy < gh; ++gy) {
        const double py = y_min + (static_cast<double>(gy) + 0.5) * dy;
        for (int gx = 0; gx < gw; ++gx) {
            const double px = x_min + (static_cast<double>(gx) + 0.5) * dx;
            double zr = init_z_is_c ? px : 0.0;
            double zi = init_z_is_c ? py : 0.0;
            double cr = px, ci = py, it = 0.0, tr = 1e6;

            if (!use_custom) {
                auto run_b = [&](const auto& kern) {
                    for (int s = 0; s < max_iter; s += 4) {
                        l01q::run_soa<l01q::SimdF64>(
                            kern, 1,
                            l01q::soa_fields(l01q::soa_in<"zr">(&zr), l01q::soa_in<"zi">(&zi),
                                           l01q::soa_in<"cr">(&cr), l01q::soa_in<"ci">(&ci),
                                           l01q::soa_in<"it">(&it), l01q::soa_in<"trap">(&tr)),
                            l01q::soa_fields(l01q::soa_out<"zr">(&zr), l01q::soa_out<"zi">(&zi),
                                           l01q::soa_out<"it">(&it), l01q::soa_out<"trap">(&tr)),
                            kr, ki);
                        if (zr * zr + zi * zi >= 256.0) break;
                    }
                };
                switch (fidx) {
                    case 0: run_b(fractal::kMandelbrot4); break;
                    case 1: run_b(fractal::kJulia4); break;
                    case 2: run_b(fractal::kBurningShip4); break;
                    case 3: run_b(fractal::kTricorn4); break;
                    case 4: run_b(fractal::kMultibrot3_4); break;
                    default: run_b(fractal::kCeltic4); break;
                }
            } else {
                int it_i = 0;
                for (; it_i < max_iter; ++it_i) {
                    if (zr * zr + zi * zi >= 256.0) break;
                    const std::array<uint64_t, 6> args = {
                        std::bit_cast<uint64_t>(zr), std::bit_cast<uint64_t>(zi),
                        std::bit_cast<uint64_t>(cr), std::bit_cast<uint64_t>(ci),
                        std::bit_cast<uint64_t>(kr), std::bit_cast<uint64_t>(ki)
                    };
                    const auto res = g_frac.eval(args);
                    zr = res.as_f64(0);
                    zi = res.as_f64(1);
                    const double d = std::min(std::abs(zr), std::abs(zi)) + 0.15 * (zr * zr + zi * zi);
                    if (d < tr) tr = d;
                }
                it = static_cast<double>(it_i);
            }

            const double r2 = zr * zr + zi * zi;
            float smooth_t = -1.0f;
            if (r2 >= 256.0) {
                const double log_zn = 0.5 * std::log(std::max(r2, 1.0001));
                const double nu = std::log(std::max(log_zn / std::numbers::ln2, 1e-6)) / std::numbers::ln2;
                smooth_t = static_cast<float>(std::max(0.0, it + 1.0 - nu));
            }
            const float trap_n = static_cast<float>(std::clamp(std::sqrt(std::max(0.0, tr)) * 0.72, 0.0, 1.0));

            const int y0 = gy * scale, y1 = std::min(g_h, y0 + scale);
            const int x0 = gx * scale, x1 = std::min(g_w, x0 + scale);
            for (int fy = y0; fy < y1; ++fy) {
                const std::size_t row = static_cast<std::size_t>(fy) * static_cast<std::size_t>(g_w);
                for (int fx = x0; fx < x1; ++fx) {
                    g_field_t[row + static_cast<std::size_t>(fx)] = smooth_t;
                    g_field_trap[row + static_cast<std::size_t>(fx)] = trap_n;
                }
            }
        }
    }
}

L01Q_EXPORT uint8_t* frac_colorize(float time_sec, float cycle_speed) {
    if (g_has_pal) {
        const double anim_t = static_cast<double>(time_sec * cycle_speed);
        for (int tr = 0; tr < kLutTrap; ++tr) {
            const double trap = static_cast<double>(tr) / static_cast<double>(kLutTrap - 1);
            for (int ti = 0; ti < kLutT; ++ti) {
                const double t = static_cast<double>(ti) / static_cast<double>(kLutT - 1);
                const std::array<uint64_t, 4> args = {
                    std::bit_cast<uint64_t>(t), std::bit_cast<uint64_t>(trap),
                    std::bit_cast<uint64_t>(anim_t), std::bit_cast<uint64_t>(static_cast<double>(time_sec))
                };
                const auto res = g_pal.eval(args);
                const uint32_t r = static_cast<uint32_t>(std::clamp(res.as_f64(0), 0.0, 1.0) * 255.0);
                const uint32_t g = static_cast<uint32_t>(std::clamp(res.as_f64(1), 0.0, 1.0) * 255.0);
                const uint32_t b = static_cast<uint32_t>(std::clamp(res.as_f64(2), 0.0, 1.0) * 255.0);
                g_lut[static_cast<std::size_t>(tr * kLutT + ti)] = 0xFF000000u | (b << 16) | (g << 8) | r;
            }
        }
    }
    const std::size_t n = static_cast<std::size_t>(g_w) * static_cast<std::size_t>(g_h);
    const float shift = time_sec * cycle_speed;
    auto* dst = reinterpret_cast<uint32_t*>(g_rgba.data());
    for (std::size_t i = 0; i < n; ++i) {
        const float t_raw = g_field_t[i];
        if (t_raw < 0.0f) {
            const uint32_t v = static_cast<uint32_t>((1.0f - std::clamp(g_field_trap[i], 0.0f, 1.0f)) * 18.0f);
            dst[i] = 0xFF000000u | ((v + 8u) << 16) | ((v / 2u) << 8) | (v / 2u);
        } else {
            float u = t_raw * 0.045f + shift;
            u -= std::floor(u);
            const int ti = std::clamp(static_cast<int>(u * (kLutT - 1)), 0, kLutT - 1);
            const int tr = std::clamp(static_cast<int>(g_field_trap[i] * (kLutTrap - 1)), 0, kLutTrap - 1);
            dst[i] = g_lut[static_cast<std::size_t>(tr * kLutT + ti)];
        }
    }
    return g_rgba.data();
}
