#include "kernels.h"

#include <l01q/l01q.h>
#include <l01q/runtime.h>

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// Compact 3x5 bitmap HUD font
void draw_hud_char(float x, float y, float w, float h, char c) {
    uint16_t bits = 0;
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    switch (c) {
        case 'A': bits = 0b010'101'111'101'101; break;
        case 'B': bits = 0b110'101'110'101'110; break;
        case 'C': bits = 0b011'100'100'100'011; break;
        case 'D': bits = 0b110'101'101'101'110; break;
        case 'E': bits = 0b111'100'110'100'111; break;
        case 'F': bits = 0b111'100'110'100'100; break;
        case 'G': bits = 0b011'100'101'101'011; break;
        case 'H': bits = 0b101'101'111'101'101; break;
        case 'I': bits = 0b111'010'010'010'111; break;
        case 'J': bits = 0b001'001'001'101'010; break;
        case 'K': bits = 0b101'101'110'101'101; break;
        case 'L': bits = 0b100'100'100'100'111; break;
        case 'M': bits = 0b101'111'111'101'101; break;
        case 'N': bits = 0b101'111'111'111'101; break;
        case 'O': bits = 0b010'101'101'101'010; break;
        case 'P': bits = 0b110'101'110'100'100; break;
        case 'R': bits = 0b110'101'110'101'101; break;
        case 'S': bits = 0b011'100'010'001'110; break;
        case 'T': bits = 0b111'010'010'010'010; break;
        case 'U': bits = 0b101'101'101'101'111; break;
        case 'V': bits = 0b101'101'101'101'010; break;
        case 'W': bits = 0b101'101'111'111'101; break;
        case 'X': bits = 0b101'101'010'101'101; break;
        case 'Y': bits = 0b101'101'010'010'010; break;
        case 'Z': bits = 0b111'001'010'100'111; break;
        case '0': bits = 0b111'101'101'101'111; break;
        case '1': bits = 0b010'110'010'010'111; break;
        case '2': bits = 0b111'001'111'100'111; break;
        case '3': bits = 0b111'001'111'001'111; break;
        case '4': bits = 0b101'101'111'001'001; break;
        case '5': bits = 0b111'100'111'001'111; break;
        case '6': bits = 0b111'100'111'101'111; break;
        case '7': bits = 0b111'001'001'010'010; break;
        case '8': bits = 0b111'101'111'101'111; break;
        case '9': bits = 0b111'101'111'001'111; break;
        case '.': bits = 0b000'000'000'000'010; break;
        case ':': bits = 0b000'010'000'010'000; break;
        case '-': bits = 0b000'000'111'000'000; break;
        case '/': bits = 0b001'001'010'100'100; break;
        default: return;
    }
    const float pw = w / 3.0f, ph = h / 5.0f;
    for (int row = 0; row < 5; ++row) {
        for (int col = 0; col < 3; ++col) {
            const int bit = (4 - row) * 3 + (2 - col);
            if ((bits >> bit) & 1u) {
                const float px = x + col * pw, py = y - row * ph;
                glVertex2f(px, py); glVertex2f(px + pw, py);
                glVertex2f(px + pw, py - ph); glVertex2f(px, py - ph);
            }
        }
    }
}

void draw_hud_text(float x, float y, float cw, float ch, const char* str) {
    glBegin(GL_QUADS);
    for (int i = 0; str[i] != '\0'; ++i) {
        draw_hud_char(x + static_cast<float>(i) * (cw * 1.32f), y, cw, ch, str[i]);
    }
    glEnd();
}

void draw_rect(float x0, float x1, float y0, float y1, float r, float g, float b, float a = 0.92f) {
    glColor4f(r, g, b, a);
    glBegin(GL_QUADS);
    glVertex2f(x0, y0); glVertex2f(x1, y0); glVertex2f(x1, y1); glVertex2f(x0, y1);
    glEnd();
}

struct FractalApp {
    static constexpr int kBuiltinCount = 6;
    static constexpr const char* kBuiltinNames[kBuiltinCount] = {
        "AVX2 Mandelbrot", "AVX2 Julia", "AVX2 Burning Ship",
        "AVX2 Tricorn", "AVX2 Multibrot z3", "AVX2 Celtic"
    };

    struct Entry { std::string label, path; };
    std::vector<Entry> custom_fractals;
    std::vector<Entry> palettes;

    // 0 .. kBuiltinCount-1 = consteval AVX2 fractals; >= kBuiltinCount = live .l01q custom fractals
    int fractal_idx = 0;
    int palette_idx = 0;

    // Live-compiled L01Q programs + hot-reload timestamps
    l01q::RuntimeProgram active_pal{};
    bool has_pal = false;
    std::filesystem::file_time_type pal_mtime{};
    std::string pal_status = "OK";

    l01q::RuntimeProgram active_frac{};
    bool has_frac = false;
    std::filesystem::file_time_type frac_mtime{};
    std::string frac_status = "OK";

    double next_watch_t = 0.0;
    float time_sec = 0.0f;

    // 2D Palette LUT (256 smooth-iter entries x 32 orbit-trap entries), updated from live .l01q palette!
    static constexpr int kLutT = 256;
    static constexpr int kLutTrap = 32;
    std::array<uint32_t, kLutT * kLutTrap> pal_lut{};

    // Camera in double precision (f64) for deep zoom
    double cx = -0.55, cy = 0.0;
    double view_h = 2.6; // complex-plane height
    double kr = -0.745, ki = 0.186; // Julia / custom parameter
    int max_iter = 128;
    float cycle_speed = 0.18f;

    // Progressive framebuffer (RGBA8) + raw field cache (so palette animation is 60 FPS with 0 recompute!)
    int fb_w = 1280, fb_h = 720;
    std::vector<float> field_t;     // smooth escape value (< 0 means interior)
    std::vector<float> field_trap;  // normalized orbit trap 0..1
    std::vector<uint32_t> rgba_buf; // colorized pixels for OpenGL texture
    GLuint tex_id = 0;

    // Progressive pass state: 0 = 1/4 res (fast), 1 = 1/2 res, 2 = full res, 3 = done!
    int prog_pass = 0;
    bool interacting = false;
    bool compare_mode = false; // Split-screen visual race: Left = L01Q AVX2, Right = Scalar C++ Ref
    unsigned int num_threads = 4;

    // Live compute telemetry (updated on every render pass, held when idle)
    double l01q_ms = 0.0, l01q_gflops = 0.0, l01q_miters_s = 0.0;
    uint64_t l01q_iters = 0;
    double ref_ms = 0.0, ref_gflops = 0.0, ref_miters_s = 0.0;
    uint64_t ref_iters = 0;

    // Mouse + Shift-toggled slider UI state
    bool show_hud = false;
    int dragging_slider = -1;
    bool dragging_pan = false;
    bool dragging_julia = false;
    double last_mx = 0.0, last_my = 0.0;

    int total_fractals() const noexcept {
        return kBuiltinCount + static_cast<int>(custom_fractals.size());
    }
    bool is_custom_fractal() const noexcept { return fractal_idx >= kBuiltinCount; }

    void reset_view() {
        if (fractal_idx == 1) { cx = 0.0; cy = 0.0; view_h = 2.8; }
        else if (fractal_idx == 2) { cx = -0.45; cy = -0.50; view_h = 3.0; }
        else { cx = -0.55; cy = 0.0; view_h = 2.6; }
        prog_pass = 0;
    }

    void scan_assets(const char* argv0) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path bin_dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        if (ec || bin_dir.empty()) bin_dir = fs::weakly_canonical(argv0 ? argv0 : ".", ec).parent_path();

        auto scan_dir = [&](const std::vector<fs::path>& dirs, std::vector<Entry>& out) {
            for (const auto& dir : dirs) {
                if (!fs::is_directory(dir, ec) || ec) continue;
                std::vector<fs::path> files;
                for (const auto& e : fs::directory_iterator(dir, ec)) {
                    if (e.is_regular_file(ec) && e.path().extension() == ".l01q") files.push_back(e.path());
                }
                if (!files.empty()) {
                    std::sort(files.begin(), files.end());
                    for (const auto& p : files) out.push_back({p.filename().string(), p.string()});
                    break;
                }
            }
        };

        std::vector<fs::path> fdirs, pdirs;
#ifdef L01Q_FRAC_SOURCE_FRACTALS_DIR
        fdirs.emplace_back(L01Q_FRAC_SOURCE_FRACTALS_DIR);
#endif
        fdirs.push_back(bin_dir / "fractals");
#ifdef L01Q_FRAC_SOURCE_PALETTES_DIR
        pdirs.emplace_back(L01Q_FRAC_SOURCE_PALETTES_DIR);
#endif
        pdirs.push_back(bin_dir / "palettes");

        scan_dir(fdirs, custom_fractals);
        scan_dir(pdirs, palettes);
    }

    bool load_palette(int idx, bool force = false) {
        if (palettes.empty()) return false;
        palette_idx = std::clamp(idx, 0, static_cast<int>(palettes.size()) - 1);
        const std::filesystem::path p = palettes[static_cast<std::size_t>(palette_idx)].path;
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(p, ec);
        if (!force && has_pal && !ec && mtime == pal_mtime) return true;

        std::ifstream ifs(p);
        if (!ifs) { pal_status = "ERR: open"; return false; }
        std::ostringstream ss; ss << ifs.rdbuf();
        auto res = l01q::compile_runtime(ss.str());
        if (!res) {
            char eb[128];
            std::snprintf(eb, sizeof(eb), "PAL L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
            pal_status = eb;
            std::cout << "[fractal_viz] " << p.filename().string() << " -> " << pal_status << "\n" << std::flush;
            pal_mtime = mtime;
            return false;
        }
        if (res->ir.param_count != 4 || res->ir.ret_count != 3) {
            pal_status = "ERR: palette needs 4 params & (r,g,b) return";
            std::cout << "[fractal_viz] " << p.filename().string() << " -> " << pal_status << "\n" << std::flush;
            pal_mtime = mtime;
            return false;
        }
        active_pal = *res;
        has_pal = true;
        pal_mtime = mtime;
        pal_status = "OK";
        std::cout << "[fractal_viz] loaded palette " << p.filename().string() << "\n" << std::flush;
        return true;
    }

    bool load_custom_fractal(int cidx, bool force = false) {
        if (custom_fractals.empty()) return false;
        cidx = std::clamp(cidx, 0, static_cast<int>(custom_fractals.size()) - 1);
        const std::filesystem::path p = custom_fractals[static_cast<std::size_t>(cidx)].path;
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(p, ec);
        if (!force && has_frac && !ec && mtime == frac_mtime) return true;

        std::ifstream ifs(p);
        if (!ifs) { frac_status = "ERR: open"; return false; }
        std::ostringstream ss; ss << ifs.rdbuf();
        auto res = l01q::compile_runtime(ss.str());
        if (!res) {
            char eb[128];
            std::snprintf(eb, sizeof(eb), "FRAC L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
            frac_status = eb;
            std::cout << "[fractal_viz] " << p.filename().string() << " -> " << frac_status << "\n" << std::flush;
            frac_mtime = mtime;
            return false;
        }
        if (res->ir.param_count != 6 || res->ir.ret_count != 2) {
            frac_status = "ERR: fractal needs 6 params & (zr,zi) return";
            std::cout << "[fractal_viz] " << p.filename().string() << " -> " << frac_status << "\n" << std::flush;
            frac_mtime = mtime;
            return false;
        }
        active_frac = *res;
        has_frac = true;
        frac_mtime = mtime;
        frac_status = "OK";
        prog_pass = 0;
        std::cout << "[fractal_viz] loaded custom fractal " << p.filename().string() << "\n" << std::flush;
        return true;
    }

    void open_in_editor(const std::string& path) {
        std::cout << "[fractal_viz] opening for live edit: " << path << "\n" << std::flush;
        const std::string cmd = "xdg-open \"" + path + "\" >/dev/null 2>&1 &";
        const int rc = std::system(cmd.c_str());
        (void)rc;
    }

    void rebuild_palette_lut() {
        if (!has_pal) return;
        const double anim_t = static_cast<double>(time_sec * cycle_speed);
        for (int tr = 0; tr < kLutTrap; ++tr) {
            const double trap = static_cast<double>(tr) / static_cast<double>(kLutTrap - 1);
            for (int ti = 0; ti < kLutT; ++ti) {
                const double t = static_cast<double>(ti) / static_cast<double>(kLutT - 1);
                const std::array<uint64_t, 4> args = {
                    std::bit_cast<uint64_t>(t),
                    std::bit_cast<uint64_t>(trap),
                    std::bit_cast<uint64_t>(anim_t),
                    std::bit_cast<uint64_t>(static_cast<double>(time_sec))
                };
                const auto res = active_pal.eval(args);
                const uint32_t r = static_cast<uint32_t>(std::clamp(res.as_f64(0), 0.0, 1.0) * 255.0);
                const uint32_t g = static_cast<uint32_t>(std::clamp(res.as_f64(1), 0.0, 1.0) * 255.0);
                const uint32_t b = static_cast<uint32_t>(std::clamp(res.as_f64(2), 0.0, 1.0) * 255.0);
                pal_lut[static_cast<std::size_t>(tr * kLutT + ti)] = 0xFF000000u | (b << 16) | (g << 8) | r;
            }
        }
    }

    void colorize_framebuffer() {
        const std::size_t n = static_cast<std::size_t>(fb_w) * static_cast<std::size_t>(fb_h);
        const float shift = time_sec * cycle_speed;
        for (std::size_t i = 0; i < n; ++i) {
            const float t_raw = field_t[i];
            if (t_raw < 0.0f) {
                // Interior of the fractal set: deep velvety dark tint from orbit trap
                const float tr = std::clamp(field_trap[i], 0.0f, 1.0f);
                const uint32_t v = static_cast<uint32_t>((1.0f - tr) * 18.0f);
                rgba_buf[i] = 0xFF000000u | ((v + 8u) << 16) | ((v / 2u) << 8) | (v / 2u);
            } else {
                float u = t_raw * 0.045f + shift;
                u = u - std::floor(u);
                const int ti = std::clamp(static_cast<int>(u * (kLutT - 1)), 0, kLutT - 1);
                const int tr = std::clamp(static_cast<int>(field_trap[i] * (kLutTrap - 1)), 0, kLutTrap - 1);
                rgba_buf[i] = pal_lut[static_cast<std::size_t>(tr * kLutT + ti)];
            }
        }
    }

    [[gnu::noinline, gnu::optimize("no-tree-vectorize")]]
    static void eval_scalar_builtin_pixel(
        int fidx, double cr, double ci, double kr, double ki, int max_it, bool init_z_is_c,
        double& out_zr, double& out_zi, double& out_it, double& out_tr) noexcept {
        double zr = init_z_is_c ? cr : 0.0;
        double zi = init_z_is_c ? ci : 0.0;
        double tr = 1e6;
        int it = 0;
        for (; it < max_it; ++it) {
            const double r2 = zr * zr + zi * zi;
            if (r2 >= 256.0) break;
            double nzr = zr, nzi = zi;
            if (fidx == 0) {
                nzr = zr * zr - zi * zi + cr;
                nzi = 2.0 * zr * zi + ci;
            } else if (fidx == 1) {
                nzr = zr * zr - zi * zi + kr;
                nzi = 2.0 * zr * zi + ki;
            } else if (fidx == 2) {
                const double ar = std::abs(zr), ai = std::abs(zi);
                nzr = ar * ar - ai * ai + cr;
                nzi = 2.0 * ar * ai + ci;
            } else if (fidx == 3) {
                nzr = zr * zr - zi * zi + cr;
                nzi = -2.0 * zr * zi + ci;
            } else if (fidx == 4) {
                const double z2r = zr * zr, z2i = zi * zi;
                nzr = zr * (z2r - 3.0 * z2i) + cr;
                nzi = zi * (3.0 * z2r - z2i) + ci;
            } else {
                nzr = std::abs(zr * zr - zi * zi) + cr;
                nzi = 2.0 * zr * zi + ci;
            }
            zr = nzr; zi = nzi;
            const double d = std::min(std::abs(zr), std::abs(zi)) + 0.15 * (zr * zr + zi * zi);
            if (d < tr) tr = d;
        }
        out_zr = zr; out_zi = zi; out_it = static_cast<double>(it); out_tr = tr;
    }

    double current_ops_per_iter() const noexcept {
        if (is_custom_fractal() && has_frac) {
            return static_cast<double>(active_frac.ir.inst_count) + 12.0;
        }
        switch (fractal_idx) {
            case 0: return static_cast<double>(fractal::kMandelbrot4.ir.inst_count) * 0.25;
            case 1: return static_cast<double>(fractal::kJulia4.ir.inst_count) * 0.25;
            case 2: return static_cast<double>(fractal::kBurningShip4.ir.inst_count) * 0.25;
            case 3: return static_cast<double>(fractal::kTricorn4.ir.inst_count) * 0.25;
            case 4: return static_cast<double>(fractal::kMultibrot3_4.ir.inst_count) * 0.25;
            default: return static_cast<double>(fractal::kCeltic4.ir.inst_count) * 0.25;
        }
    }

    void write_pixel_block(int gx, int gy, int scale, double zr, double zi, double it_val, double tr_val) noexcept {
        const double r2 = zr * zr + zi * zi;
        float smooth_t = -1.0f;
        if (r2 >= 256.0) {
            const double log_zn = 0.5 * std::log(std::max(r2, 1.0001));
            const double nu = std::log(std::max(log_zn / std::numbers::ln2, 1e-6)) / std::numbers::ln2;
            smooth_t = static_cast<float>(std::max(0.0, it_val + 1.0 - nu));
        }
        const float trap_n = static_cast<float>(std::clamp(std::sqrt(std::max(0.0, tr_val)) * 0.72, 0.0, 1.0));

        const int y0 = gy * scale;
        const int y1 = std::min(fb_h, y0 + scale);
        const int x0 = gx * scale;
        const int x1 = std::min(fb_w, x0 + scale);
        for (int fy = y0; fy < y1; ++fy) {
            const std::size_t row_off = static_cast<std::size_t>(fy) * static_cast<std::size_t>(fb_w);
            for (int fx = x0; fx < x1; ++fx) {
                field_t[row_off + static_cast<std::size_t>(fx)] = smooth_t;
                field_trap[row_off + static_cast<std::size_t>(fx)] = trap_n;
            }
        }
    }

    void compute_fractal_pass(int scale) {
        const int gw = std::max(4, (fb_w + scale - 1) / scale);
        const int gh = std::max(4, (fb_h + scale - 1) / scale);
        const int split_x = compare_mode ? ((gw / 2) & ~7) : gw;
        const double aspect = static_cast<double>(fb_w) / static_cast<double>(std::max(fb_h, 1));
        const double view_w = view_h * aspect;
        const double x_min = cx - view_w * 0.5;
        const double y_min = cy - view_h * 0.5;
        const double dx = view_w / static_cast<double>(gw);
        const double dy = view_h / static_cast<double>(gh);

        const int fidx = fractal_idx;
        const int max_it = max_iter;
        const double p_kr = kr, p_ki = ki;
        const bool custom = is_custom_fractal() && has_frac;
        const bool init_z_is_c = (fidx == 1) || (custom && custom_fractals[static_cast<std::size_t>(fidx - kBuiltinCount)].label.find("julia") != std::string::npos);
        const double ops_per_iter = current_ops_per_iter();

        // 1. L01Q AVX2 SimdF64 pass (full screen normally, or LEFT half in compare_mode)
        {
            const double t0 = glfwGetTime();
            std::atomic<int> next_row{0};
            std::atomic<uint64_t> iter_sum{0};
            auto worker = [&]() {
                alignas(32) double zr[8], zi[8], cr[8], ci[8], it[8], tr[8];
                uint64_t local_iters = 0;
                for (;;) {
                    const int gy = next_row.fetch_add(1, std::memory_order_relaxed);
                    if (gy >= gh) break;
                    const double py = y_min + (static_cast<double>(gy) + 0.5) * dy;

                    for (int gx = 0; gx < split_x; gx += 8) {
                        for (int k = 0; k < 8; ++k) {
                            const double px = x_min + (static_cast<double>(gx + k) + 0.5) * dx;
                            cr[k] = px; ci[k] = py;
                            zr[k] = init_z_is_c ? px : 0.0;
                            zi[k] = init_z_is_c ? py : 0.0;
                            it[k] = 0.0; tr[k] = 1e6;
                        }

                        if (!custom) {
                            // 2-stream interleaved AVX2 SimdF64 (8 pixels in flight per thread!)
                            auto run_builtin = [&](const auto& kern) {
                                for (int s = 0; s < max_it; s += 4) {
                                    l01q::run_soa<l01q::SimdF64, 2>(
                                        kern, 8,
                                        l01q::soa_fields(l01q::soa_in<"zr">(zr), l01q::soa_in<"zi">(zi),
                                                       l01q::soa_in<"cr">(cr), l01q::soa_in<"ci">(ci),
                                                       l01q::soa_in<"it">(it), l01q::soa_in<"trap">(tr)),
                                        l01q::soa_fields(l01q::soa_out<"zr">(zr), l01q::soa_out<"zi">(zi),
                                                       l01q::soa_out<"it">(it), l01q::soa_out<"trap">(tr)),
                                        p_kr, p_ki);
                                    bool any_alive = false;
                                    for (int k = 0; k < 8; ++k) {
                                        if (zr[k]*zr[k] + zi[k]*zi[k] < 256.0) { any_alive = true; break; }
                                    }
                                    if (!any_alive) break;
                                }
                            };
                            switch (fidx) {
                                case 0: run_builtin(fractal::kMandelbrot4); break;
                                case 1: run_builtin(fractal::kJulia4); break;
                                case 2: run_builtin(fractal::kBurningShip4); break;
                                case 3: run_builtin(fractal::kTricorn4); break;
                                case 4: run_builtin(fractal::kMultibrot3_4); break;
                                default: run_builtin(fractal::kCeltic4); break;
                            }
                        } else {
#if defined(__AVX2__) && L01Q_HAS_BATCH_F64
                            for (int half = 0; half < 8; half += 4) {
                                __m256d vzr = _mm256_loadu_pd(zr + half);
                                __m256d vzi = _mm256_loadu_pd(zi + half);
                                const __m256d vcr = _mm256_loadu_pd(cr + half);
                                const __m256d vci = _mm256_loadu_pd(ci + half);
                                const __m256d vkr = _mm256_set1_pd(p_kr);
                                const __m256d vki = _mm256_set1_pd(p_ki);
                                __m256d vit = _mm256_setzero_pd();
                                __m256d vtr = _mm256_set1_pd(1e6);
                                const __m256d vbail = _mm256_set1_pd(256.0);
                                const __m256d vone  = _mm256_set1_pd(1.0);
                                const __m256d vabs  = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
                                const __m256d v015  = _mm256_set1_pd(0.15);
                                std::array<l01q::detail::SimdF64, 8> out{};

                                for (int s = 0; s < max_it; ++s) {
                                    const __m256d r2 = _mm256_add_pd(_mm256_mul_pd(vzr, vzr), _mm256_mul_pd(vzi, vzi));
                                    const __m256d alive = _mm256_cmp_pd(r2, vbail, _CMP_LT_OQ);
                                    if (_mm256_movemask_pd(alive) == 0) break;

                                    const std::array<l01q::detail::SimdF64, 6> args = {{ {vzr}, {vzi}, {vcr}, {vci}, {vkr}, {vki} }};
                                    active_frac.eval_simd_f64(args, out);

                                    vzr = _mm256_blendv_pd(vzr, out[0].v, alive);
                                    vzi = _mm256_blendv_pd(vzi, out[1].v, alive);
                                    vit = _mm256_blendv_pd(vit, _mm256_add_pd(vit, vone), alive);
                                    const __m256d nr2 = _mm256_add_pd(_mm256_mul_pd(vzr, vzr), _mm256_mul_pd(vzi, vzi));
                                    const __m256d dtr = _mm256_add_pd(_mm256_min_pd(_mm256_and_pd(vzr, vabs), _mm256_and_pd(vzi, vabs)),
                                                                      _mm256_mul_pd(v015, nr2));
                                    vtr = _mm256_blendv_pd(vtr, _mm256_min_pd(vtr, dtr), alive);
                                }
                                _mm256_storeu_pd(zr + half, vzr); _mm256_storeu_pd(zi + half, vzi);
                                _mm256_storeu_pd(it + half, vit); _mm256_storeu_pd(tr + half, vtr);
                            }
#endif
                        }

                        for (int k = 0; k < 8 && (gx + k) < split_x; ++k) {
                            local_iters += static_cast<uint64_t>(it[k]);
                            write_pixel_block(gx + k, gy, scale, zr[k], zi[k], it[k], tr[k]);
                        }
                    }
                }
                iter_sum.fetch_add(local_iters, std::memory_order_relaxed);
            };

            std::vector<std::jthread> pool;
            pool.reserve(num_threads);
            for (unsigned int t = 0; t < num_threads; ++t) pool.emplace_back(worker);
            pool.clear();

            const double dt_s = std::max(glfwGetTime() - t0, 1e-6);
            l01q_ms = dt_s * 1000.0;
            l01q_iters = iter_sum.load(std::memory_order_relaxed);
            l01q_miters_s = (static_cast<double>(l01q_iters) / dt_s) * 1e-6;
            l01q_gflops   = (static_cast<double>(l01q_iters) * ops_per_iter / dt_s) * 1e-9;
        }

        // 2. Reference Scalar C++ pass (RIGHT half when compare_mode is ON)
        if (compare_mode) {
            const double t0 = glfwGetTime();
            std::atomic<int> next_row{0};
            std::atomic<uint64_t> iter_sum{0};
            auto ref_worker = [&]() {
                uint64_t local_iters = 0;
                for (;;) {
                    const int gy = next_row.fetch_add(1, std::memory_order_relaxed);
                    if (gy >= gh) break;
                    const double py = y_min + (static_cast<double>(gy) + 0.5) * dy;
                    for (int gx = split_x; gx < gw; ++gx) {
                        const double px = x_min + (static_cast<double>(gx) + 0.5) * dx;
                        double zr = 0.0, zi = 0.0, it_v = 0.0, tr_v = 1e6;
                        if (!custom) {
                            eval_scalar_builtin_pixel(fidx, px, py, p_kr, p_ki, max_it, init_z_is_c, zr, zi, it_v, tr_v);
                        } else {
                            zr = init_z_is_c ? px : 0.0;
                            zi = init_z_is_c ? py : 0.0;
                            int it_i = 0;
                            for (; it_i < max_it; ++it_i) {
                                if (zr * zr + zi * zi >= 256.0) break;
                                const std::array<uint64_t, 6> args = {
                                    std::bit_cast<uint64_t>(zr), std::bit_cast<uint64_t>(zi),
                                    std::bit_cast<uint64_t>(px), std::bit_cast<uint64_t>(py),
                                    std::bit_cast<uint64_t>(p_kr), std::bit_cast<uint64_t>(p_ki)
                                };
                                const auto res = active_frac.eval(args);
                                zr = res.as_f64(0); zi = res.as_f64(1);
                                const double d = std::min(std::abs(zr), std::abs(zi)) + 0.15 * (zr * zr + zi * zi);
                                if (d < tr_v) tr_v = d;
                            }
                            it_v = static_cast<double>(it_i);
                        }
                        local_iters += static_cast<uint64_t>(it_v);
                        write_pixel_block(gx, gy, scale, zr, zi, it_v, tr_v);
                    }
                }
                iter_sum.fetch_add(local_iters, std::memory_order_relaxed);
            };

            std::vector<std::jthread> pool;
            pool.reserve(num_threads);
            for (unsigned int t = 0; t < num_threads; ++t) pool.emplace_back(ref_worker);
            pool.clear();

            const double dt_s = std::max(glfwGetTime() - t0, 1e-6);
            ref_ms = dt_s * 1000.0;
            ref_iters = iter_sum.load(std::memory_order_relaxed);
            ref_miters_s = (static_cast<double>(ref_iters) / dt_s) * 1e-6;
            ref_gflops   = (static_cast<double>(ref_iters) * ops_per_iter / dt_s) * 1e-9;
        }
    }

    // Compact Shift-toggled Slider UI (top-left card)
    static constexpr float kPx0 = -0.97f, kPx1 = -0.40f, kPtop = 0.95f, kPbot = 0.16f;
    static constexpr float kSx0 = -0.76f, kSx1 = -0.42f;
    static constexpr int kNumSliders = 6;

    float get_slider_norm(int id) const noexcept {
        switch (id) {
            case 0: return (total_fractals() > 1) ? static_cast<float>(fractal_idx) / static_cast<float>(total_fractals() - 1) : 0.0f;
            case 1: return (palettes.size() > 1)  ? static_cast<float>(palette_idx) / static_cast<float>(palettes.size() - 1) : 0.0f;
            case 2: return static_cast<float>(max_iter - 32) / 480.0f;
            case 3: return cycle_speed / 1.5f;
            case 4: return static_cast<float>((kr + 1.5) / 3.0);
            case 5: return static_cast<float>((ki + 1.5) / 3.0);
            default: return 0.0f;
        }
    }

    void set_slider_norm(int id, float u) {
        u = std::clamp(u, 0.0f, 1.0f);
        switch (id) {
            case 0: {
                const int nf = static_cast<int>(std::lround(u * (total_fractals() - 1)));
                if (nf != fractal_idx) {
                    fractal_idx = nf;
                    if (is_custom_fractal()) load_custom_fractal(fractal_idx - kBuiltinCount, true);
                    reset_view();
                }
            } break;
            case 1: if (!palettes.empty()) {
                const int np = static_cast<int>(std::lround(u * (palettes.size() - 1)));
                if (np != palette_idx) load_palette(np, true);
            } break;
            case 2: {
                const int ni = (32 + static_cast<int>(u * 480.0f)) & ~3;
                if (ni != max_iter) { max_iter = std::clamp(ni, 32, 512); prog_pass = 0; }
            } break;
            case 3: cycle_speed = u * 1.5f; break;
            case 4: kr = -1.5 + u * 3.0; prog_pass = 0; break;
            case 5: ki = -1.5 + u * 3.0; prog_pass = 0; break;
            default: break;
        }
    }

    bool handle_ui_click(GLFWwindow* w, double mx, double my) {
        if (!show_hud) return false;
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
        const float ny = static_cast<float>(1.0 - (my / std::max(wh, 1)) * 2.0);
        if (nx < kPx0 || nx > kPx1 || ny > kPtop || ny < kPbot) return false;

        // Top 4 buttons: [FRAC] [PAL] [COMP] [RST]
        if (ny > kPtop - 0.105f) {
            if (nx < -0.825f) {
                if (!custom_fractals.empty()) {
                    const int ci = is_custom_fractal() ? (fractal_idx - kBuiltinCount) : 0;
                    if (!is_custom_fractal()) { fractal_idx = kBuiltinCount; load_custom_fractal(0, true); reset_view(); }
                    open_in_editor(custom_fractals[static_cast<std::size_t>(ci)].path);
                }
            } else if (nx < -0.685f) {
                if (!palettes.empty()) open_in_editor(palettes[static_cast<std::size_t>(palette_idx)].path);
            } else if (nx < -0.545f) {
                compare_mode = !compare_mode;
                prog_pass = 0;
            } else {
                reset_view();
            }
            return true;
        }

        const float s_top = kPtop - 0.125f;
        const float rh = 0.105f;
        const int id = static_cast<int>((s_top - ny) / rh);
        if (id >= 0 && id < kNumSliders && nx >= kSx0 - 0.02f) {
            set_slider_norm(id, (nx - kSx0) / (kSx1 - kSx0));
            dragging_slider = id;
        }
        return true;
    }

    void draw_ui() {
        if (!show_hud) return;
        draw_rect(kPx0, kPx1, kPbot, kPtop, 0.04f, 0.05f, 0.09f, 0.88f);
        draw_rect(-0.955f, -0.830f, kPtop - 0.090f, kPtop - 0.018f, 0.22f, 0.42f, 0.72f);
        draw_rect(-0.820f, -0.690f, kPtop - 0.090f, kPtop - 0.018f, 0.20f, 0.52f, 0.44f);
        draw_rect(-0.680f, -0.550f, kPtop - 0.090f, kPtop - 0.018f,
                  compare_mode ? 0.82f : 0.30f, compare_mode ? 0.52f : 0.34f, compare_mode ? 0.18f : 0.48f);
        draw_rect(-0.540f, -0.415f, kPtop - 0.090f, kPtop - 0.018f, 0.48f, 0.24f, 0.28f);
        glColor4f(0.97f, 0.98f, 1.0f, 0.96f);
        draw_hud_text(-0.945f, kPtop - 0.040f, 0.011f, 0.024f, "ED FR");
        draw_hud_text(-0.810f, kPtop - 0.040f, 0.011f, 0.024f, "ED PA");
        draw_hud_text(-0.668f, kPtop - 0.040f, 0.011f, 0.024f, "COMP");
        draw_hud_text(-0.525f, kPtop - 0.040f, 0.011f, 0.024f, "RST");

        static constexpr const char* kLabels[kNumSliders] = {"FRAC", "PAL", "ITER", "CYCL", "KRE", "KIM"};
        const float s_top = kPtop - 0.125f;
        const float rh = 0.105f;
        for (int id = 0; id < kNumSliders; ++id) {
            const float ym = s_top - (static_cast<float>(id) + 0.5f) * rh;
            glColor4f(0.86f, 0.92f, 1.0f, 0.95f);
            draw_hud_text(-0.95f, ym + 0.015f, 0.013f, 0.026f, kLabels[id]);

            draw_rect(kSx0, kSx1, ym - 0.022f, ym + 0.022f, 0.13f, 0.16f, 0.22f);
            const float u = get_slider_norm(id);
            const float fx = kSx0 + (kSx1 - kSx0) * u;
            const bool is_live_frac = (id == 0 && is_custom_fractal());
            draw_rect(kSx0, fx, ym - 0.022f, ym + 0.022f,
                      is_live_frac ? 0.90f : 0.24f, is_live_frac ? 0.52f : 0.72f, 0.92f, 0.90f);
            draw_rect(fx - 0.004f, fx + 0.004f, ym - 0.028f, ym + 0.028f, 1.0f, 1.0f, 1.0f, 0.96f);

            char vb[48];
            if (id == 0)      std::snprintf(vb, sizeof(vb), "%s %d/%d", is_custom_fractal() ? "L01Q" : "SIMD", fractal_idx + 1, total_fractals());
            else if (id == 1) std::snprintf(vb, sizeof(vb), "P%d/%d", palette_idx + 1, static_cast<int>(palettes.size()));
            else if (id == 2) std::snprintf(vb, sizeof(vb), "%d", max_iter);
            else if (id == 3) std::snprintf(vb, sizeof(vb), "%.2f", cycle_speed);
            else if (id == 4) std::snprintf(vb, sizeof(vb), "%.3f", kr);
            else              std::snprintf(vb, sizeof(vb), "%.3f", ki);
            glColor4f(1.0f, 1.0f, 1.0f, 0.96f);
            draw_hud_text(kSx0 + 0.010f, ym + 0.012f, 0.011f, 0.022f, vb);
        }
    }

    void draw_telemetry_hud() {
        char buf[128];
        if (!compare_mode) {
            // Compact bottom-left live compute telemetry pill
            draw_rect(-0.97f, 0.14f, -0.96f, -0.82f, 0.03f, 0.04f, 0.08f, 0.80f);
            draw_rect(-0.97f, -0.96f, -0.96f, -0.82f, 0.22f, 0.85f, 0.95f, 0.95f);
            glColor4f(0.88f, 0.96f, 1.0f, 0.96f);
            std::snprintf(buf, sizeof(buf), "L01Q AVX2 %uT  %.1f GFLOP/S  %.0f MITER/S",
                          num_threads, l01q_gflops, l01q_miters_s);
            draw_hud_text(-0.945f, -0.848f, 0.012f, 0.026f, buf);
            glColor4f(0.66f, 0.78f, 0.90f, 0.92f);
            std::snprintf(buf, sizeof(buf), "PASS %.1fMS  %.2fM ITERS  PRESS C TO COMPARE",
                          l01q_ms, static_cast<double>(l01q_iters) * 1e-6);
            draw_hud_text(-0.945f, -0.905f, 0.011f, 0.022f, buf);
            return;
        }

        // Split-screen vertical divider down the center (x = 0)
        draw_rect(-0.003f, 0.003f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.78f);

        // Top side badges: LEFT = L01Q AVX2 | RIGHT = REF SCALAR
        draw_rect(-0.29f, -0.02f, 0.86f, 0.95f, 0.04f, 0.16f, 0.22f, 0.86f);
        draw_rect( 0.02f,  0.34f, 0.86f, 0.95f, 0.24f, 0.10f, 0.06f, 0.86f);
        glColor4f(0.35f, 0.95f, 1.0f, 0.98f);
        draw_hud_text(-0.26f, 0.922f, 0.014f, 0.032f, "L01Q AVX2");
        glColor4f(1.0f, 0.65f, 0.30f, 0.98f);
        draw_hud_text( 0.05f, 0.922f, 0.014f, 0.032f, "REF SCALAR");

        // Bottom live visual throughput comparison bar panel
        draw_rect(-0.96f, 0.96f, -0.96f, -0.71f, 0.03f, 0.04f, 0.08f, 0.88f);
        const double max_gf = std::max({l01q_gflops, ref_gflops, 0.01});
        const float l01q_bar  = static_cast<float>(std::clamp(l01q_gflops / max_gf, 0.03, 1.0));
        const float ref_bar = static_cast<float>(std::clamp(ref_gflops / max_gf, 0.03, 1.0));
        const double speedup = (ref_gflops > 1e-6) ? (l01q_gflops / ref_gflops) : 1.0;

        // Bar 1: L01Q AVX2 (cyan-green)
        draw_rect(-0.62f, 0.56f, -0.79f, -0.735f, 0.10f, 0.13f, 0.18f, 0.90f);
        draw_rect(-0.62f, -0.62f + 1.18f * l01q_bar, -0.79f, -0.735f, 0.18f, 0.86f, 0.92f, 0.94f);
        glColor4f(0.45f, 0.96f, 1.0f, 0.98f);
        draw_hud_text(-0.94f, -0.746f, 0.013f, 0.028f, "L01Q AVX2");
        glColor4f(1.0f, 1.0f, 1.0f, 0.98f);
        std::snprintf(buf, sizeof(buf), "%.1f GFLOP/S  %.1fMS", l01q_gflops, l01q_ms);
        draw_hud_text(-0.60f, -0.748f, 0.012f, 0.025f, buf);

        // Bar 2: Reference Scalar C++ (amber-orange)
        draw_rect(-0.62f, 0.56f, -0.87f, -0.815f, 0.10f, 0.13f, 0.18f, 0.90f);
        draw_rect(-0.62f, -0.62f + 1.18f * ref_bar, -0.87f, -0.815f, 0.92f, 0.45f, 0.18f, 0.94f);
        glColor4f(1.0f, 0.65f, 0.30f, 0.98f);
        draw_hud_text(-0.94f, -0.826f, 0.013f, 0.028f, "REF SCALAR");
        glColor4f(1.0f, 1.0f, 1.0f, 0.98f);
        std::snprintf(buf, sizeof(buf), "%.1f GFLOP/S  %.1fMS", ref_gflops, ref_ms);
        draw_hud_text(-0.60f, -0.828f, 0.012f, 0.025f, buf);

        // Speedup badge on the right
        draw_rect(0.59f, 0.94f, -0.875f, -0.735f, 0.12f, 0.32f, 0.24f, 0.92f);
        glColor4f(0.45f, 1.0f, 0.65f, 0.98f);
        std::snprintf(buf, sizeof(buf), "%.2fX FASTER", speedup);
        draw_hud_text(0.615f, -0.785f, 0.015f, 0.036f, buf);

        glColor4f(0.75f, 0.82f, 0.92f, 0.92f);
        std::snprintf(buf, sizeof(buf), "SAME %u THREADS  L01Q %.0f MITER/S VS REF %.0f MITER/S  C TO EXIT",
                      num_threads, l01q_miters_s, ref_miters_s);
        draw_hud_text(-0.94f, -0.905f, 0.011f, 0.022f, buf);
    }
};

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1280, 720, "L01Q Fractal Visualizer", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);

    FractalApp app;
    app.num_threads = std::max(1u, std::thread::hardware_concurrency());
    app.scan_assets(argc > 0 ? argv[0] : nullptr);
    app.load_palette(0, true);
    if (!app.custom_fractals.empty()) app.load_custom_fractal(0, true);

    app.field_t.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), -1.0f);
    app.field_trap.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), 0.0f);
    app.rgba_buf.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), 0xFF000000u);

    glGenTextures(1, &app.tex_id);
    glBindTexture(GL_TEXTURE_2D, app.tex_id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, app.fb_w, app.fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, app.rgba_buf.data());

    glfwSetWindowUserPointer(win, &app);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* a = static_cast<FractalApp*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS) return;
        if (key == GLFW_KEY_ESCAPE || key == GLFW_KEY_Q) glfwSetWindowShouldClose(w, GLFW_TRUE);
        else if (key == GLFW_KEY_C) {
            a->compare_mode = !a->compare_mode;
            a->prog_pass = 0;
        } else if (key == GLFW_KEY_LEFT_SHIFT || key == GLFW_KEY_RIGHT_SHIFT) {
            a->show_hud = !a->show_hud;
            if (!a->show_hud) a->dragging_slider = -1;
        }
    });

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int) {
        auto* a = static_cast<FractalApp*>(glfwGetWindowUserPointer(w));
        double mx = 0.0, my = 0.0;
        glfwGetCursorPos(w, &mx, &my);
        a->last_mx = mx; a->last_my = my;

        if (action == GLFW_RELEASE) {
            a->dragging_slider = -1;
            a->dragging_pan = false;
            a->dragging_julia = false;
            a->interacting = false;
            return;
        }
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            if (!a->handle_ui_click(w, mx, my)) {
                a->dragging_pan = true;
                a->interacting = true;
            }
        } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
            a->dragging_julia = true;
            a->interacting = true;
        }
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double mx, double my) {
        auto* a = static_cast<FractalApp*>(glfwGetWindowUserPointer(w));
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        if (a->dragging_slider >= 0) {
            const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
            a->set_slider_norm(a->dragging_slider, (nx - FractalApp::kSx0) / (FractalApp::kSx1 - FractalApp::kSx0));
        } else if (a->dragging_pan) {
            const double aspect = static_cast<double>(ww) / static_cast<double>(std::max(wh, 1));
            const double dx = (mx - a->last_mx) / static_cast<double>(std::max(ww, 1));
            const double dy = (my - a->last_my) / static_cast<double>(std::max(wh, 1));
            a->cx -= dx * a->view_h * aspect;
            a->cy += dy * a->view_h;
            a->prog_pass = 0;
        } else if (a->dragging_julia) {
            a->kr = -1.5 + (mx / std::max(ww, 1)) * 3.0;
            a->ki =  1.5 - (my / std::max(wh, 1)) * 3.0;
            a->prog_pass = 0;
        }
        a->last_mx = mx; a->last_my = my;
    });

    glfwSetScrollCallback(win, [](GLFWwindow* w, double /*xoff*/, double yoff) {
        auto* a = static_cast<FractalApp*>(glfwGetWindowUserPointer(w));
        double mx = 0.0, my = 0.0;
        glfwGetCursorPos(w, &mx, &my);
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const double aspect = static_cast<double>(ww) / static_cast<double>(std::max(wh, 1));
        const double u = mx / std::max(ww, 1) - 0.5;
        const double v = 0.5 - my / std::max(wh, 1);

        // Zoom smoothly toward cursor in double precision
        const double wx = a->cx + u * a->view_h * aspect;
        const double wy = a->cy + v * a->view_h;
        const double factor = (yoff > 0.0) ? 0.80 : 1.25;
        a->view_h = std::clamp(a->view_h * factor, 1e-13, 8.0);
        a->cx = wx - u * a->view_h * aspect;
        a->cy = wy - v * a->view_h;
        a->prog_pass = 0;
    });

    std::cout << "=== L01Q Fractal Visualizer (AVX2 SimdF64 + Live Hot-Reload .l01q Fractals & Palettes) ===\n"
              << "  Left-Drag: Pan | Scroll: Deep f64 Zoom | Right-Drag: Morph Julia/Custom (kr, ki)\n"
              << "  Press SHIFT for compact sliders & [ED FRAC] / [ED PAL] live editors!\n";

    double prev_t = glfwGetTime();
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.05));
        prev_t = now;
        app.time_sec += dt;

        // Hot-reload watcher every 0.25s
        if (now >= app.next_watch_t) {
            app.next_watch_t = now + 0.25;
            app.load_palette(app.palette_idx, false);
            if (app.is_custom_fractal()) {
                app.load_custom_fractal(app.fractal_idx - FractalApp::kBuiltinCount, false);
            }
        }

        // Handle window resize cleanly
        int cur_w = 1, cur_h = 1;
        glfwGetFramebufferSize(win, &cur_w, &cur_h);
        if (cur_w != app.fb_w || cur_h != app.fb_h) {
            app.fb_w = std::max(64, cur_w);
            app.fb_h = std::max(64, cur_h);
            app.field_t.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), -1.0f);
            app.field_trap.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), 0.0f);
            app.rgba_buf.assign(static_cast<std::size_t>(app.fb_w * app.fb_h), 0xFF000000u);
            glBindTexture(GL_TEXTURE_2D, app.tex_id);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, app.fb_w, app.fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, app.rgba_buf.data());
            app.prog_pass = 0;
        }

        // Progressive fractal computation: 4x -> 2x -> 1x (stays at 4x while dragging for 60 FPS!)
        if (app.prog_pass < 3) {
            static constexpr int kScales[3] = {4, 2, 1};
            app.compute_fractal_pass(kScales[app.prog_pass]);
            if (!app.interacting) ++app.prog_pass;
        }

        // Always update the live .l01q palette LUT & re-colorize (60+ FPS even while zooming!)
        app.rebuild_palette_lut();
        app.colorize_framebuffer();

        glViewport(0, 0, app.fb_w, app.fb_h);
        glClear(GL_COLOR_BUFFER_BIT);
        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();

        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, app.tex_id);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, app.fb_w, app.fb_h, GL_RGBA, GL_UNSIGNED_BYTE, app.rgba_buf.data());
        glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
        glTexCoord2f(1.0f, 0.0f); glVertex2f( 1.0f, -1.0f);
        glTexCoord2f(1.0f, 1.0f); glVertex2f( 1.0f,  1.0f);
        glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f,  1.0f);
        glEnd();
        glDisable(GL_TEXTURE_2D);

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        app.draw_telemetry_hud();
        app.draw_ui();
        glDisable(GL_BLEND);

        const char* fname = app.is_custom_fractal()
            ? app.custom_fractals[static_cast<std::size_t>(app.fractal_idx - FractalApp::kBuiltinCount)].label.c_str()
            : FractalApp::kBuiltinNames[app.fractal_idx];
        const char* pname = app.palettes.empty() ? "none" : app.palettes[static_cast<std::size_t>(app.palette_idx)].label.c_str();
        const double zoom = 2.6 / std::max(app.view_h, 1e-15);
        std::snprintf(title_buf, sizeof(title_buf),
                      "L01Q Fractal Viz | %s | %s | Zoom %.2ex | %.1f GFLOP/s | [C] Compare [Shift] UI",
                      fname, pname, zoom, app.l01q_gflops);
        glfwSetWindowTitle(win, title_buf);

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glDeleteTextures(1, &app.tex_id);
    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
