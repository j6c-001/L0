#include "audio.h"
#include "kernels.h"

#include <l01q/l01q.h>
#include <l01q/runtime.h>

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <array>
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

struct AudioVizApp {
    static constexpr int kBands = 64; // 64 log-spaced bands (8 x 8-wide AVX2 passes!)

    boids::AudioEngine audio;
    struct Entry { std::string label, path; };
    std::vector<Entry> tracks;
    std::vector<Entry> kernels;
    int track_idx = 0;
    int kernel_idx = 0;

    // Live-compiled L01Q visualizer kernel + hot-reload watcher state
    l01q::RuntimeProgram active_prog{};
    bool has_prog = false;
    std::filesystem::file_time_type last_mtime{};
    double next_watch_t = 0.0;
    float reload_flash = 0.0f;
    std::string status_msg = "OK";

    // 64-band L01Q AVX2 Goertzel spectrum arrays
    std::array<float, kBands> coeff{}, norm{}, s1{}, s2{}, raw_mag{}, smooth_mag{}, peak_mag{}, flux_mag{};
    std::array<float, boids::AudioEngine::kWindowSize> win_buf{};
    float bass_e = 0.0f, time_sec = 0.0f;

    // Evaluated per-band geometry & color outputs from the live .l01q kernel:
    // (x0, y0, x1, y1, thick, r, g, b)
    std::array<float, kBands> out_x0{}, out_y0{}, out_x1{}, out_y1{}, out_thick{}, out_r{}, out_g{}, out_b{};

    // Compact Shift-toggled slider UI state
    bool show_hud = false;
    int dragging_slider = -1; // 0=KERNEL, 1=TRACK, 2=GAIN, 3=SMOOTH
    float gain = 1.15f;       // 0.3 .. 3.0
    float smooth_amt = 0.72f; // 0.1 .. 0.95

    void init_bands() {
        // 64 logarithmically spaced center frequencies from 35 Hz to 14,000 Hz
        const float f_lo = 35.0f, f_hi = 14000.0f;
        for (int b = 0; b < kBands; ++b) {
            const float u = static_cast<float>(b) / static_cast<float>(kBands - 1);
            const float freq = f_lo * std::pow(f_hi / f_lo, u);
            const float w = 2.0f * std::numbers::pi_v<float> * freq / static_cast<float>(boids::AudioEngine::kSampleRate);
            coeff[b] = 2.0f * std::cos(w);
            norm[b]  = (2.0f / static_cast<float>(boids::AudioEngine::kWindowSize)) * (2.2f + u * 5.8f);
        }
    }

    void scan_assets(const char* argv0, const std::string& cli_track) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path bin_dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        if (ec || bin_dir.empty()) bin_dir = fs::weakly_canonical(argv0 ? argv0 : ".", ec).parent_path();

        // 1. Scan .l01q visualizer kernels (prefer source dir so editing in CLion hot-reloads immediately!)
        std::vector<fs::path> kdirs;
#ifdef L01Q_VIZ_SOURCE_KERNELS_DIR
        kdirs.emplace_back(L01Q_VIZ_SOURCE_KERNELS_DIR);
#endif
        kdirs.push_back(bin_dir / "kernels");
        for (const auto& dir : kdirs) {
            if (!fs::is_directory(dir, ec) || ec) continue;
            std::vector<fs::path> files;
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (e.is_regular_file(ec) && e.path().extension() == ".l01q") files.push_back(e.path());
            }
            if (!files.empty()) {
                std::sort(files.begin(), files.end());
                for (const auto& p : files) kernels.push_back({p.filename().string(), p.string()});
                break;
            }
        }

        // 2. Scan MP3 tracks (reuse boids_symphony assets + optional CLI track + built-in synth)
        if (!cli_track.empty()) tracks.push_back({fs::path(cli_track).filename().string(), cli_track});
        std::vector<fs::path> adirs;
#ifdef L01Q_VIZ_SOURCE_AUDIO_DIR
        adirs.emplace_back(L01Q_VIZ_SOURCE_AUDIO_DIR);
#endif
        adirs.push_back(bin_dir / "../games/boids_symphony/assets");
        for (const auto& dir : adirs) {
            if (!fs::is_directory(dir, ec) || ec) continue;
            std::vector<fs::path> files;
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (!e.is_regular_file(ec)) continue;
                const auto ext = e.path().extension().string();
                if (ext == ".mp3" || ext == ".wav" || ext == ".ogg" || ext == ".flac") files.push_back(e.path());
            }
            if (!files.empty()) {
                std::sort(files.begin(), files.end());
                for (const auto& p : files) tracks.push_back({p.filename().string(), p.string()});
                break;
            }
        }
        tracks.push_back({"Built-in Synth", ""});
    }

    bool load_kernel(int idx, bool force = false) {
        if (kernels.empty()) return false;
        kernel_idx = std::clamp(idx, 0, static_cast<int>(kernels.size()) - 1);
        const std::filesystem::path p = kernels[static_cast<std::size_t>(kernel_idx)].path;
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(p, ec);
        if (!force && has_prog && !ec && mtime == last_mtime) return true;

        std::ifstream ifs(p);
        if (!ifs) { status_msg = "ERR: cannot open file"; return false; }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string src = ss.str();

        auto res = l01q::compile_runtime(src);
        if (!res) {
            char eb[160];
            std::snprintf(eb, sizeof(eb), "L%u:%u %s", res.error().line, res.error().col, res.error().message.c_str());
            status_msg = eb;
            std::cout << "[audio_viz] compile error in " << p.filename().string() << " -> " << status_msg << "\n" << std::flush;
            last_mtime = mtime;
            return false;
        }
        if (res->ir.param_count != 6 || res->ir.ret_count != 8) {
            status_msg = "ERR: need 6 f64 params & 8-tuple (x0,y0,x1,y1,thick,r,g,b)";
            std::cout << "[audio_viz] " << p.filename().string() << ": " << status_msg << "\n" << std::flush;
            last_mtime = mtime;
            return false;
        }

        active_prog = *res;
        has_prog = true;
        last_mtime = mtime;
        reload_flash = 0.85f;
        const auto rep = active_prog.audit();
        char okb[128];
        std::snprintf(okb, sizeof(okb), "OK (%u insts, %u regs, %u br)", rep.instrs, rep.regs, rep.branches);
        status_msg = okb;
        std::cout << "[audio_viz] loaded " << p.string() << " -> " << status_msg << "\n" << std::flush;
        return true;
    }

    void open_kernel_in_editor() {
        if (kernels.empty()) return;
        const std::string& p = kernels[static_cast<std::size_t>(kernel_idx)].path;
        std::cout << "[audio_viz] opening for live edit: " << p << "\n" << std::flush;
        const std::string cmd = "xdg-open \"" + p + "\" >/dev/null 2>&1 &";
        const int rc = std::system(cmd.c_str());
        (void)rc;
    }

    void set_track(int idx) {
        if (tracks.empty()) return;
        const int c = std::clamp(idx, 0, static_cast<int>(tracks.size()) - 1);
        if (c == track_idx) return;
        track_idx = c;
        audio.start(tracks[static_cast<std::size_t>(track_idx)].path);
    }

    void update_spectrum(float dt) {
        audio.copy_window(win_buf.data());
        s1.fill(0.0f);
        s2.fill(0.0f);

        // 64 bands in 8-wide AVX2 SimdF32 via L01Q kAudioGoertzelStep & kAudioGoertzelMag!
        for (int i = 0; i < boids::AudioEngine::kWindowSize; ++i) {
            l01q::run_soa<l01q::SimdF32>(
                boids::kAudioGoertzelStep, kBands,
                l01q::soa_fields(l01q::soa_in<"coeff">(coeff.data()), l01q::soa_in<"s1">(s1.data()), l01q::soa_in<"s2">(s2.data())),
                l01q::soa_fields(l01q::soa_out<"s1">(s1.data()), l01q::soa_out<"s2">(s2.data())),
                win_buf[i]);
        }
        l01q::run_soa<l01q::SimdF32>(
            boids::kAudioGoertzelMag, kBands,
            l01q::soa_fields(l01q::soa_in<"coeff">(coeff.data()), l01q::soa_in<"s1">(s1.data()),
                           l01q::soa_in<"s2">(s2.data()), l01q::soa_in<"norm">(norm.data())),
            l01q::soa_fields(l01q::soa_out<"mag">(raw_mag.data())));

        const float alpha_down = std::clamp(1.0f - smooth_amt, 0.05f, 0.90f);
        const float alpha_up   = std::min(1.0f, alpha_down * 2.4f);
        float b_acc = 0.0f;
        for (int b = 0; b < kBands; ++b) {
            const float v = std::clamp(raw_mag[b] * gain, 0.0f, 1.8f);
            const float prev = smooth_mag[b];
            smooth_mag[b] += (v - prev) * (v > prev ? alpha_up : alpha_down);
            const float diff = std::max(0.0f, v - prev * 1.10f);
            flux_mag[b] = std::max(flux_mag[b] * std::exp(-dt * 9.0f), std::min(1.5f, diff * 2.4f));
            peak_mag[b] = std::max(smooth_mag[b], std::max(0.0f, peak_mag[b] - dt * 0.45f));
            if (b < 8) b_acc += smooth_mag[b];
        }
        bass_e = b_acc * (1.0f / 8.0f);
    }

    void eval_active_kernel() {
        if (!has_prog) return;
        for (int b = 0; b < kBands; ++b) {
            const double u = static_cast<double>(b) / static_cast<double>(kBands - 1);
            const std::array<uint64_t, 6> args = {
                std::bit_cast<uint64_t>(u),
                std::bit_cast<uint64_t>(static_cast<double>(smooth_mag[b])),
                std::bit_cast<uint64_t>(static_cast<double>(flux_mag[b])),
                std::bit_cast<uint64_t>(static_cast<double>(peak_mag[b])),
                std::bit_cast<uint64_t>(static_cast<double>(bass_e)),
                std::bit_cast<uint64_t>(static_cast<double>(time_sec))
            };
            const auto res = active_prog.eval(args);
            out_x0[b]    = static_cast<float>(res.as_f64(0));
            out_y0[b]    = static_cast<float>(res.as_f64(1));
            out_x1[b]    = static_cast<float>(res.as_f64(2));
            out_y1[b]    = static_cast<float>(res.as_f64(3));
            out_thick[b] = static_cast<float>(res.as_f64(4));
            out_r[b]     = static_cast<float>(res.as_f64(5));
            out_g[b]     = static_cast<float>(res.as_f64(6));
            out_b[b]     = static_cast<float>(res.as_f64(7));
        }
    }

    // Compact Shift-toggled Slider UI (top-left card)
    static constexpr float kPx0 = -0.96f, kPx1 = -0.44f, kPtop = 0.94f, kPbot = 0.36f;
    static constexpr float kSx0 = -0.76f, kSx1 = -0.46f;
    static constexpr int kNumSliders = 4;

    float get_slider_norm(int id) const noexcept {
        switch (id) {
            case 0: return (kernels.size() > 1) ? static_cast<float>(kernel_idx) / static_cast<float>(kernels.size() - 1) : 0.0f;
            case 1: return (tracks.size() > 1)  ? static_cast<float>(track_idx)  / static_cast<float>(tracks.size() - 1)  : 0.0f;
            case 2: return (gain - 0.3f) / 2.7f;
            case 3: return (smooth_amt - 0.1f) / 0.85f;
            default: return 0.0f;
        }
    }

    void set_slider_norm(int id, float u) {
        u = std::clamp(u, 0.0f, 1.0f);
        switch (id) {
            case 0: if (!kernels.empty()) {
                const int nk = static_cast<int>(std::lround(u * (kernels.size() - 1)));
                if (nk != kernel_idx) load_kernel(nk, true);
            } break;
            case 1: if (!tracks.empty()) set_track(static_cast<int>(std::lround(u * (tracks.size() - 1)))); break;
            case 2: gain = 0.3f + u * 2.7f; break;
            case 3: smooth_amt = 0.1f + u * 0.85f; break;
            default: break;
        }
    }

    bool handle_mouse(GLFWwindow* w, double mx, double my) {
        if (!show_hud) return false;
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
        const float ny = static_cast<float>(1.0 - (my / std::max(wh, 1)) * 2.0);
        if (nx < kPx0 || nx > kPx1 || ny > kPtop || ny < kPbot) return false;

        // Top buttons: [EDIT] and [RELOAD]
        if (ny > kPtop - 0.11f) {
            if (nx < -0.70f) open_kernel_in_editor();
            else             load_kernel(kernel_idx, true);
            return true;
        }
        const float s_top = kPtop - 0.13f;
        const float rh = 0.105f;
        const int id = static_cast<int>((s_top - ny) / rh);
        if (id >= 0 && id < kNumSliders && nx >= kSx0 - 0.02f) {
            const float u = std::clamp((nx - kSx0) / (kSx1 - kSx0), 0.0f, 1.0f);
            set_slider_norm(id, u);
            dragging_slider = id;
        }
        return true;
    }

    void update_drag(GLFWwindow* w, double mx) {
        if (dragging_slider < 0) return;
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
        set_slider_norm(dragging_slider, (nx - kSx0) / (kSx1 - kSx0));
    }

    void draw_ui() {
        if (!show_hud) return;
        draw_rect(kPx0, kPx1, kPbot, kPtop, 0.05f, 0.06f, 0.10f, 0.86f);
        draw_rect(-0.94f, -0.71f, kPtop - 0.095f, kPtop - 0.020f, 0.20f, 0.45f, 0.72f);
        draw_rect(-0.69f, -0.46f, kPtop - 0.095f, kPtop - 0.020f, 0.18f, 0.35f + reload_flash * 0.55f, 0.32f);
        glColor4f(0.96f, 0.98f, 1.0f, 0.96f);
        draw_hud_text(-0.88f, kPtop - 0.042f, 0.015f, 0.032f, "EDIT");
        draw_hud_text(-0.65f, kPtop - 0.042f, 0.015f, 0.032f, "RELOAD");

        static constexpr const char* kLabels[kNumSliders] = {"KERN", "TRK", "GAIN", "SMTH"};
        const float s_top = kPtop - 0.13f;
        const float rh = 0.105f;
        for (int id = 0; id < kNumSliders; ++id) {
            const float ym = s_top - (static_cast<float>(id) + 0.5f) * rh;
            glColor4f(0.85f, 0.92f, 1.0f, 0.95f);
            draw_hud_text(-0.94f, ym + 0.016f, 0.014f, 0.028f, kLabels[id]);

            draw_rect(kSx0, kSx1, ym - 0.022f, ym + 0.022f, 0.13f, 0.16f, 0.22f);
            const float u = get_slider_norm(id);
            const float fx = kSx0 + (kSx1 - kSx0) * u;
            draw_rect(kSx0, fx, ym - 0.022f, ym + 0.022f, 0.24f, 0.72f, 0.90f, 0.90f);
            draw_rect(fx - 0.004f, fx + 0.004f, ym - 0.028f, ym + 0.028f, 1.0f, 1.0f, 1.0f, 0.96f);

            char vb[24];
            if (id == 0)      std::snprintf(vb, sizeof(vb), "K%d/%d", kernel_idx + 1, static_cast<int>(kernels.size()));
            else if (id == 1) std::snprintf(vb, sizeof(vb), "T%d/%d", track_idx + 1, static_cast<int>(tracks.size()));
            else if (id == 2) std::snprintf(vb, sizeof(vb), "%.2f", gain);
            else              std::snprintf(vb, sizeof(vb), "%.2f", smooth_amt);
            glColor4f(1.0f, 1.0f, 1.0f, 0.96f);
            draw_hud_text(kSx0 + 0.010f, ym + 0.012f, 0.012f, 0.024f, vb);
        }
    }

    void draw_visualizer(float aspect) {
        // Isotropic projection: y in [-1, 1], x in [-aspect, +aspect] so circles/spirals stay round!
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(-aspect, aspect, -1.0, 1.0, -1.0, 1.0);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();

        // Subtle oscilloscope backdrop from raw mono audio window
        glLineWidth(1.5f);
        glBegin(GL_LINE_STRIP);
        glColor4f(0.18f, 0.32f, 0.50f, 0.28f);
        for (int i = 0; i < boids::AudioEngine::kWindowSize; i += 2) {
            const float x = -aspect + 2.0f * aspect * static_cast<float>(i) / static_cast<float>(boids::AudioEngine::kWindowSize - 1);
            glVertex2f(x, win_buf[i] * 0.36f);
        }
        glEnd();

        // Render all 64 segments directly from the live .l01q kernel outputs:
        // (x0, y0) -> (x1, y1) with half-width `thick` and color (r, g, b).
        glBegin(GL_QUADS);
        for (int b = 0; b < kBands; ++b) {
            const float r = std::clamp(out_r[b], 0.0f, 1.0f);
            const float g = std::clamp(out_g[b], 0.0f, 1.0f);
            const float bl = std::clamp(out_b[b], 0.0f, 1.0f);
            const float th = std::clamp(out_thick[b], 0.0f, 0.35f);
            if (th <= 0.0005f || (r + g + bl) <= 0.001f) continue;

            const float x0 = out_x0[b], y0 = out_y0[b];
            const float x1 = out_x1[b], y1 = out_y1[b];
            const float dx = x1 - x0, dy = y1 - y0;
            const float len = std::hypot(dx, dy);

            float nx = 0.0f, ny = th;
            float ax0 = x0, ay0 = y0, ax1 = x1, ay1 = y1;
            if (len < 1e-4f) {
                // Zero-length segment -> draw a glowing square/dot of radius `th`
                ax0 = x0 - th; ax1 = x0 + th;
                nx = 0.0f; ny = th;
            } else {
                const float inv = th / len;
                nx = -dy * inv;
                ny =  dx * inv;
            }

            // Soft additive outer glow halo (2x wider, low alpha)
            const float hnx = nx * 2.1f, hny = ny * 2.1f;
            glColor4f(r * 0.45f, g * 0.45f, bl * 0.45f, 0.22f);
            glVertex2f(ax0 - hnx, ay0 - hny); glVertex2f(ax0 + hnx, ay0 + hny);
            glColor4f(r * 0.65f, g * 0.65f, bl * 0.65f, 0.28f);
            glVertex2f(ax1 + hnx, ay1 + hny); glVertex2f(ax1 - hnx, ay1 - hny);

            // Crisp bright core segment (gradient from P0 -> P1)
            glColor4f(r * 0.55f, g * 0.55f, bl * 0.55f, 0.85f);
            glVertex2f(ax0 - nx, ay0 - ny); glVertex2f(ax0 + nx, ay0 + ny);
            glColor4f(r, g, bl, 0.98f);
            glVertex2f(ax1 + nx, ay1 + ny); glVertex2f(ax1 - nx, ay1 - ny);
        }
        glEnd();

        // Restore normalized [-1, 1] projection for the Shift HUD
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
    }
};

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1280, 760, "L01Q Live Audio Visualizer", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);

    AudioVizApp app;
    app.init_bands();
    app.scan_assets(argc > 0 ? argv[0] : nullptr, (argc >= 2) ? argv[1] : "");
    app.load_kernel(0, true);
    if (!app.tracks.empty()) app.audio.start(app.tracks[0].path);
    glfwSetWindowUserPointer(win, &app);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* a = static_cast<AudioVizApp*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS) return;
        if (key == GLFW_KEY_ESCAPE || key == GLFW_KEY_Q) {
            glfwSetWindowShouldClose(w, GLFW_TRUE);
        } else if (key == GLFW_KEY_LEFT_SHIFT || key == GLFW_KEY_RIGHT_SHIFT) {
            a->show_hud = !a->show_hud;
            if (!a->show_hud) a->dragging_slider = -1;
        }
    });

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int) {
        auto* a = static_cast<AudioVizApp*>(glfwGetWindowUserPointer(w));
        if (action == GLFW_RELEASE) { a->dragging_slider = -1; return; }
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            double mx = 0.0, my = 0.0;
            glfwGetCursorPos(w, &mx, &my);
            a->handle_mouse(w, mx, my);
        }
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double mx, double /*my*/) {
        auto* a = static_cast<AudioVizApp*>(glfwGetWindowUserPointer(w));
        if (a->dragging_slider >= 0) a->update_drag(w, mx);
    });

    std::cout << "=== L01Q Live-Coded Audio Spectrum Visualizer (64-band AVX2 Goertzel + Hot-Reload .l01q) ===\n"
              << "  Press SHIFT to open the compact slider UI (choose kernel/track or click EDIT)\n"
              << "  Edit & save any .l01q file in examples/audio_viz/kernels/ for instant hot-reload!\n";

    double prev_t = glfwGetTime();
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.05));
        prev_t = now;
        app.time_sec += dt;
        app.reload_flash = std::max(0.0f, app.reload_flash - dt);

        // Hot-reload watcher: poll active .l01q file every 0.25s
        if (now >= app.next_watch_t) {
            app.next_watch_t = now + 0.25;
            app.load_kernel(app.kernel_idx, false);
        }

        // 1. 64-band L01Q AVX2 Goertzel spectrum analysis
        app.update_spectrum(dt);

        // 2. Evaluate the live-compiled .l01q visualizer kernel across all 64 bands
        app.eval_active_kernel();

        // 3. Render
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        const float aspect = static_cast<float>(fb_w) / static_cast<float>(std::max(fb_h, 1));
        glViewport(0, 0, fb_w, fb_h);
        const float bg = app.bass_e * 0.04f;
        glClearColor(0.03f + bg, 0.035f + bg * 0.4f, 0.065f + bg * 1.3f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        app.draw_visualizer(aspect);

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        app.draw_ui();
        glDisable(GL_BLEND);

        const char* kname = app.kernels.empty() ? "none" : app.kernels[static_cast<std::size_t>(app.kernel_idx)].label.c_str();
        const char* tname = app.tracks.empty()  ? "Synth" : app.tracks[static_cast<std::size_t>(app.track_idx)].label.c_str();
        std::snprintf(title_buf, sizeof(title_buf),
                      "L01Q Audio Viz | %s [%s] | %s | [Shift] UI & Edit",
                      kname, app.status_msg.c_str(), tname);
        glfwSetWindowTitle(win, title_buf);

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    app.audio.stop();
    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
