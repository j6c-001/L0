#include "audio.h"
#include "kernels.h"

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

namespace {

struct FastRng {
    uint64_t s = 0x517CC1B727220A95ULL;
    uint32_t next_u32() noexcept {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float next_f() noexcept { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
    float range(float lo, float hi) noexcept { return lo + (hi - lo) * next_f(); }
};

void set_perspective(float fovy_deg, float aspect, float znear, float zfar) {
    const float f = 1.0f / std::tan(0.5f * fovy_deg * (std::numbers::pi_v<float> / 180.0f));
    float m[16] = {};
    m[0]  = f / std::max(aspect, 0.01f);
    m[5]  = f;
    m[10] = (zfar + znear) / (znear - zfar);
    m[11] = -1.0f;
    m[14] = (2.0f * zfar * znear) / (znear - zfar);
    glMatrixMode(GL_PROJECTION);
    glLoadMatrixf(m);
}

void set_look_at_up(float ex, float ey, float ez, float cx, float cy, float cz, float upx, float upy, float upz) {
    float fx = cx - ex, fy = cy - ey, fz = cz - ez;
    const float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    if (fl > 1e-6f) { fx /= fl; fy /= fl; fz /= fl; }
    float sx = fy * upz - fz * upy, sy = fz * upx - fx * upz, sz = fx * upy - fy * upx;
    const float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (sl > 1e-6f) { sx /= sl; sy /= sl; sz /= sl; }
    const float ux = sy * fz - sz * fy, uy = sz * fx - sx * fz, uz = sx * fy - sy * fx;
    float m[16] = {
        sx, ux, -fx, 0.0f,
        sy, uy, -fy, 0.0f,
        sz, uz, -fz, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    m[12] = -(sx * ex + sy * ey + sz * ez);
    m[13] = -(ux * ex + uy * ey + uz * ez);
    m[14] =  (fx * ex + fy * ey + fz * ez);
    glMatrixMode(GL_MODELVIEW);
    glLoadMatrixf(m);
}

// Compact 3x5 bitmap HUD font (zero external font dependencies)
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
        case 'Q': bits = 0b010'101'101'011'001; break;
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
        case '%': bits = 0b101'001'010'100'101; break;
        case '*': bits = 0b000'101'010'101'000; break;
        case '.': bits = 0b000'000'000'000'010; break;
        case ':': bits = 0b000'010'000'010'000; break;
        case '-': bits = 0b000'000'111'000'000; break;
        default: return;
    }
    const float pw = w / 3.0f, ph = h / 5.0f;
    for (int row = 0; row < 5; ++row) {
        for (int col = 0; col < 3; ++col) {
            const int bit = (4 - row) * 3 + (2 - col);
            if ((bits >> bit) & 1u) {
                const float px = x + col * pw;
                const float py = y - row * ph;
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

struct SpeciesConfig {
    const char* name;
    const char* short_name;
    float r, g, b;
    uint8_t shape;      // 0=pyramid, 1=dart, 2=delta, 3=diamond
    float size;
    bool alive;
    float weight;       // relative flock share [0.05..1.0]
    int trajectory;     // 0=FIG8, 1=HELX, 2=TORS, 3=BFLY, 4=STAR
    float sep_r, vis_r;
    float sep_w, ali_w, coh_w, fear_scale, vortex_w, bloom_w, max_spd;
    // Per-species audio modulation routing (evaluated in L01Q kSpeciesAudioMod!)
    int audio_band;     // 0..7
    int mod_target;     // 0=BLOM, 1=SEP, 2=COH, 3=ALI, 4=SPD, 5=FEAR
    int mod_mode;       // 0=ABS, 1=ADD (additive with exponential decay)
    float mod_amt;      // 0.0..3.0
    float mod_decay;    // 0.5..8.0 (used in ADD mode)
};

constexpr int kNumSpecies = 10;
constexpr const char* kTrajNames[5]   = {"FIG8", "HELX", "TORS", "BFLY", "STAR"};
constexpr const char* kModTgtNames[6] = {"BLOM", "SEP", "COH", "ALI", "SPD", "FEAR"};
constexpr const char* kModModeNames[2]= {"ABS", "ADD"};

inline std::array<SpeciesConfig, kNumSpecies> make_default_species() {
    return {{
        {"Solar Pyramids", "SOLAR",  1.00f, 0.78f, 0.18f, 0, 1.55f, true, 0.5f, 0, 6.0f, 22.0f, 34.0f, 3.0f, 12.0f, 1.0f,  14.0f, 85.0f, 34.0f, 0, 0, 1, 1.2f, 3.0f},
        {"Crimson Titans", "TITAN*", 1.00f, 0.22f, 0.28f, 0, 1.85f, true, 0.5f, 3, 6.8f, 24.0f, 38.0f, 2.8f, 11.0f, 1.0f, -16.0f, 95.0f, 40.0f, 1, 5, 1, 1.3f, 2.6f},
        {"Cyan Darts",     "CYAN",   0.18f, 0.92f, 1.00f, 1, 1.25f, true, 0.5f, 1, 5.2f, 20.0f, 30.0f, 3.4f, 14.0f, 1.0f,  18.0f, 75.0f, 44.0f, 2, 0, 1, 1.0f, 3.2f},
        {"Emerald Swifts", "EMERLD", 0.20f, 0.96f, 0.55f, 1, 1.20f, true, 0.5f, 1, 5.0f, 20.0f, 28.0f, 3.4f, 14.0f, 1.0f, -18.0f, 72.0f, 46.0f, 3, 2, 0, 1.0f, 3.0f},
        {"Azure Kites",    "AZURE",  0.30f, 0.58f, 1.00f, 3, 1.40f, true, 0.5f, 2, 5.6f, 22.0f, 32.0f, 3.0f, 12.5f, 1.0f,  13.0f, 78.0f, 40.0f, 3, 3, 0, 1.0f, 2.8f},
        {"Violet Deltas",  "VIOLET", 0.76f, 0.35f, 1.00f, 2, 1.15f, true, 0.5f, 2, 5.0f, 19.0f, 30.0f, 3.2f, 13.0f, 1.0f,  20.0f, 82.0f, 48.0f, 4, 1, 1, 1.2f, 3.5f},
        {"Magenta Razors", "MAGNTA", 1.00f, 0.25f, 0.78f, 2, 1.10f, true, 0.5f, 0, 5.0f, 19.0f, 30.0f, 3.0f, 12.5f, 1.0f, -20.0f, 90.0f, 52.0f, 5, 0, 1, 1.3f, 4.0f},
        {"Ice Sparklers",  "ICE",    0.72f, 0.95f, 1.00f, 3, 1.00f, true, 0.5f, 4, 4.8f, 18.0f, 30.0f, 3.0f, 12.0f, 1.0f,  22.0f, 88.0f, 54.0f, 6, 4, 1, 1.4f, 4.5f},
        {"Amber Falcons",  "FALCN*", 1.00f, 0.52f, 0.12f, 2, 1.75f, true, 0.5f, 3, 6.5f, 26.0f, 36.0f, 2.8f, 10.5f, 1.0f,  16.0f, 80.0f, 56.0f, 7, 5, 1, 1.3f, 3.2f},
        {"White Phantoms", "PHNTM*", 0.95f, 0.97f, 1.00f, 1, 1.40f, true, 0.5f, 4, 5.8f, 24.0f, 34.0f, 3.1f, 12.5f, 1.0f, -18.0f, 95.0f, 52.0f, 0, 0, 1, 1.4f, 2.8f}
    }};
}

inline float base_species_fear(int me, int other) noexcept {
    if (me == other) return 0.0f;
    const bool other_pred = (other == 1 || other == 8 || other == 9);
    const bool me_pred    = (me == 1 || me == 8 || me == 9);
    if (!me_pred && other_pred) return -68.0f;
    if (me_pred && !other_pred) return +22.0f;
    if (me_pred && other_pred)  return -42.0f;
    return -18.0f;
}

enum class ExecMode : int { L0MultiCore = 0, L0SingleCore = 1, ScalarSingleCore = 2 };
const char* exec_mode_name(ExecMode m) noexcept {
    switch (m) {
        case ExecMode::L0MultiCore:      return "L01Q-MC";
        case ExecMode::L0SingleCore:     return "L01Q-1C";
        case ExecMode::ScalarSingleCore: return "SCLR";
    }
    return "";
}

struct BoidsApp {
    static constexpr int kMaxBoids = 131072; // 128K 3D boids!
    static constexpr int kNeighbors = 8;
    static constexpr int kGridX = 32, kGridY = 16, kGridZ = 32;
    static constexpr int kGridCells = kGridX * kGridY * kGridZ;
    static constexpr float kCellSize = 6.0f;

    std::array<SpeciesConfig, kNumSpecies> sp_cfg = make_default_species();
    std::array<int, kNumSpecies> sp_share_pct{};
    int active_species = kNumSpecies;
    int selected_sp = 0; // Currently inspected species in Shift UI

    ExecMode exec_mode = ExecMode::L0MultiCore;
    int active_boids = 24576;
    int num_threads = 1;
    bool auto_cam = true;
    bool show_hud = false; // Hidden by default; toggle with Shift!
    int dragging_id = -1;  // 0..11 = per-species sliders, 100..102 = global sliders, 200 = BOIDS top slider, 300..309 = inline species share sliders
    float log_flash = 0.0f;
    float time_sec = 0.0f;

    // Playlist
    struct TrackEntry { std::string label, path; };
    std::vector<TrackEntry> playlist;
    int track_idx = 0;
    boids::AudioEngine audio;

    // L01Q 8-band Goertzel state
    std::array<float, 8> band_coeff{}, band_norm{}, band_s1{}, band_s2{}, band_raw{}, band_smooth{}, band_avg{}, band_burst{};
    std::array<float, boids::AudioEngine::kWindowSize> audio_win{};
    float energy_bass = 0.0f, energy_mid = 0.0f, energy_high = 0.0f, beat_pulse = 0.0f;

    // L01Q Per-Species Audio Modulator SoA buffers (size 10, evaluated in L01Q kSpeciesAudioMod!)
    std::array<float, kNumSpecies> sp_band_in{}, sp_burst_in{}, sp_env{}, sp_mode_f{}, sp_amt_f{}, sp_dec_f{}, sp_tgt_f{};
    std::array<float, kNumSpecies> sp_b_blom{}, sp_b_sep{}, sp_b_coh{}, sp_b_ali{}, sp_b_spd{}, sp_b_fear{};
    std::array<float, kNumSpecies> sp_m_blom{}, sp_m_sep{}, sp_m_coh{}, sp_m_ali{}, sp_m_spd{}, sp_m_fear{};

    // SoA Boids
    std::vector<float> x, y, z, vx, vy, vz, fx, fy, fz;
    std::vector<uint8_t> species;
    std::vector<float> sep_r, vis_r, sep_w, ali_w, coh_w, vortex_w, pulse_w, guide_w, max_spd, band_e, burst_e;
    std::vector<float> bcx, bcy, bcz, bgx, bgy, bgz, btx, bty, btz;
    std::array<float, kNumSpecies> sp_gx{}, sp_gy{}, sp_gz{}, sp_tx{}, sp_ty{}, sp_tz{};

    struct ThreadScratch {
        std::vector<float> nx, ny, nz, nvx, nvy, nvz, valid, same, pair_fear;
    };
    std::vector<ThreadScratch> scratch;
    std::vector<int> cell_head, boid_next;

    // Camera & Species Centroids
    std::array<float, kNumSpecies> sp_cx{}, sp_cy{}, sp_cz{}, sp_vx{}, sp_vy{}, sp_vz{};
    int cam_focus_species = 0;
    int cam_shot_style = 0;
    float cam_shot_timer = 0.0f;
    float cam_x = 0.0f, cam_y = 35.0f, cam_z = 110.0f;
    float cam_tx = 0.0f, cam_ty = 0.0f, cam_tz = 0.0f;
    float cam_roll = 0.0f;
    float free_yaw = 0.0f, free_pitch = -0.2f;
    bool mouse_drag = false;
    double last_mx = 0.0, last_my = 0.0;

    // Worker pool
    std::vector<std::thread> workers;
    std::unique_ptr<std::barrier<>> bar_start, bar_done;
    std::atomic<bool> stop_workers{false};
    float step_dt = 0.016f;
    FastRng rng;

    void load_playlist(const char* argv0, const std::string& cli_track) {
        namespace fs = std::filesystem;
        playlist.clear();
        if (!cli_track.empty()) playlist.push_back({fs::path(cli_track).filename().string(), cli_track});
        std::error_code ec;
        std::vector<fs::path> dirs;
        fs::path bin_dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        if (!ec && !bin_dir.empty()) dirs.push_back(bin_dir / "assets");
        else if (argv0 && *argv0)    dirs.push_back(fs::weakly_canonical(argv0, ec).parent_path() / "assets");
#ifdef L01Q_BOIDS_SOURCE_ASSETS_DIR
        dirs.emplace_back(L01Q_BOIDS_SOURCE_ASSETS_DIR);
#endif
        for (const auto& dir : dirs) {
            if (!fs::is_directory(dir, ec) || ec) continue;
            std::vector<fs::path> found;
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                if (!e.is_regular_file(ec)) continue;
                const auto ext = e.path().extension().string();
                if (ext == ".mp3" || ext == ".wav" || ext == ".ogg" || ext == ".flac") found.push_back(e.path());
            }
            if (!found.empty()) {
                std::sort(found.begin(), found.end());
                for (const auto& p : found) playlist.push_back({p.filename().string(), p.string()});
                break;
            }
        }
        playlist.push_back({"Synth", ""});
        track_idx = 0;
        audio.start(playlist[0].path);
    }

    void set_track(int idx) {
        if (playlist.empty()) return;
        const int clamped = std::clamp(idx, 0, static_cast<int>(playlist.size()) - 1);
        if (clamped == track_idx) return;
        track_idx = clamped;
        audio.start(playlist[static_cast<std::size_t>(track_idx)].path);
    }

    void redistribute_species() {
        float total_w = 0.0f;
        int alive_cnt = 0;
        for (int s = 0; s < kNumSpecies; ++s) {
            if (sp_cfg[s].alive) { total_w += std::max(0.05f, sp_cfg[s].weight); ++alive_cnt; }
        }
        if (alive_cnt == 0) { sp_cfg[0].alive = true; sp_cfg[0].weight = 1.0f; total_w = 1.0f; alive_cnt = 1; }
        active_species = alive_cnt;

        std::array<float, kNumSpecies> cdf{};
        float acc = 0.0f;
        for (int s = 0; s < kNumSpecies; ++s) {
            const float share = sp_cfg[s].alive ? (std::max(0.05f, sp_cfg[s].weight) / total_w) : 0.0f;
            sp_share_pct[s] = static_cast<int>(std::lround(share * 100.0f));
            acc += share;
            cdf[s] = acc;
        }
        for (int i = 0; i < kMaxBoids; ++i) {
            const float u = static_cast<float>((i * 2654435761u) & 0xFFFFu) / 65536.0f;
            uint8_t chosen = 0;
            for (int s = 0; s < kNumSpecies; ++s) {
                if (sp_cfg[s].alive) { chosen = static_cast<uint8_t>(s); if (u <= cdf[s]) break; }
            }
            species[i] = chosen;
        }
        if (!sp_cfg[cam_focus_species].alive) {
            for (int s = 0; s < kNumSpecies; ++s) if (sp_cfg[s].alive) { cam_focus_species = s; break; }
        }
    }

    void log_configuration() {
        log_flash = 0.7f;
        std::ofstream ofs("/tmp/boids_presets.log", std::ios::app);
        char hdr[256];
        std::snprintf(hdr, sizeof(hdr),
            "=== [BOIDS_LOG t=%.1fs] boids=%d exec=%s track=%s ===",
            time_sec, active_boids, exec_mode_name(exec_mode),
            playlist.empty() ? "Synth" : playlist[static_cast<std::size_t>(track_idx)].label.c_str());
        std::cout << hdr << "\n";
        if (ofs) ofs << hdr << "\n";
        for (int s = 0; s < kNumSpecies; ++s) {
            const auto& c = sp_cfg[s];
            if (!c.alive) continue;
            char line[320];
            std::snprintf(line, sizeof(line),
                "  %-6s share=%2d%% traj=%-4s | sep=%.1f ali=%.1f coh=%.1f fear=%.2f bloom=%.0f spd=%.0f | audio: band=%d tgt=%-4s mode=%s amt=%.2f dec=%.1f",
                c.short_name, sp_share_pct[s], kTrajNames[c.trajectory],
                c.sep_w, c.ali_w, c.coh_w, c.fear_scale, c.bloom_w, c.max_spd,
                c.audio_band, kModTgtNames[c.mod_target], kModModeNames[c.mod_mode], c.mod_amt, c.mod_decay);
            std::cout << line << "\n";
            if (ofs) ofs << line << "\n";
        }
        std::cout << std::flush;
    }

    // Compact Shift-toggled UI layout (x in [-0.98, -0.34], y in [-0.62, 0.96])
    // Top bar [-0.965, -0.355]: [ALL] [LOG] + full-width [BOIDS 4k..128k] slider above species list!
    // Left column [-0.965, -0.775]: 10 species cards (checkbox + name + inline SHARE slider underneath!)
    // Right column [-0.755, -0.355]: 12 per-species sliders + 3 global sliders (TRACK, EXEC, CAM)
    static constexpr float kPanX0 = -0.98f, kPanX1 = -0.34f, kPanTop = 0.96f, kPanBot = -0.62f;
    static constexpr float kTopBoidX0 = -0.755f, kTopBoidX1 = -0.355f;
    static constexpr float kLeftX0 = -0.965f, kLeftX1 = -0.775f;
    static constexpr float kSpShareX0 = -0.958f, kSpShareX1 = -0.782f;
    static constexpr float kRightX0 = -0.755f, kRightX1 = -0.355f;
    static constexpr float kSldX0 = -0.615f, kSldX1 = -0.365f;
    static constexpr int kSpSliders = 12;
    static constexpr int kGlSliders = 3;

    float get_sp_slider_norm(int sp, int id) const noexcept {
        const auto& c = sp_cfg[sp];
        switch (id) {
            case 0:  return static_cast<float>(c.trajectory) / 4.0f;
            case 1:  return (c.sep_w - 5.0f) / 95.0f;
            case 2:  return (c.ali_w - 0.5f) / 5.5f;
            case 3:  return (c.coh_w - 1.0f) / 29.0f;
            case 4:  return c.fear_scale / 3.0f;
            case 5:  return c.bloom_w / 180.0f;
            case 6:  return (c.max_spd - 18.0f) / 62.0f;
            case 7:  return static_cast<float>(c.audio_band) / 7.0f;
            case 8:  return static_cast<float>(c.mod_target) / 5.0f;
            case 9:  return static_cast<float>(c.mod_mode);
            case 10: return c.mod_amt / 3.0f;
            case 11: return (c.mod_decay - 0.5f) / 7.5f;
            default: return 0.5f;
        }
    }

    void set_sp_slider_norm(int sp, int id, float u) {
        u = std::clamp(u, 0.0f, 1.0f);
        auto& c = sp_cfg[sp];
        switch (id) {
            case 0:  c.trajectory = std::clamp(static_cast<int>(std::lround(u * 4.0f)), 0, 4); break;
            case 1:  c.sep_w = 5.0f + u * 95.0f; break;
            case 2:  c.ali_w = 0.5f + u * 5.5f; break;
            case 3:  c.coh_w = 1.0f + u * 29.0f; break;
            case 4:  c.fear_scale = u * 3.0f; break;
            case 5:  c.bloom_w = u * 180.0f; break;
            case 6:  c.max_spd = 18.0f + u * 62.0f; break;
            case 7:  c.audio_band = std::clamp(static_cast<int>(std::lround(u * 7.0f)), 0, 7); break;
            case 8:  c.mod_target = std::clamp(static_cast<int>(std::lround(u * 5.0f)), 0, 5); break;
            case 9:  c.mod_mode   = (u >= 0.5f) ? 1 : 0; break;
            case 10: c.mod_amt    = u * 3.0f; break;
            case 11: c.mod_decay  = 0.5f + u * 7.5f; break;
            default: break;
        }
    }

    void format_sp_slider_val(int sp, int id, char* buf, std::size_t n) const {
        const auto& c = sp_cfg[sp];
        switch (id) {
            case 0:  std::snprintf(buf, n, "%s", kTrajNames[c.trajectory]); break;
            case 1:  std::snprintf(buf, n, "%d", static_cast<int>(std::lround(c.sep_w))); break;
            case 2:  std::snprintf(buf, n, "%.1f", c.ali_w); break;
            case 3:  std::snprintf(buf, n, "%.1f", c.coh_w); break;
            case 4:  std::snprintf(buf, n, "%.1f", c.fear_scale); break;
            case 5:  std::snprintf(buf, n, "%d", static_cast<int>(std::lround(c.bloom_w))); break;
            case 6:  std::snprintf(buf, n, "%d", static_cast<int>(std::lround(c.max_spd))); break;
            case 7:  std::snprintf(buf, n, "B%d", c.audio_band); break;
            case 8:  std::snprintf(buf, n, "%s", kModTgtNames[c.mod_target]); break;
            case 9:  std::snprintf(buf, n, "%s", kModModeNames[c.mod_mode]); break;
            case 10: std::snprintf(buf, n, "%.2f", c.mod_amt); break;
            case 11: std::snprintf(buf, n, "%.1f", c.mod_decay); break;
            default: buf[0] = '\0'; break;
        }
    }

    float get_gl_slider_norm(int id) const noexcept {
        switch (id) {
            case 0: return (playlist.size() > 1) ? static_cast<float>(track_idx) / static_cast<float>(playlist.size() - 1) : 0.0f;
            case 1: return static_cast<float>(static_cast<int>(exec_mode)) / 2.0f;
            case 2: return auto_cam ? 0.0f : 1.0f;
            default: return 0.0f;
        }
    }

    void set_gl_slider_norm(int id, float u) {
        u = std::clamp(u, 0.0f, 1.0f);
        switch (id) {
            case 0: if (!playlist.empty()) set_track(static_cast<int>(std::lround(u * (playlist.size() - 1)))); break;
            case 1: exec_mode = static_cast<ExecMode>(std::clamp(static_cast<int>(std::lround(u * 2.0f)), 0, 2)); break;
            case 2: auto_cam = (u < 0.5f); break;
            default: break;
        }
    }

    bool handle_hud_mouse(GLFWwindow* w, double mx, double my, int button) {
        if (!show_hud) return false;
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
        const float ny = static_cast<float>(1.0 - (my / std::max(wh, 1)) * 2.0);
        if (nx < kPanX0 || nx > kPanX1 || ny > kPanTop || ny < kPanBot) return false;

        // 1. Top bar (above species list): [ALL] [LOG] on left, [BOIDS 4k..128k] slider on right!
        if (ny > kPanTop - 0.088f) {
            if (nx < -0.87f) {
                for (auto& c : sp_cfg) { c.alive = true; c.weight = 0.5f; }
                redistribute_species();
            } else if (nx < -0.77f) {
                log_configuration();
            } else if (nx >= kTopBoidX0 - 0.01f && nx <= kTopBoidX1 + 0.01f) {
                const float u = std::clamp((nx - kTopBoidX0) / (kTopBoidX1 - kTopBoidX0), 0.0f, 1.0f);
                active_boids = ((4096 + static_cast<int>(u * (kMaxBoids - 4096))) + 7) & ~7;
                dragging_id = 200;
            }
            return true;
        }

        // 2. Left column: 10 species cards (top half = checkbox + select, bottom half = inline SHARE slider!)
        if (nx <= kLeftX1 + 0.01f) {
            const float sp_top = kPanTop - 0.10f;
            const float row_h  = 0.142f;
            const int row = static_cast<int>((sp_top - ny) / row_h);
            if (row >= 0 && row < kNumSpecies) {
                selected_sp = row;
                const float y1 = sp_top - static_cast<float>(row) * row_h;
                const float y_mid = y1 - row_h * 0.52f;
                if (button == GLFW_MOUSE_BUTTON_RIGHT) {
                    int cnt = 0; for (const auto& c : sp_cfg) if (c.alive) ++cnt;
                    if (cnt == 1 && sp_cfg[row].alive) { for (auto& c : sp_cfg) c.alive = true; }
                    else { for (auto& c : sp_cfg) c.alive = false; sp_cfg[row].alive = true; }
                    redistribute_species();
                } else if (ny < y_mid) {
                    // Drag inline SHARE slider under the species name!
                    const float u = std::clamp((nx - kSpShareX0) / (kSpShareX1 - kSpShareX0), 0.05f, 1.0f);
                    sp_cfg[row].alive = true;
                    sp_cfg[row].weight = u;
                    dragging_id = 300 + row;
                    redistribute_species();
                } else if (nx < -0.925f) {
                    sp_cfg[row].alive = !sp_cfg[row].alive;
                    redistribute_species();
                }
            }
            return true;
        }

        // 3. Right column: 12 per-species sliders + 3 global sliders (TRACK, EXEC, CAM)
        const float s_top = kPanTop - 0.145f;
        const float s_rh  = 0.080f;
        const int sid = static_cast<int>((s_top - ny) / s_rh);
        if (sid >= 0 && sid < kSpSliders && nx >= kSldX0 - 0.015f) {
            const float u = std::clamp((nx - kSldX0) / (kSldX1 - kSldX0), 0.0f, 1.0f);
            set_sp_slider_norm(selected_sp, sid, u);
            dragging_id = sid;
            return true;
        }

        const float g_top = s_top - kSpSliders * s_rh - 0.045f;
        const int gid = static_cast<int>((g_top - ny) / s_rh);
        if (gid >= 0 && gid < kGlSliders && nx >= kSldX0 - 0.015f) {
            const float u = std::clamp((nx - kSldX0) / (kSldX1 - kSldX0), 0.0f, 1.0f);
            set_gl_slider_norm(gid, u);
            dragging_id = 100 + gid;
            return true;
        }
        return true;
    }

    void update_hud_drag(GLFWwindow* w, double mx) {
        if (dragging_id < 0) return;
        int ww = 1, wh = 1;
        glfwGetWindowSize(w, &ww, &wh);
        const float nx = static_cast<float>((mx / std::max(ww, 1)) * 2.0 - 1.0);
        if (dragging_id == 200) {
            const float u = std::clamp((nx - kTopBoidX0) / (kTopBoidX1 - kTopBoidX0), 0.0f, 1.0f);
            active_boids = ((4096 + static_cast<int>(u * (kMaxBoids - 4096))) + 7) & ~7;
        } else if (dragging_id >= 300 && dragging_id < 300 + kNumSpecies) {
            const int sp = dragging_id - 300;
            const float u = std::clamp((nx - kSpShareX0) / (kSpShareX1 - kSpShareX0), 0.05f, 1.0f);
            sp_cfg[sp].alive = true;
            sp_cfg[sp].weight = u;
            redistribute_species();
        } else {
            const float u = std::clamp((nx - kSldX0) / (kSldX1 - kSldX0), 0.0f, 1.0f);
            if (dragging_id < kSpSliders) set_sp_slider_norm(selected_sp, dragging_id, u);
            else if (dragging_id >= 100 && dragging_id < 100 + kGlSliders) set_gl_slider_norm(dragging_id - 100, u);
        }
    }

    void init_audio_bands() {
        constexpr float kFreqs[8] = {60.0f, 130.0f, 260.0f, 520.0f, 1050.0f, 2200.0f, 4500.0f, 9000.0f};
        for (int b = 0; b < 8; ++b) {
            const float w = 2.0f * std::numbers::pi_v<float> * kFreqs[b] / static_cast<float>(boids::AudioEngine::kSampleRate);
            band_coeff[b] = 2.0f * std::cos(w);
            band_norm[b]  = 2.0f / static_cast<float>(boids::AudioEngine::kWindowSize);
        }
    }

    void update_audio_and_species_mod(float dt) {
        audio.copy_window(audio_win.data());
        band_s1.fill(0.0f);
        band_s2.fill(0.0f);

        // 1. L01Q 8-wide AVX2 Goertzel DFT across all 8 frequency bands simultaneously
        for (int i = 0; i < boids::AudioEngine::kWindowSize; ++i) {
            l01q::run_soa<l01q::SimdF32>(
                boids::kAudioGoertzelStep, 8,
                l01q::soa_fields(l01q::soa_in<"coeff">(band_coeff.data()), l01q::soa_in<"s1">(band_s1.data()), l01q::soa_in<"s2">(band_s2.data())),
                l01q::soa_fields(l01q::soa_out<"s1">(band_s1.data()), l01q::soa_out<"s2">(band_s2.data())),
                audio_win[i]);
        }
        l01q::run_soa<l01q::SimdF32>(
            boids::kAudioGoertzelMag, 8,
            l01q::soa_fields(l01q::soa_in<"coeff">(band_coeff.data()), l01q::soa_in<"s1">(band_s1.data()),
                           l01q::soa_in<"s2">(band_s2.data()), l01q::soa_in<"norm">(band_norm.data())),
            l01q::soa_fields(l01q::soa_out<"mag">(band_raw.data())));

        const float rise = std::min(1.0f, dt * 18.0f);
        const float fall = std::min(1.0f, dt * 5.5f);
        const float avg_rate = std::min(1.0f, dt * 1.6f);
        for (int b = 0; b < 8; ++b) {
            const float gain = (b < 2) ? 2.8f : ((b < 5) ? 4.5f : 7.5f);
            const float v = std::clamp(band_raw[b] * gain, 0.0f, 1.5f);
            band_smooth[b] += (v - band_smooth[b]) * (v > band_smooth[b] ? rise : fall);
            band_avg[b]    += (band_smooth[b] - band_avg[b]) * avg_rate;
            const float diff = std::max(0.0f, band_smooth[b] - band_avg[b] * 1.12f);
            band_burst[b] = (diff > 0.05f) ? std::min(1.5f, diff * 4.8f) : 0.0f;
        }
        const float prev_bass = energy_bass;
        energy_bass = 0.5f * (band_smooth[0] + band_smooth[1]);
        energy_mid  = (band_smooth[2] + band_smooth[3] + band_smooth[4]) * (1.0f / 3.0f);
        energy_high = (band_smooth[5] + band_smooth[6] + band_smooth[7]) * (1.0f / 3.0f);
        if (energy_bass - prev_bass > 0.12f) beat_pulse = 1.0f;
        beat_pulse = std::max(0.0f, beat_pulse - dt * 3.4f);

        // 2. L01Q 8-wide AVX2 Per-Species Audio Modulation & Routing Kernel (ABS vs ADD+decay!)
        for (int s = 0; s < kNumSpecies; ++s) {
            const auto& c = sp_cfg[s];
            sp_band_in[s]  = band_smooth[c.audio_band];
            sp_burst_in[s] = band_burst[c.audio_band];
            sp_mode_f[s]   = static_cast<float>(c.mod_mode);
            sp_amt_f[s]    = c.mod_amt;
            sp_dec_f[s]    = c.mod_decay;
            sp_tgt_f[s]    = static_cast<float>(c.mod_target);
            sp_b_blom[s]   = c.bloom_w;
            sp_b_sep[s]    = c.sep_w;
            sp_b_coh[s]    = c.coh_w;
            sp_b_ali[s]    = c.ali_w;
            sp_b_spd[s]    = c.max_spd;
            sp_b_fear[s]   = c.fear_scale;
        }
        l01q::run_soa<l01q::SimdF32>(
            boids::kSpeciesAudioMod, kNumSpecies,
            l01q::soa_fields(
                l01q::soa_in<"band">(sp_band_in.data()), l01q::soa_in<"burst">(sp_burst_in.data()),
                l01q::soa_in<"env">(sp_env.data()), l01q::soa_in<"mode">(sp_mode_f.data()),
                l01q::soa_in<"amt">(sp_amt_f.data()), l01q::soa_in<"decay">(sp_dec_f.data()),
                l01q::soa_in<"tgt">(sp_tgt_f.data()),
                l01q::soa_in<"base_bloom">(sp_b_blom.data()), l01q::soa_in<"base_sep">(sp_b_sep.data()),
                l01q::soa_in<"base_coh">(sp_b_coh.data()), l01q::soa_in<"base_ali">(sp_b_ali.data()),
                l01q::soa_in<"base_spd">(sp_b_spd.data()), l01q::soa_in<"base_fear">(sp_b_fear.data())),
            l01q::soa_fields(
                l01q::soa_out<"env">(sp_env.data()), l01q::soa_out<"bloom">(sp_m_blom.data()),
                l01q::soa_out<"sep">(sp_m_sep.data()), l01q::soa_out<"coh">(sp_m_coh.data()),
                l01q::soa_out<"ali">(sp_m_ali.data()), l01q::soa_out<"spd">(sp_m_spd.data()),
                l01q::soa_out<"fear">(sp_m_fear.data())),
            dt);
    }

    int cell_of(float px, float py, float pz) const noexcept {
        const int gx = (static_cast<int>(std::floor(px / kCellSize)) + kGridX / 2) & (kGridX - 1);
        const int gy = (static_cast<int>(std::floor(py / kCellSize)) + kGridY / 2) & (kGridY - 1);
        const int gz = (static_cast<int>(std::floor(pz / kCellSize)) + kGridZ / 2) & (kGridZ - 1);
        return (gy * kGridZ + gz) * kGridX + gx;
    }

    void init_boids() {
        x.resize(kMaxBoids); y.resize(kMaxBoids); z.resize(kMaxBoids);
        vx.resize(kMaxBoids); vy.resize(kMaxBoids); vz.resize(kMaxBoids);
        fx.assign(kMaxBoids, 0); fy.assign(kMaxBoids, 0); fz.assign(kMaxBoids, 0);
        species.resize(kMaxBoids);
        sep_r.resize(kMaxBoids); vis_r.resize(kMaxBoids);
        sep_w.resize(kMaxBoids); ali_w.resize(kMaxBoids);
        coh_w.resize(kMaxBoids); vortex_w.resize(kMaxBoids);
        pulse_w.resize(kMaxBoids); guide_w.resize(kMaxBoids);
        max_spd.resize(kMaxBoids); band_e.resize(kMaxBoids); burst_e.resize(kMaxBoids);
        bcx.resize(kMaxBoids); bcy.resize(kMaxBoids); bcz.resize(kMaxBoids);
        bgx.resize(kMaxBoids); bgy.resize(kMaxBoids); bgz.resize(kMaxBoids);
        btx.resize(kMaxBoids); bty.resize(kMaxBoids); btz.resize(kMaxBoids);
        cell_head.assign(kGridCells, -1);
        boid_next.assign(kMaxBoids, -1);

        for (int i = 0; i < kMaxBoids; ++i) {
            const uint8_t sp = static_cast<uint8_t>(i % kNumSpecies);
            species[i] = sp;
            const float ang = static_cast<float>(sp) * (6.2831853f / kNumSpecies) + rng.range(-0.45f, 0.45f);
            const float rad = rng.range(14.0f, 68.0f);
            x[i] = std::cos(ang) * rad;
            y[i] = rng.range(-25.0f, 25.0f);
            z[i] = std::sin(ang) * rad;
            vx[i] = -std::sin(ang) * sp_cfg[sp].max_spd * 0.6f + rng.range(-6.0f, 6.0f);
            vy[i] = rng.range(-5.0f, 5.0f);
            vz[i] =  std::cos(ang) * sp_cfg[sp].max_spd * 0.6f + rng.range(-6.0f, 6.0f);
        }
        redistribute_species();

        num_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        scratch.resize(static_cast<std::size_t>(num_threads));
        const int chunk_cap = (kMaxBoids / num_threads) + 64;
        for (auto& sc : scratch) {
            sc.nx.resize(chunk_cap); sc.ny.resize(chunk_cap); sc.nz.resize(chunk_cap);
            sc.nvx.resize(chunk_cap); sc.nvy.resize(chunk_cap); sc.nvz.resize(chunk_cap);
            sc.valid.resize(chunk_cap); sc.same.resize(chunk_cap); sc.pair_fear.resize(chunk_cap);
        }
        bar_start = std::make_unique<std::barrier<>>(num_threads);
        bar_done  = std::make_unique<std::barrier<>>(num_threads);
        for (int t = 1; t < num_threads; ++t) {
            workers.emplace_back([this, t]() {
                while (true) {
                    bar_start->arrive_and_wait();
                    if (stop_workers.load(std::memory_order_acquire)) break;
                    simulate_slice(t);
                    bar_done->arrive_and_wait();
                }
            });
        }
    }

    void shutdown_workers() {
        stop_workers.store(true, std::memory_order_release);
        if (bar_start) bar_start->arrive_and_wait();
        for (auto& w : workers) if (w.joinable()) w.join();
        workers.clear();
    }

    void update_per_species_trajectories(float dt) {
        const float t = time_sec;
        const float smooth = 1.0f - std::exp(-dt * 2.4f);
        for (int s = 0; s < kNumSpecies; ++s) {
            const int pat = sp_cfg[s].trajectory;
            const float ph = static_cast<float>(s) * (6.2831853f / kNumSpecies);
            const float dir = (s & 1) ? -1.0f : 1.0f;
            float gx = 0, gy = 0, gz = 0, ax = 0, ay = 1, az = 0;
            if (pat == 0) {
                const float u = t * (0.48f + 0.04f * (s % 3)) * dir + ph;
                gx = std::sin(u) * 58.0f; gy = std::sin(u * 2.0f + ph * 0.5f) * 32.0f; gz = std::cos(u * 1.5f + ph) * 54.0f;
                ax = std::cos(ph) * 0.45f; ay = 0.85f; az = std::sin(ph) * 0.45f;
            } else if (pat == 1) {
                const float u = t * 0.72f + ph;
                const float strand = (s & 1) ? 3.14159265f : 0.0f;
                const float rad = 28.0f + (s % 3) * 10.0f;
                gx = std::cos(u + strand) * rad; gy = std::sin(t * 0.42f + ph) * 46.0f; gz = std::sin(u + strand) * rad;
                ax = 0.0f; ay = dir; az = 0.0f;
            } else if (pat == 2) {
                const float u = t * 0.52f * dir + ph, v = t * 1.25f + ph * 2.0f;
                gx = (48.0f + 22.0f * std::cos(v)) * std::cos(u); gy = 22.0f * std::sin(v); gz = (48.0f + 22.0f * std::cos(v)) * std::sin(u);
                ax = -std::sin(u); ay = 0.25f; az = std::cos(u);
            } else if (pat == 3) {
                const float u = t * 0.62f + ph;
                const float lobe = (std::sin(u * 0.5f) >= 0.0f) ? 1.0f : -1.0f;
                gx = lobe * 42.0f + std::cos(u * 1.8f) * 24.0f; gy = std::sin(u * 1.8f) * 28.0f; gz = std::sin(u) * 42.0f;
                ax = 0.35f * lobe; ay = 0.75f; az = 0.55f * dir;
            } else {
                const float u = t * 0.38f + ph;
                const float el = ((s % 5) - 2) * 16.0f, rad = 42.0f + (s % 2) * 20.0f;
                gx = std::cos(u) * rad; gy = el + std::sin(t * 0.8f + ph) * 12.0f; gz = std::sin(u) * rad;
                ax = std::sin(u); ay = 0.6f * dir; az = std::cos(u);
            }
            const float al = std::sqrt(ax * ax + ay * ay + az * az + 1e-4f);
            sp_gx[s] += (gx - sp_gx[s]) * smooth; sp_gy[s] += (gy - sp_gy[s]) * smooth; sp_gz[s] += (gz - sp_gz[s]) * smooth;
            sp_tx[s] += (ax / al - sp_tx[s]) * smooth; sp_ty[s] += (ay / al - sp_ty[s]) * smooth; sp_tz[s] += (az / al - sp_tz[s]) * smooth;
        }
    }

    void build_grid_and_params() {
        std::fill(cell_head.begin(), cell_head.end(), -1);
        for (int i = 0; i < active_boids; ++i) {
            const int c = cell_of(x[i], y[i], z[i]);
            boid_next[i] = cell_head[c];
            cell_head[c] = i;

            const int sp = species[i];
            const auto& d = sp_cfg[sp];
            sep_r[i]   = d.sep_r * (1.0f + sp_env[sp] * 0.35f);
            vis_r[i]   = d.vis_r;
            sep_w[i]   = sp_m_sep[sp];
            ali_w[i]   = sp_m_ali[sp];
            coh_w[i]   = sp_m_coh[sp];
            vortex_w[i]= d.vortex_w;
            pulse_w[i] = sp_m_blom[sp];
            guide_w[i] = 28.0f;
            max_spd[i] = sp_m_spd[sp];
            band_e[i]  = band_smooth[d.audio_band];
            burst_e[i] = sp_env[sp];
            bcx[i] = sp_cx[sp]; bcy[i] = sp_cy[sp]; bcz[i] = sp_cz[sp];
            bgx[i] = sp_gx[sp]; bgy[i] = sp_gy[sp]; bgz[i] = sp_gz[sp];
            btx[i] = sp_tx[sp]; bty[i] = sp_ty[sp]; btz[i] = sp_tz[sp];
        }
    }

    void simulate_slice(int tid) {
        const int workers_used = (exec_mode == ExecMode::L0MultiCore) ? num_threads : 1;
        if (tid >= workers_used) return;
        const int chunk = ((active_boids / workers_used) + 7) & ~7;
        const int begin = tid * chunk;
        const int end   = std::min(active_boids, (tid == workers_used - 1) ? active_boids : (begin + chunk));
        const int count = end - begin;
        if (count <= 0) return;

        std::fill_n(fx.data() + begin, count, 0.0f);
        std::fill_n(fy.data() + begin, count, 0.0f);
        std::fill_n(fz.data() + begin, count, 0.0f);

        auto& sc = scratch[static_cast<std::size_t>(tid)];
        constexpr int kOffX[8] = {0, 0,  1, -1,  0,  0,  0,  0};
        constexpr int kOffY[8] = {0, 0,  0,  0,  1, -1,  0,  0};
        constexpr int kOffZ[8] = {0, 0,  0,  0,  0,  0,  1, -1};

        for (int k = 0; k < kNeighbors; ++k) {
            for (int i = begin; i < end; ++i) {
                const int li = i - begin;
                const int gx = (static_cast<int>(std::floor(x[i] / kCellSize)) + kGridX / 2 + kOffX[k]) & (kGridX - 1);
                const int gy = (static_cast<int>(std::floor(y[i] / kCellSize)) + kGridY / 2 + kOffY[k]) & (kGridY - 1);
                const int gz = (static_cast<int>(std::floor(z[i] / kCellSize)) + kGridZ / 2 + kOffZ[k]) & (kGridZ - 1);
                int cur = cell_head[(gy * kGridZ + gz) * kGridX + gx];
                int skip = (k == 1) ? 1 : 0;
                while (cur >= 0 && (cur == i || skip-- > 0)) cur = boid_next[cur];
                if (cur >= 0 && cur != i) {
                    sc.nx[li] = x[cur]; sc.ny[li] = y[cur]; sc.nz[li] = z[cur];
                    sc.nvx[li] = vx[cur]; sc.nvy[li] = vy[cur]; sc.nvz[li] = vz[cur];
                    sc.valid[li] = 1.0f;
                    sc.same[li]  = (species[cur] == species[i]) ? 1.0f : 0.0f;
                    sc.pair_fear[li] = base_species_fear(species[i], species[cur]) * sp_m_fear[species[i]];
                } else {
                    sc.nx[li] = x[i]; sc.ny[li] = y[i]; sc.nz[li] = z[i];
                    sc.nvx[li] = vx[i]; sc.nvy[li] = vy[i]; sc.nvz[li] = vz[i];
                    sc.valid[li] = 0.0f; sc.same[li] = 0.0f; sc.pair_fear[li] = 0.0f;
                }
            }

            if (exec_mode != ExecMode::ScalarSingleCore) {
                l01q::run_soa<l01q::SimdF32>(
                    boids::kBoidNeighborAccum, count,
                    l01q::soa_fields(
                        l01q::soa_in<"x">(x.data() + begin), l01q::soa_in<"y">(y.data() + begin), l01q::soa_in<"z">(z.data() + begin),
                        l01q::soa_in<"vx">(vx.data() + begin), l01q::soa_in<"vy">(vy.data() + begin), l01q::soa_in<"vz">(vz.data() + begin),
                        l01q::soa_in<"nx">(sc.nx.data()), l01q::soa_in<"ny">(sc.ny.data()), l01q::soa_in<"nz">(sc.nz.data()),
                        l01q::soa_in<"nvx">(sc.nvx.data()), l01q::soa_in<"nvy">(sc.nvy.data()), l01q::soa_in<"nvz">(sc.nvz.data()),
                        l01q::soa_in<"valid">(sc.valid.data()), l01q::soa_in<"same">(sc.same.data()),
                        l01q::soa_in<"sep_r">(sep_r.data() + begin), l01q::soa_in<"vis_r">(vis_r.data() + begin),
                        l01q::soa_in<"sep_w">(sep_w.data() + begin), l01q::soa_in<"ali_w">(ali_w.data() + begin),
                        l01q::soa_in<"coh_w">(coh_w.data() + begin), l01q::soa_in<"pair_fear">(sc.pair_fear.data()),
                        l01q::soa_in<"fx">(fx.data() + begin), l01q::soa_in<"fy">(fy.data() + begin), l01q::soa_in<"fz">(fz.data() + begin)),
                    l01q::soa_fields(
                        l01q::soa_out<"fx">(fx.data() + begin), l01q::soa_out<"fy">(fy.data() + begin), l01q::soa_out<"fz">(fz.data() + begin)));
            } else {
                boids::boid_neighbor_scalar(
                    0, count,
                    x.data() + begin, y.data() + begin, z.data() + begin,
                    vx.data() + begin, vy.data() + begin, vz.data() + begin,
                    sc.nx.data(), sc.ny.data(), sc.nz.data(),
                    sc.nvx.data(), sc.nvy.data(), sc.nvz.data(),
                    sc.valid.data(), sc.same.data(),
                    sep_r.data() + begin, vis_r.data() + begin,
                    sep_w.data() + begin, ali_w.data() + begin, coh_w.data() + begin, sc.pair_fear.data(),
                    fx.data() + begin, fy.data() + begin, fz.data() + begin);
            }
        }

        if (exec_mode != ExecMode::ScalarSingleCore) {
            l01q::run_soa<l01q::SimdF32>(
                boids::kBoidIntegrateBank, count,
                l01q::soa_fields(
                    l01q::soa_in<"x">(x.data() + begin), l01q::soa_in<"y">(y.data() + begin), l01q::soa_in<"z">(z.data() + begin),
                    l01q::soa_in<"vx">(vx.data() + begin), l01q::soa_in<"vy">(vy.data() + begin), l01q::soa_in<"vz">(vz.data() + begin),
                    l01q::soa_in<"fx">(fx.data() + begin), l01q::soa_in<"fy">(fy.data() + begin), l01q::soa_in<"fz">(fz.data() + begin),
                    l01q::soa_in<"vortex_w">(vortex_w.data() + begin), l01q::soa_in<"pulse_w">(pulse_w.data() + begin),
                    l01q::soa_in<"guide_w">(guide_w.data() + begin), l01q::soa_in<"max_spd">(max_spd.data() + begin),
                    l01q::soa_in<"band_e">(band_e.data() + begin), l01q::soa_in<"burst_e">(burst_e.data() + begin),
                    l01q::soa_in<"cx">(bcx.data() + begin), l01q::soa_in<"cy">(bcy.data() + begin), l01q::soa_in<"cz">(bcz.data() + begin),
                    l01q::soa_in<"gx">(bgx.data() + begin), l01q::soa_in<"gy">(bgy.data() + begin), l01q::soa_in<"gz">(bgz.data() + begin),
                    l01q::soa_in<"tx">(btx.data() + begin), l01q::soa_in<"ty">(bty.data() + begin), l01q::soa_in<"tz">(btz.data() + begin)),
                l01q::soa_fields(
                    l01q::soa_out<"x">(x.data() + begin), l01q::soa_out<"y">(y.data() + begin), l01q::soa_out<"z">(z.data() + begin),
                    l01q::soa_out<"vx">(vx.data() + begin), l01q::soa_out<"vy">(vy.data() + begin), l01q::soa_out<"vz">(vz.data() + begin)),
                step_dt, time_sec, 1.0f, energy_mid, beat_pulse);
        } else {
            boids::boid_integrate_scalar(
                begin, end,
                x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(),
                fx.data(), fy.data(), fz.data(),
                vortex_w.data(), pulse_w.data(), guide_w.data(), max_spd.data(),
                band_e.data(), burst_e.data(),
                bcx.data(), bcy.data(), bcz.data(),
                bgx.data(), bgy.data(), bgz.data(),
                btx.data(), bty.data(), btz.data(),
                step_dt, time_sec, 1.0f, energy_mid, beat_pulse);
        }
    }

    void update_auto_camera(float dt) {
        std::array<int, kNumSpecies> cnt{};
        sp_cx.fill(0); sp_cy.fill(0); sp_cz.fill(0);
        sp_vx.fill(0); sp_vy.fill(0); sp_vz.fill(0);
        for (int i = 0; i < active_boids; i += 4) {
            const int s = species[i];
            sp_cx[s] += x[i]; sp_cy[s] += y[i]; sp_cz[s] += z[i];
            sp_vx[s] += vx[i]; sp_vy[s] += vy[i]; sp_vz[s] += vz[i];
            ++cnt[s];
        }
        int best_s = cam_focus_species;
        float best_score = -1.0f;
        for (int s = 0; s < kNumSpecies; ++s) {
            if (!sp_cfg[s].alive || cnt[s] == 0) continue;
            const float inv = 1.0f / static_cast<float>(cnt[s]);
            sp_cx[s] *= inv; sp_cy[s] *= inv; sp_cz[s] *= inv;
            sp_vx[s] *= inv; sp_vy[s] *= inv; sp_vz[s] *= inv;
            const float sc = sp_env[s] * 2.4f + band_smooth[sp_cfg[s].audio_band];
            if (sc > best_score) { best_score = sc; best_s = s; }
        }

        cam_shot_timer += dt;
        if (cam_shot_timer > 18.0f || (cam_shot_timer > 12.0f && beat_pulse > 0.85f)) {
            cam_shot_timer = 0.0f;
            cam_focus_species = best_s;
            cam_shot_style = (cam_shot_style + 1) % 3;
        }
        const int s = cam_focus_species;
        float des_x = 0, des_y = 25, des_z = 95, des_tx = sp_cx[s], des_ty = sp_cy[s], des_tz = sp_cz[s], des_roll = 0;
        if (cam_shot_style == 0) {
            const float vl = std::sqrt(sp_vx[s]*sp_vx[s] + sp_vy[s]*sp_vy[s] + sp_vz[s]*sp_vz[s] + 1e-4f);
            des_x = sp_cx[s] - (sp_vx[s] / vl) * 34.0f + std::sin(time_sec * 0.6f) * 10.0f;
            des_y = sp_cy[s] - (sp_vy[s] / vl) * 18.0f + 9.0f;
            des_z = sp_cz[s] - (sp_vz[s] / vl) * 34.0f + std::cos(time_sec * 0.6f) * 10.0f;
            des_tx = sp_cx[s] + (sp_vx[s] / vl) * 18.0f;
            des_ty = sp_cy[s] + (sp_vy[s] / vl) * 10.0f;
            des_tz = sp_cz[s] + (sp_vz[s] / vl) * 18.0f;
            des_roll = std::sin(time_sec * 0.8f) * 0.18f;
        } else if (cam_shot_style == 1) {
            const float ang = time_sec * 0.35f, rad = 56.0f - energy_bass * 10.0f;
            des_x = sp_cx[s] + std::cos(ang) * rad;
            des_y = sp_cy[s] + 18.0f + std::sin(time_sec * 0.4f) * 12.0f;
            des_z = sp_cz[s] + std::sin(ang) * rad;
            des_roll = 0.10f * std::cos(ang);
        } else {
            const float ang = time_sec * 0.18f;
            des_x = std::cos(ang) * 128.0f; des_y = 38.0f + std::sin(time_sec * 0.3f) * 20.0f; des_z = std::sin(ang) * 128.0f;
            des_tx = 0; des_ty = 4; des_tz = 0;
        }
        const float b = 1.0f - std::exp(-dt * 2.0f);
        cam_x += (des_x - cam_x) * b; cam_y += (des_y - cam_y) * b; cam_z += (des_z - cam_z) * b;
        cam_tx += (des_tx - cam_tx) * b; cam_ty += (des_ty - cam_ty) * b; cam_tz += (des_tz - cam_tz) * b;
        cam_roll += (des_roll - cam_roll) * b;
    }

    void draw_ui() {
        if (!show_hud) return;
        draw_rect(kPanX0, kPanX1, kPanBot, kPanTop, 0.04f, 0.05f, 0.09f, 0.86f);

        // 1. Top bar above species list: [ALL] [LOG] + [BOIDS 4k..128k] slider
        draw_rect(-0.965f, -0.875f, kPanTop - 0.072f, kPanTop - 0.014f, 0.16f, 0.22f, 0.30f);
        draw_rect(-0.865f, -0.775f, kPanTop - 0.072f, kPanTop - 0.014f, 0.16f, 0.22f + log_flash * 0.55f, 0.30f);
        glColor4f(0.92f, 0.96f, 1.0f, 0.95f);
        draw_hud_text(-0.946f, kPanTop - 0.028f, 0.013f, 0.028f, "ALL");
        draw_hud_text(-0.846f, kPanTop - 0.028f, 0.013f, 0.028f, "LOG");

        const float bu = static_cast<float>(active_boids - 4096) / static_cast<float>(kMaxBoids - 4096);
        const float bfx = kTopBoidX0 + (kTopBoidX1 - kTopBoidX0) * bu;
        draw_rect(kTopBoidX0, kTopBoidX1, kPanTop - 0.072f, kPanTop - 0.014f, 0.13f, 0.15f, 0.21f);
        draw_rect(kTopBoidX0, bfx,        kPanTop - 0.072f, kPanTop - 0.014f, 0.85f, 0.62f, 0.22f, 0.90f);
        draw_rect(bfx - 0.003f, bfx + 0.003f, kPanTop - 0.076f, kPanTop - 0.010f, 1.0f, 1.0f, 1.0f, 0.95f);
        char bbuf[32]; std::snprintf(bbuf, sizeof(bbuf), "BOIDS %d", active_boids);
        glColor4f(1.0f, 1.0f, 1.0f, 0.96f);
        draw_hud_text(kTopBoidX0 + 0.012f, kPanTop - 0.028f, 0.012f, 0.026f, bbuf);

        // 2. Left column: 10 species cards (checkbox + name on top, inline SHARE slider underneath!)
        const float sp_top = kPanTop - 0.10f;
        const float row_h  = 0.142f;
        for (int s = 0; s < kNumSpecies; ++s) {
            const auto& c = sp_cfg[s];
            const float y1 = sp_top - static_cast<float>(s) * row_h;
            const float y0 = y1 - row_h + 0.012f;
            const float y_name = y1 - 0.032f;
            const float y_sld  = y0 + 0.026f;

            if (s == selected_sp) draw_rect(kLeftX0, kLeftX1, y0, y1, 0.17f, 0.23f, 0.33f, 0.95f);
            else                  draw_rect(kLeftX0, kLeftX1, y0, y1, 0.09f, 0.11f, 0.15f, 0.80f);

            // Checkbox
            if (c.alive) draw_rect(-0.958f, -0.930f, y_name - 0.022f, y_name + 0.018f, c.r, c.g, c.b, 0.95f);
            else         draw_rect(-0.958f, -0.930f, y_name - 0.022f, y_name + 0.018f, 0.22f, 0.24f, 0.28f, 0.70f);

            glColor4f(c.alive ? 0.95f : 0.42f, c.alive ? 0.96f : 0.44f, c.alive ? 1.0f : 0.50f, 0.95f);
            draw_hud_text(-0.920f, y_name + 0.014f, 0.0115f, 0.025f, c.short_name);

            // Inline relative SHARE slider right under the species name!
            draw_rect(kSpShareX0, kSpShareX1, y_sld - 0.016f, y_sld + 0.016f, 0.13f, 0.15f, 0.20f);
            if (c.alive) {
                const float su = (c.weight - 0.05f) / 0.95f;
                const float sfx = kSpShareX0 + (kSpShareX1 - kSpShareX0) * su;
                draw_rect(kSpShareX0, sfx, y_sld - 0.016f, y_sld + 0.016f, c.r * 0.88f, c.g * 0.88f, c.b * 0.88f, 0.90f);
                draw_rect(sfx - 0.0025f, sfx + 0.0025f, y_sld - 0.020f, y_sld + 0.020f, 1.0f, 1.0f, 1.0f, 0.95f);
                char sb[16]; std::snprintf(sb, sizeof(sb), "%s %d%%", kTrajNames[c.trajectory], sp_share_pct[s]);
                glColor4f(0.98f, 0.98f, 1.0f, 0.95f);
                draw_hud_text(kSpShareX0 + 0.006f, y_sld + 0.010f, 0.009f, 0.019f, sb);
            }
        }

        // 3. Right column: Selected species header + 12 per-species sliders
        const auto& sc = sp_cfg[selected_sp];
        glColor4f(sc.r, sc.g, sc.b, 0.98f);
        draw_hud_text(kRightX0, kPanTop - 0.098f, 0.014f, 0.030f, sc.short_name);

        static constexpr const char* kSpLabels[kSpSliders] = {
            "TRAJ", "SEP", "ALI", "COH", "FEAR", "BLOM", "SPD",
            "BAND", "MTGT", "MODE", "MAMT", "MDEC"
        };
        const float s_top = kPanTop - 0.145f;
        const float s_rh  = 0.080f;
        for (int id = 0; id < kSpSliders; ++id) {
            const float ym = s_top - (static_cast<float>(id) + 0.5f) * s_rh;
            glColor4f(id >= 7 ? 0.65f : 0.85f, id >= 7 ? 0.95f : 0.90f, 1.0f, 0.95f);
            draw_hud_text(kRightX0, ym + 0.014f, 0.0115f, 0.024f, kSpLabels[id]);

            draw_rect(kSldX0, kSldX1, ym - 0.018f, ym + 0.018f, 0.13f, 0.15f, 0.21f);
            const float u = get_sp_slider_norm(selected_sp, id);
            const float fx = kSldX0 + (kSldX1 - kSldX0) * u;
            if (id >= 7) draw_rect(kSldX0, fx, ym - 0.018f, ym + 0.018f, 0.20f, 0.72f, 0.85f, 0.88f);
            else         draw_rect(kSldX0, fx, ym - 0.018f, ym + 0.018f, sc.r * 0.85f, sc.g * 0.85f, sc.b * 0.85f, 0.88f);
            draw_rect(fx - 0.003f, fx + 0.003f, ym - 0.022f, ym + 0.022f, 1.0f, 1.0f, 1.0f, 0.95f);

            char vb[16]; format_sp_slider_val(selected_sp, id, vb, sizeof(vb));
            glColor4f(0.98f, 0.98f, 1.0f, 0.95f);
            draw_hud_text(kSldX0 + 0.008f, ym + 0.011f, 0.010f, 0.021f, vb);
        }

        // 4. Bottom 3 global sliders: TRACK, EXEC, CAM
        static constexpr const char* kGlLabels[kGlSliders] = {"TRACK", "EXEC", "CAM"};
        const float g_top = s_top - kSpSliders * s_rh - 0.045f;
        for (int id = 0; id < kGlSliders; ++id) {
            const float ym = g_top - (static_cast<float>(id) + 0.5f) * s_rh;
            glColor4f(1.0f, 0.86f, 0.50f, 0.95f);
            draw_hud_text(kRightX0, ym + 0.014f, 0.0115f, 0.024f, kGlLabels[id]);

            draw_rect(kSldX0, kSldX1, ym - 0.018f, ym + 0.018f, 0.13f, 0.15f, 0.21f);
            const float u = get_gl_slider_norm(id);
            const float fx = kSldX0 + (kSldX1 - kSldX0) * u;
            draw_rect(kSldX0, fx, ym - 0.018f, ym + 0.018f, 0.85f, 0.62f, 0.22f, 0.88f);
            draw_rect(fx - 0.003f, fx + 0.003f, ym - 0.022f, ym + 0.022f, 1.0f, 1.0f, 1.0f, 0.95f);

            char vb[24];
            if (id == 0)      std::snprintf(vb, sizeof(vb), "T%d/%d", track_idx + 1, static_cast<int>(playlist.size()));
            else if (id == 1) std::snprintf(vb, sizeof(vb), "%s", exec_mode_name(exec_mode));
            else              std::snprintf(vb, sizeof(vb), "%s", auto_cam ? "AUTO" : "FREE");
            glColor4f(0.98f, 0.98f, 1.0f, 0.95f);
            draw_hud_text(kSldX0 + 0.008f, ym + 0.011f, 0.010f, 0.021f, vb);
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1360, 820, "L01Q 3D Boids Symphony", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(0);

    BoidsApp app;
    app.init_audio_bands();
    app.init_boids();
    app.load_playlist(argc > 0 ? argv[0] : nullptr, (argc >= 2) ? argv[1] : "");
    glfwSetWindowUserPointer(win, &app);

    // Clean minimal keyboard: ONLY Shift (toggle compact slider UI) and Esc/Q (quit)
    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* a = static_cast<BoidsApp*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS) return;
        if (key == GLFW_KEY_ESCAPE || key == GLFW_KEY_Q) {
            glfwSetWindowShouldClose(w, GLFW_TRUE);
        } else if (key == GLFW_KEY_LEFT_SHIFT || key == GLFW_KEY_RIGHT_SHIFT) {
            a->show_hud = !a->show_hud;
            if (!a->show_hud) a->dragging_id = -1;
        }
    });

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int) {
        auto* a = static_cast<BoidsApp*>(glfwGetWindowUserPointer(w));
        double mx = 0.0, my = 0.0;
        glfwGetCursorPos(w, &mx, &my);
        if (action == GLFW_RELEASE) {
            a->dragging_id = -1;
            a->mouse_drag = false;
            return;
        }
        if (a->handle_hud_mouse(w, mx, my, button)) return;
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            a->mouse_drag = true;
            a->last_mx = mx; a->last_my = my;
        }
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double mx, double my) {
        auto* a = static_cast<BoidsApp*>(glfwGetWindowUserPointer(w));
        if (a->dragging_id >= 0) {
            a->update_hud_drag(w, mx);
            return;
        }
        if (!a->auto_cam && a->mouse_drag) {
            a->free_yaw   -= static_cast<float>(mx - a->last_mx) * 0.005f;
            a->free_pitch  = std::clamp(a->free_pitch - static_cast<float>(my - a->last_my) * 0.004f, -1.3f, 1.3f);
            a->last_mx = mx; a->last_my = my;
        }
    });

    std::cout << "=== L01Q 3D Boids Symphony (Per-Species L01Q Audio Modulation & Trajectories) ===\n"
              << "  Press SHIFT to open/close the compact mouse slider UI (ESC/Q to quit)\n";

    glEnable(GL_DEPTH_TEST);

    double prev_t = glfwGetTime();
    double fps_accum = 0.0;
    int fps_frames = 0;
    double display_fps = 0.0;
    double smooth_sim_ms = 0.0;
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.04));
        prev_t = now;
        app.time_sec += dt;
        app.step_dt = dt;
        app.log_flash = std::max(0.0f, app.log_flash - dt);

        // 1. L01Q 8-band Goertzel DSP + L01Q Per-Species Audio Modulator (ABS vs ADD+decay)
        app.update_audio_and_species_mod(dt);
        app.update_per_species_trajectories(dt);

        // 2. Multi-Core L01Q 3D Boids Simulation
        const double sim_t0 = glfwGetTime();
        app.build_grid_and_params();
        if (app.exec_mode == ExecMode::L0MultiCore && app.num_threads > 1) {
            app.bar_start->arrive_and_wait();
            app.simulate_slice(0);
            app.bar_done->arrive_and_wait();
        } else {
            app.simulate_slice(0);
        }
        const double sim_ms = (glfwGetTime() - sim_t0) * 1000.0;
        smooth_sim_ms = (smooth_sim_ms == 0.0) ? sim_ms : (0.90 * smooth_sim_ms + 0.10 * sim_ms);

        // 3. Camera
        if (app.auto_cam) {
            app.update_auto_camera(dt);
        } else {
            const float fx = std::sin(app.free_yaw) * std::cos(app.free_pitch);
            const float fy = std::sin(app.free_pitch);
            const float fz = std::cos(app.free_yaw) * std::cos(app.free_pitch);
            const float rx = -std::cos(app.free_yaw), rz = std::sin(app.free_yaw);
            const float spd = 65.0f * dt;
            if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) { app.cam_x += fx * spd; app.cam_y += fy * spd; app.cam_z += fz * spd; }
            if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) { app.cam_x -= fx * spd; app.cam_y -= fy * spd; app.cam_z -= fz * spd; }
            if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) { app.cam_x += rx * spd; app.cam_z += rz * spd; }
            if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) { app.cam_x -= rx * spd; app.cam_z -= rz * spd; }
            if (glfwGetKey(win, GLFW_KEY_SPACE) == GLFW_PRESS) app.cam_y += spd;
            if (glfwGetKey(win, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS) app.cam_y -= spd;
            app.cam_tx = app.cam_x + fx * 30.0f; app.cam_ty = app.cam_y + fy * 30.0f; app.cam_tz = app.cam_z + fz * 30.0f;
            app.cam_roll = 0.0f;
        }

        // 4. Render 3D Scene
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        const float bg = app.beat_pulse * 0.04f;
        glClearColor(0.03f + bg, 0.035f + bg * 0.5f, 0.07f + bg * 1.4f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        set_perspective(55.0f, static_cast<float>(fb_w) / static_cast<float>(fb_h), 0.5f, 600.0f);
        set_look_at_up(app.cam_x, app.cam_y, app.cam_z, app.cam_tx, app.cam_ty, app.cam_tz,
                       std::sin(app.cam_roll), std::cos(app.cam_roll), 0.0f);

        glLineWidth(1.5f + app.beat_pulse * 2.5f);
        glColor3f(0.18f + app.energy_bass * 0.65f, 0.16f + app.energy_mid * 0.45f, 0.30f + app.energy_high * 0.55f);
        for (int ring = -1; ring <= 1; ++ring) {
            const float ry = static_cast<float>(ring) * 38.0f;
            const float rr = ((ring == 0) ? 94.0f : 80.0f) + app.beat_pulse * 8.0f;
            glBegin(GL_LINE_LOOP);
            for (int k = 0; k < 48; ++k) {
                const float a = static_cast<float>(k) * (6.2831853f / 48.0f);
                glVertex3f(std::cos(a) * rr, ry, std::sin(a) * rr);
            }
            glEnd();
        }

        glBegin(GL_TRIANGLES);
        for (int i = 0; i < app.active_boids; ++i) {
            const int s = app.species[i];
            const auto& sp = app.sp_cfg[s];
            const float bx = app.x[i], by = app.y[i], bz = app.z[i];
            const float vx = app.vx[i], vy = app.vy[i], vz = app.vz[i];
            const float inv = 1.0f / std::sqrt(vx * vx + vy * vy + vz * vz + 1e-4f);
            const float fx = vx * inv, fy = vy * inv, fz = vz * inv;
            const float rlen = std::sqrt(fz * fz + fx * fx + 1e-4f);
            const float rx = -fz / rlen, rz = fx / rlen;
            const float ux = -fy * rz, uy = fz * rx - fx * rz, uz = fy * rx;

            const float m_env = app.sp_env[s];
            const float pulse = 0.85f + m_env * 0.45f;
            const float len = sp.size * pulse * (sp.shape == 1 ? 1.45f : 1.0f);
            const float wid = sp.size * pulse * (sp.shape == 2 ? 1.25f : 0.65f);
            const float hgt = sp.size * pulse * (sp.shape == 0 ? 0.55f : 0.30f);

            const float nose_x = bx + fx * len, nose_y = by + fy * len, nose_z = bz + fz * len;
            const float tail_x = bx - fx * len * 0.6f, tail_y = by - fy * len * 0.6f, tail_z = bz - fz * len * 0.6f;
            const float lw_x = tail_x - rx * wid, lw_y = tail_y, lw_z = tail_z - rz * wid;
            const float rw_x = tail_x + rx * wid, rw_y = tail_y, rw_z = tail_z + rz * wid;
            const float tp_x = tail_x + ux * hgt, tp_y = tail_y + uy * hgt, tp_z = tail_z + uz * hgt;

            const float glow = 0.55f + m_env * 0.55f;
            glColor3f(std::min(1.0f, sp.r * glow), std::min(1.0f, sp.g * glow), std::min(1.0f, sp.b * glow));
            glVertex3f(nose_x, nose_y, nose_z); glVertex3f(lw_x, lw_y, lw_z); glVertex3f(tp_x, tp_y, tp_z);
            glColor3f(sp.r * glow * 0.78f, sp.g * glow * 0.78f, sp.b * glow * 0.78f);
            glVertex3f(nose_x, nose_y, nose_z); glVertex3f(tp_x, tp_y, tp_z); glVertex3f(rw_x, rw_y, rw_z);
            glColor3f(sp.r * 0.45f, sp.g * 0.45f, sp.b * 0.45f);
            glVertex3f(nose_x, nose_y, nose_z); glVertex3f(rw_x, rw_y, rw_z); glVertex3f(lw_x, lw_y, lw_z);
        }
        glEnd();

        // 2D Overlay: Shift-toggled Per-Species Slider UI + 8-band L01Q Spectrum
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();

        app.draw_ui();

        glBegin(GL_QUADS);
        for (int b = 0; b < 8; ++b) {
            const float x0 = -0.96f + static_cast<float>(b) * 0.045f, x1 = x0 + 0.032f;
            const float y0 = -0.96f, y1 = y0 + std::clamp(app.band_smooth[b] * 0.22f, 0.01f, 0.28f);
            const float t = static_cast<float>(b) / 7.0f;
            glColor4f(1.0f - t * 0.7f, 0.45f + t * 0.5f, 0.25f + t * 0.75f, 0.92f);
            glVertex2f(x0, y0); glVertex2f(x1, y0); glVertex2f(x1, y1); glVertex2f(x0, y1);
        }
        glEnd();
        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);

        fps_accum += dt;
        ++fps_frames;
        if (fps_accum >= 0.25) {
            display_fps = static_cast<double>(fps_frames) / fps_accum;
            fps_accum = 0.0;
            fps_frames = 0;
            const char* tlabel = app.playlist.empty() ? "Synth"
                               : app.playlist[static_cast<std::size_t>(app.track_idx)].label.c_str();
            std::snprintf(title_buf, sizeof(title_buf),
                          "L01Q Boids Symphony | [%s] | %.2fms | %.0fFPS | %d boids | %d/10 sp | %s | [Shift] Config UI",
                          exec_mode_name(app.exec_mode),
                          smooth_sim_ms, display_fps, app.active_boids, app.active_species, tlabel);
            glfwSetWindowTitle(win, title_buf);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    app.audio.stop();
    app.shutdown_workers();
    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
