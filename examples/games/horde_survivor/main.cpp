#include "kernels.h"

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

struct FastRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next_u32() noexcept {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float next_f() noexcept { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
    float range(float lo, float hi) noexcept { return lo + (hi - lo) * next_f(); }
};

struct GameState {
    static constexpr int kMaxEnemies   = 65536;
    static constexpr int kMaxBullets   = 2048;
    static constexpr int kMaxParticles = 32768;

    bool use_l01q = true;
    int active_enemies = 24000;
    float hero_x = 0.0f, hero_y = 0.0f;
    float hero_hp = 100.0f;
    float nova_cd = 0.0f;
    float fire_cd = 0.0f;
    float time_sec = 0.0f;
    int kills = 0;

    // SoA Enemies
    std::vector<float> ex, ey, evx, evy, ehp, espd, ephase;
    // SoA Homing Bullets
    std::vector<float> bx, by, bvx, bvy, blife, btx, bty;
    int bullet_cursor = 0;
    // SoA Particles
    std::vector<float> px, py, pvx, pvy, plife, pr, pg, pb;
    int particle_cursor = 0;

    // Flat spatial hash grid for O(1) bullet-vs-enemy collision
    static constexpr int kGridW = 128;
    static constexpr int kGridCells = kGridW * kGridW;
    static constexpr float kCellSize = 24.0f;
    std::vector<int> cell_head;
    std::vector<int> enemy_next;

    FastRng rng;

    void init() {
        ex.assign(kMaxEnemies, 0.0f); ey.assign(kMaxEnemies, 0.0f);
        evx.assign(kMaxEnemies, 0.0f); evy.assign(kMaxEnemies, 0.0f);
        ehp.assign(kMaxEnemies, 0.0f); espd.assign(kMaxEnemies, 90.0f);
        ephase.assign(kMaxEnemies, 0.0f);

        bx.assign(kMaxBullets, 0.0f); by.assign(kMaxBullets, 0.0f);
        bvx.assign(kMaxBullets, 0.0f); bvy.assign(kMaxBullets, 0.0f);
        blife.assign(kMaxBullets, 0.0f); btx.assign(kMaxBullets, 0.0f); bty.assign(kMaxBullets, 0.0f);

        px.assign(kMaxParticles, 0.0f); py.assign(kMaxParticles, 0.0f);
        pvx.assign(kMaxParticles, 0.0f); pvy.assign(kMaxParticles, 0.0f);
        plife.assign(kMaxParticles, 0.0f);
        pr.assign(kMaxParticles, 1.0f); pg.assign(kMaxParticles, 0.8f); pb.assign(kMaxParticles, 0.3f);

        cell_head.assign(kGridCells, -1);
        enemy_next.assign(kMaxEnemies, -1);
        reset();
    }

    void spawn_enemy(int i, float min_r, float max_r) {
        const float ang = rng.range(0.0f, 6.2831853f);
        const float rad = rng.range(min_r, max_r);
        ex[i] = hero_x + std::cos(ang) * rad;
        ey[i] = hero_y + std::sin(ang) * rad;
        evx[i] = 0.0f; evy[i] = 0.0f;
        ehp[i] = 1.0f;
        espd[i] = rng.range(70.0f, 155.0f);
        ephase[i] = rng.range(0.0f, 6.2831853f);
    }

    void reset() {
        hero_x = hero_y = 0.0f;
        hero_hp = 100.0f;
        nova_cd = 0.0f;
        fire_cd = 0.0f;
        kills = 0;
        std::fill(blife.begin(), blife.end(), 0.0f);
        std::fill(plife.begin(), plife.end(), 0.0f);
        for (int i = 0; i < kMaxEnemies; ++i) {
            if (i < active_enemies) spawn_enemy(i, 160.0f, 920.0f);
            else ehp[i] = 0.0f;
        }
    }

    void emit_burst(float x, float y, int count, float r, float g, float b, float spd = 220.0f) {
        for (int k = 0; k < count; ++k) {
            const int idx = particle_cursor++ & (kMaxParticles - 1);
            const float ang = rng.range(0.0f, 6.2831853f);
            const float v = rng.range(spd * 0.25f, spd);
            px[idx] = x; py[idx] = y;
            pvx[idx] = std::cos(ang) * v;
            pvy[idx] = std::sin(ang) * v;
            plife[idx] = rng.range(0.25f, 0.75f);
            pr[idx] = r; pg[idx] = g; pb[idx] = b;
        }
    }

    void fire_volley(int count) {
        for (int k = 0; k < count; ++k) {
            const int idx = bullet_cursor++ & (kMaxBullets - 1);
            const float ang = rng.range(0.0f, 6.2831853f);
            bx[idx] = hero_x; by[idx] = hero_y;
            bvx[idx] = std::cos(ang) * 620.0f;
            bvy[idx] = std::sin(ang) * 620.0f;
            blife[idx] = 1.4f;
            // Pick a live enemy to home onto
            const int t = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(active_enemies));
            btx[idx] = ex[t]; bty[idx] = ey[t];
        }
    }

    void trigger_nova() {
        if (nova_cd > 0.0f) return;
        nova_cd = 1.6f;
        emit_burst(hero_x, hero_y, 260, 0.35f, 0.90f, 1.0f, 480.0f);
        for (int i = 0; i < active_enemies; ++i) {
            if (ehp[i] <= 0.0f) continue;
            const float dx = ex[i] - hero_x;
            const float dy = ey[i] - hero_y;
            const float d2 = dx * dx + dy * dy;
            if (d2 < 190.0f * 190.0f) {
                ++kills;
                spawn_enemy(i, 620.0f, 960.0f);
            } else if (d2 < 340.0f * 340.0f) {
                const float inv = 1.0f / std::sqrt(d2 + 1.0f);
                evx[i] += dx * inv * 520.0f;
                evy[i] += dy * inv * 520.0f;
            }
        }
    }

    int grid_cell(float x, float y) const noexcept {
        const int cx = (static_cast<int>(std::floor((x - hero_x) / kCellSize)) + kGridW / 2) & (kGridW - 1);
        const int cy = (static_cast<int>(std::floor((y - hero_y) / kCellSize)) + kGridW / 2) & (kGridW - 1);
        return cy * kGridW + cx;
    }

    void resolve_collisions() {
        std::fill(cell_head.begin(), cell_head.end(), -1);
        for (int i = 0; i < active_enemies; ++i) {
            if (ehp[i] <= 0.0f) { spawn_enemy(i, 580.0f, 920.0f); continue; }
            const float dx = ex[i] - hero_x;
            const float dy = ey[i] - hero_y;
            const float d2 = dx * dx + dy * dy;
            if (d2 > 1150.0f * 1150.0f) {
                spawn_enemy(i, 620.0f, 940.0f);
                continue;
            }
            if (d2 < 18.0f * 18.0f) {
                hero_hp = std::max(0.0f, hero_hp - 0.15f);
                const float inv = 1.0f / std::sqrt(d2 + 1.0f);
                evx[i] += dx * inv * 280.0f;
                evy[i] += dy * inv * 280.0f;
            }
            const int cell = grid_cell(ex[i], ey[i]);
            enemy_next[i] = cell_head[cell];
            cell_head[cell] = i;
        }

        for (int b = 0; b < kMaxBullets; ++b) {
            if (blife[b] <= 0.0f) continue;
            const int cell = grid_cell(bx[b], by[b]);
            for (int e = cell_head[cell]; e >= 0; e = enemy_next[e]) {
                if (ehp[e] <= 0.0f) continue;
                const float dx = ex[e] - bx[b];
                const float dy = ey[e] - by[b];
                if (dx * dx + dy * dy < 16.0f * 16.0f) {
                    blife[b] = 0.0f;
                    ++kills;
                    emit_burst(ex[e], ey[e], 6, 1.0f, 0.55f, 0.2f, 180.0f);
                    spawn_enemy(e, 600.0f, 940.0f);
                    break;
                }
            }
        }
    }
};

} // namespace

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1200, 800, "L01Q Horde Survivor", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(0); // Uncapped FPS so you can directly see L01Q AVX2 vs Scalar C++ FPS!

    GameState gs;
    gs.init();
    glfwSetWindowUserPointer(win, &gs);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* g = static_cast<GameState*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
        switch (key) {
            case GLFW_KEY_ESCAPE:
            case GLFW_KEY_Q:
                glfwSetWindowShouldClose(w, GLFW_TRUE);
                break;
            case GLFW_KEY_B:
                if (action == GLFW_PRESS) g->use_l01q = !g->use_l01q;
                break;
            case GLFW_KEY_SPACE:
                if (action == GLFW_PRESS) g->trigger_nova();
                break;
            case GLFW_KEY_R:
                if (action == GLFW_PRESS) g->reset();
                break;
            case GLFW_KEY_EQUAL:
            case GLFW_KEY_KP_ADD:
                g->active_enemies = std::min(GameState::kMaxEnemies, g->active_enemies + 8000);
                for (int i = 0; i < g->active_enemies; ++i)
                    if (g->ehp[i] <= 0.0f) g->spawn_enemy(i, 450.0f, 940.0f);
                break;
            case GLFW_KEY_MINUS:
            case GLFW_KEY_KP_SUBTRACT:
                g->active_enemies = std::max(4000, g->active_enemies - 8000);
                break;
            default:
                break;
        }
    });

    std::cout << "=== L01Q Horde Survivor Arena ===\n"
              << "  WASD / Arrows : Move hero\n"
              << "  Space         : Nova shockwave\n"
              << "  B             : Toggle L01Q AVX2 SimdF32 vs Scalar C++ live!\n"
              << "  + / -         : Increase / decrease enemy count (4k .. 64k)\n"
              << "  R             : Reset   |   Q / Esc : Quit\n";

    double prev_t = glfwGetTime();
    double fps_accum = 0.0;
    int fps_frames = 0;
    double display_fps = 0.0;
    double smooth_sim_ms = 0.0;
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.05));
        prev_t = now;
        gs.time_sec += dt;

        // Hero movement
        float mx = 0.0f, my = 0.0f;
        if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_UP) == GLFW_PRESS)    my += 1.0f;
        if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_DOWN) == GLFW_PRESS)  my -= 1.0f;
        if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_LEFT) == GLFW_PRESS)  mx -= 1.0f;
        if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_RIGHT) == GLFW_PRESS) mx += 1.0f;
        const float ml = std::sqrt(mx * mx + my * my);
        if (ml > 0.0f) {
            gs.hero_x += (mx / ml) * 260.0f * dt;
            gs.hero_y += (my / ml) * 260.0f * dt;
        }

        gs.nova_cd = std::max(0.0f, gs.nova_cd - dt);
        gs.fire_cd -= dt;
        if (gs.fire_cd <= 0.0f) {
            gs.fire_cd = 0.065f;
            gs.fire_volley(18);
        }

        // Timed core simulation step: L01Q AVX2 SimdF32 vs Scalar C++
        const double sim_t0 = glfwGetTime();
        if (gs.use_l01q) {
            l01q::run_soa<l01q::SimdF32>(
                horde::kEnemySteer, gs.active_enemies,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.ex.data()), l01q::soa_in<"y">(gs.ey.data()),
                    l01q::soa_in<"vx">(gs.evx.data()), l01q::soa_in<"vy">(gs.evy.data()),
                    l01q::soa_in<"hp">(gs.ehp.data()), l01q::soa_in<"spd">(gs.espd.data()),
                    l01q::soa_in<"phase">(gs.ephase.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.ex.data()), l01q::soa_out<"y">(gs.ey.data()),
                    l01q::soa_out<"vx">(gs.evx.data()), l01q::soa_out<"vy">(gs.evy.data())),
                gs.hero_x, gs.hero_y, dt, gs.time_sec);

            l01q::run_soa<l01q::SimdF32>(
                horde::kBulletStep, GameState::kMaxBullets,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.bx.data()), l01q::soa_in<"y">(gs.by.data()),
                    l01q::soa_in<"vx">(gs.bvx.data()), l01q::soa_in<"vy">(gs.bvy.data()),
                    l01q::soa_in<"life">(gs.blife.data()),
                    l01q::soa_in<"tx">(gs.btx.data()), l01q::soa_in<"ty">(gs.bty.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.bx.data()), l01q::soa_out<"y">(gs.by.data()),
                    l01q::soa_out<"vx">(gs.bvx.data()), l01q::soa_out<"vy">(gs.bvy.data()),
                    l01q::soa_out<"life">(gs.blife.data())),
                dt);

            l01q::run_soa<l01q::SimdF32>(
                horde::kParticleStep, GameState::kMaxParticles,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.px.data()), l01q::soa_in<"y">(gs.py.data()),
                    l01q::soa_in<"vx">(gs.pvx.data()), l01q::soa_in<"vy">(gs.pvy.data()),
                    l01q::soa_in<"life">(gs.plife.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.px.data()), l01q::soa_out<"y">(gs.py.data()),
                    l01q::soa_out<"vx">(gs.pvx.data()), l01q::soa_out<"vy">(gs.pvy.data()),
                    l01q::soa_out<"life">(gs.plife.data())),
                dt);
        } else {
            horde::enemy_steer_scalar(
                gs.active_enemies, gs.ex.data(), gs.ey.data(), gs.evx.data(), gs.evy.data(),
                gs.ehp.data(), gs.espd.data(), gs.ephase.data(),
                gs.hero_x, gs.hero_y, dt, gs.time_sec);
            horde::bullet_step_scalar(
                GameState::kMaxBullets, gs.bx.data(), gs.by.data(), gs.bvx.data(), gs.bvy.data(),
                gs.blife.data(), gs.btx.data(), gs.bty.data(), dt);
            horde::particle_step_scalar(
                GameState::kMaxParticles, gs.px.data(), gs.py.data(), gs.pvx.data(), gs.pvy.data(),
                gs.plife.data(), dt);
        }
        const double sim_ms = (glfwGetTime() - sim_t0) * 1000.0;
        smooth_sim_ms = (smooth_sim_ms == 0.0) ? sim_ms : (0.92 * smooth_sim_ms + 0.08 * sim_ms);

        gs.resolve_collisions();
        if (gs.hero_hp <= 0.0f) gs.reset();

        // Render
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClearColor(0.05f, 0.06f, 0.09f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        const float half_w = static_cast<float>(fb_w) * 0.5f;
        const float half_h = static_cast<float>(fb_h) * 0.5f;
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(gs.hero_x - half_w, gs.hero_x + half_w, gs.hero_y - half_h, gs.hero_y + half_h, -1.0, 1.0);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();

        // Scrolling background grid
        glLineWidth(1.0f);
        glColor3f(0.11f, 0.13f, 0.18f);
        const float gx0 = std::floor((gs.hero_x - half_w) / 64.0f) * 64.0f;
        const float gy0 = std::floor((gs.hero_y - half_h) / 64.0f) * 64.0f;
        glBegin(GL_LINES);
        for (float x = gx0; x <= gs.hero_x + half_w + 64.0f; x += 64.0f) {
            glVertex2f(x, gs.hero_y - half_h); glVertex2f(x, gs.hero_y + half_h);
        }
        for (float y = gy0; y <= gs.hero_y + half_h + 64.0f; y += 64.0f) {
            glVertex2f(gs.hero_x - half_w, y); glVertex2f(gs.hero_x + half_w, y);
        }
        glEnd();

        // Enemies (fast batched point draw)
        glPointSize(3.2f);
        glBegin(GL_POINTS);
        for (int i = 0; i < gs.active_enemies; ++i) {
            if (gs.ehp[i] <= 0.0f) continue;
            const float x = gs.ex[i], y = gs.ey[i];
            if (std::fabs(x - gs.hero_x) > half_w + 16.0f || std::fabs(y - gs.hero_y) > half_h + 16.0f) continue;
            const float t = (gs.espd[i] - 70.0f) * (1.0f / 85.0f);
            glColor3f(0.95f, 0.25f + 0.45f * (1.0f - t), 0.35f + 0.55f * t);
            glVertex2f(x, y);
        }
        glEnd();

        // Particles
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glPointSize(2.6f);
        glBegin(GL_POINTS);
        for (int i = 0; i < GameState::kMaxParticles; ++i) {
            if (gs.plife[i] <= 0.0f) continue;
            const float a = std::min(gs.plife[i] * 1.6f, 1.0f);
            glColor4f(gs.pr[i], gs.pg[i], gs.pb[i], a);
            glVertex2f(gs.px[i], gs.py[i]);
        }
        glEnd();

        // Homing bolts
        glLineWidth(2.0f);
        glBegin(GL_LINES);
        glColor4f(1.0f, 0.95f, 0.35f, 0.95f);
        for (int i = 0; i < GameState::kMaxBullets; ++i) {
            if (gs.blife[i] <= 0.0f) continue;
            glVertex2f(gs.bx[i], gs.by[i]);
            glVertex2f(gs.bx[i] - gs.bvx[i] * 0.022f, gs.by[i] - gs.bvy[i] * 0.022f);
        }
        glEnd();
        glDisable(GL_BLEND);

        // Hero + shield ring
        glPointSize(11.0f);
        glBegin(GL_POINTS);
        glColor3f(0.25f, 0.95f, 1.0f);
        glVertex2f(gs.hero_x, gs.hero_y);
        glEnd();

        glLineWidth(2.0f);
        glBegin(GL_LINE_LOOP);
        glColor3f(0.25f, 0.85f, 1.0f);
        for (int k = 0; k < 24; ++k) {
            const float a = static_cast<float>(k) * (6.2831853f / 24.0f);
            glVertex2f(gs.hero_x + std::cos(a) * 16.0f, gs.hero_y + std::sin(a) * 16.0f);
        }
        glEnd();

        fps_accum += dt;
        ++fps_frames;
        if (fps_accum >= 0.25) {
            display_fps = static_cast<double>(fps_frames) / fps_accum;
            fps_accum = 0.0;
            fps_frames = 0;
            std::snprintf(title_buf, sizeof(title_buf),
                          "L01Q Horde Survivor | [%s] | sim=%.2f ms | %.0f FPS | enemies=%d | kills=%d | HP=%.0f | [B] toggle",
                          gs.use_l01q ? "L01Q AVX2 f32" : "SCALAR C++",
                          smooth_sim_ms, display_fps, gs.active_enemies, gs.kills, gs.hero_hp);
            glfwSetWindowTitle(win, title_buf);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
