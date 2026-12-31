#include "kernels.h"

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

struct RunnerState {
    bool use_l01q = true;
    int res_preset = 1; // 0: 240x135, 1: 320x180, 2: 480x270
    int rw = 320, rh = 180;

    float ship_x = 0.0f;
    float ship_y = 0.5f;
    float ship_z = 0.0f;
    float speed  = 16.0f;
    float roll   = 0.0f;
    float hit_flash = 0.0f;
    float score = 0.0f;

    bool bolt_active = false;
    float bx = 0.0f, by = 0.0f, bz = 0.0f;
    float bolt_life = 0.0f;

    // Precomputed per-pixel SoA ray directions + SoA RGB output + packed RGBA8 texture
    std::vector<float> rdx, rdy, rdz;
    std::vector<float> out_r, out_g, out_b;
    std::vector<uint8_t> rgba;

    void set_resolution(int preset) {
        res_preset = std::clamp(preset, 0, 2);
        if (res_preset == 0)      { rw = 240; rh = 135; }
        else if (res_preset == 1) { rw = 320; rh = 180; }
        else                      { rw = 480; rh = 270; }

        const int n = rw * rh;
        rdx.resize(static_cast<std::size_t>(n));
        rdy.resize(static_cast<std::size_t>(n));
        rdz.resize(static_cast<std::size_t>(n));
        out_r.resize(static_cast<std::size_t>(n));
        out_g.resize(static_cast<std::size_t>(n));
        out_b.resize(static_cast<std::size_t>(n));
        rgba.resize(static_cast<std::size_t>(n) * 4);

        const float aspect = static_cast<float>(rw) / static_cast<float>(rh);
        for (int y = 0; y < rh; ++y) {
            const float ny = (2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(rh) - 1.0f);
            for (int x = 0; x < rw; ++x) {
                const float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(rw) - 1.0f) * aspect;
                const float dz = 1.45f;
                const float inv = 1.0f / std::sqrt(nx * nx + ny * ny + dz * dz);
                const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(rw) + static_cast<std::size_t>(x);
                rdx[idx] = nx * inv;
                rdy[idx] = ny * inv;
                rdz[idx] = dz * inv;
            }
        }
    }

    void reset() {
        ship_x = 0.0f;
        ship_y = 0.6f;
        ship_z = 0.0f;
        speed = 16.0f;
        roll = 0.0f;
        hit_flash = 0.0f;
        score = 0.0f;
        bolt_active = false;
    }

    void fire_bolt() {
        bolt_active = true;
        bx = ship_x;
        by = ship_y - 0.15f;
        bz = ship_z + 1.5f;
        bolt_life = 1.2f;
    }
};

} // namespace

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1280, 720, "L01Q CPU-Raymarched Trench Runner", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(0); // Uncapped FPS so you can directly see L01Q AVX2 vs Scalar C++ raymarching FPS!

    RunnerState st;
    st.set_resolution(1);
    glfwSetWindowUserPointer(win, &st);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* s = static_cast<RunnerState*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS) return;
        switch (key) {
            case GLFW_KEY_ESCAPE:
            case GLFW_KEY_Q:
                glfwSetWindowShouldClose(w, GLFW_TRUE);
                break;
            case GLFW_KEY_B:
                s->use_l01q = !s->use_l01q;
                break;
            case GLFW_KEY_SPACE:
                s->fire_bolt();
                break;
            case GLFW_KEY_1:
                s->set_resolution(0);
                break;
            case GLFW_KEY_2:
                s->set_resolution(1);
                break;
            case GLFW_KEY_3:
                s->set_resolution(2);
                break;
            case GLFW_KEY_R:
                s->reset();
                break;
            default:
                break;
        }
    });

    std::cout << "=== L01Q CPU-Raymarched 3D Trench Runner ===\n"
              << "  Kernel audit: " << l01q::audit(trench::kRaymarchPixel).instrs
              << " straight-line insts, 0 branches, 0 idivs\n"
              << "  WASD / Arrows : Steer ship through neon canyon\n"
              << "  Space         : Fire glowing plasma bolt\n"
              << "  B             : Toggle L01Q AVX2 SimdF32 vs Scalar C++ live!\n"
              << "  1 / 2 / 3     : Resolution (240x135 / 320x180 / 480x270)\n"
              << "  R             : Reset   |   Q / Esc : Quit\n";

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    double prev_t = glfwGetTime();
    double fps_accum = 0.0;
    int fps_frames = 0;
    double display_fps = 0.0;
    double smooth_rm_ms = 0.0;
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.05));
        prev_t = now;

        // Ship steering
        float ix = 0.0f, iy = 0.0f;
        if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_LEFT) == GLFW_PRESS)  ix -= 1.0f;
        if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_RIGHT) == GLFW_PRESS) ix += 1.0f;
        if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_UP) == GLFW_PRESS)    iy += 1.0f;
        if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_DOWN) == GLFW_PRESS)  iy -= 1.0f;

        st.ship_x += ix * 7.5f * dt;
        st.ship_y += iy * 5.5f * dt;
        st.ship_z += st.speed * dt;
        st.speed   = std::min(30.0f, st.speed + dt * 0.25f);
        st.roll    = st.roll * (1.0f - std::min(1.0f, dt * 8.0f)) + (-ix * 0.35f) * std::min(1.0f, dt * 8.0f);
        st.score  += st.speed * dt;
        st.hit_flash = std::max(0.0f, st.hit_flash - dt * 2.5f);

        // Keep ship inside canyon bounds & detect SDF wall/pillar collision
        const float curve = std::sin(st.ship_z * 0.14f) * 3.0f;
        st.ship_x = std::clamp(st.ship_x, curve - 4.8f, curve + 4.8f);
        st.ship_y = std::clamp(st.ship_y, -1.8f, 3.4f);
        if (trench::trench_sdf_scalar(st.ship_x, st.ship_y, st.ship_z) < 0.35f) {
            st.hit_flash = 1.0f;
            st.speed = std::max(12.0f, st.speed - 4.0f);
            st.ship_x += (curve - st.ship_x) * 0.25f;
        }

        // Plasma bolt update
        if (st.bolt_active) {
            st.bz += (st.speed + 48.0f) * dt;
            st.bolt_life -= dt;
            if (st.bolt_life <= 0.0f || trench::trench_sdf_scalar(st.bx, st.by, st.bz) < 0.2f) {
                st.bolt_active = false;
            }
        }

        // Timed CPU Raymarch pass: L01Q AVX2 SimdF32 (8 pixels/instruction) vs Scalar C++
        const int npix = st.rw * st.rh;
        const float bolt_on = st.bolt_active ? 1.0f : 0.0f;
        const double rm_t0 = glfwGetTime();
        if (st.use_l01q) {
            l01q::run_soa<l01q::SimdF32>(
                trench::kRaymarchPixel, npix,
                l01q::soa_fields(
                    l01q::soa_in<"dx">(st.rdx.data()),
                    l01q::soa_in<"dy">(st.rdy.data()),
                    l01q::soa_in<"dz">(st.rdz.data())),
                l01q::soa_fields(
                    l01q::soa_out<"r">(st.out_r.data()),
                    l01q::soa_out<"g">(st.out_g.data()),
                    l01q::soa_out<"b">(st.out_b.data())),
                st.ship_x, st.ship_y, st.ship_z,
                st.bx, st.by, st.bz, bolt_on);
        } else {
            trench::raymarch_scalar(
                npix, st.rdx.data(), st.rdy.data(), st.rdz.data(),
                st.ship_x, st.ship_y, st.ship_z,
                st.bx, st.by, st.bz, bolt_on,
                st.out_r.data(), st.out_g.data(), st.out_b.data());
        }
        const double rm_ms = (glfwGetTime() - rm_t0) * 1000.0;
        smooth_rm_ms = (smooth_rm_ms == 0.0) ? rm_ms : (0.90 * smooth_rm_ms + 0.10 * rm_ms);

        // Pack SoA float RGB -> RGBA8 texture (with hit flash tint)
        const float flash = st.hit_flash * 0.45f;
        for (int i = 0; i < npix; ++i) {
            const float r = std::min(1.0f, st.out_r[i] + flash);
            const float g = st.out_g[i] * (1.0f - flash * 0.5f);
            const float b = st.out_b[i] * (1.0f - flash * 0.5f);
            st.rgba[i * 4 + 0] = static_cast<uint8_t>(r * 255.0f);
            st.rgba[i * 4 + 1] = static_cast<uint8_t>(g * 255.0f);
            st.rgba[i * 4 + 2] = static_cast<uint8_t>(b * 255.0f);
            st.rgba[i * 4 + 3] = 255;
        }

        // Blit software-raymarched framebuffer to OpenGL window
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClear(GL_COLOR_BUFFER_BIT);

        glMatrixMode(GL_PROJECTION); glLoadIdentity();
        glMatrixMode(GL_MODELVIEW);  glLoadIdentity();

        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, st.rw, st.rh, 0, GL_RGBA, GL_UNSIGNED_BYTE, st.rgba.data());
        glColor3f(1.0f, 1.0f, 1.0f);
        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
        glTexCoord2f(1.0f, 0.0f); glVertex2f( 1.0f, -1.0f);
        glTexCoord2f(1.0f, 1.0f); glVertex2f( 1.0f,  1.0f);
        glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f,  1.0f);
        glEnd();
        glDisable(GL_TEXTURE_2D);

        // Minimal cockpit reticle + banking wing overlay
        glLineWidth(2.0f);
        glBegin(GL_LINES);
        glColor3f(0.25f, 1.0f, 0.90f);
        glVertex2f(-0.04f, 0.0f); glVertex2f(-0.015f, 0.0f);
        glVertex2f( 0.015f, 0.0f); glVertex2f( 0.04f, 0.0f);
        glVertex2f( 0.0f, -0.06f); glVertex2f( 0.0f, -0.025f);
        glVertex2f( 0.0f,  0.025f); glVertex2f( 0.0f,  0.06f);
        const float cr = std::cos(st.roll), sr = std::sin(st.roll);
        auto wing = [&](float x0, float y0, float x1, float y1) {
            glVertex2f(x0 * cr - y0 * sr, -0.62f + x0 * sr + y0 * cr);
            glVertex2f(x1 * cr - y1 * sr, -0.62f + x1 * sr + y1 * cr);
        };
        glColor3f(1.0f, 0.45f, 0.85f);
        wing(-0.22f, -0.04f, -0.04f,  0.05f);
        wing( 0.22f, -0.04f,  0.04f,  0.05f);
        wing(-0.04f,  0.05f,  0.04f,  0.05f);
        glEnd();

        fps_accum += dt;
        ++fps_frames;
        if (fps_accum >= 0.25) {
            display_fps = static_cast<double>(fps_frames) / fps_accum;
            fps_accum = 0.0;
            fps_frames = 0;
            std::snprintf(title_buf, sizeof(title_buf),
                          "L01Q CPU Trench Runner | [%s] | raymarch=%.2f ms (%dx%d) | %.0f FPS | dist=%.0fm | [B] toggle",
                          st.use_l01q ? "L01Q AVX2 f32" : "SCALAR C++",
                          smooth_rm_ms, st.rw, st.rh, display_fps, st.score);
            glfwSetWindowTitle(win, title_buf);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glDeleteTextures(1, &tex);
    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
