#include "anim_kernels.h"
#include "bvh.h"

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_asset(const char* argv0, const std::string& filename) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_regular_file(filename, ec)) return filename;

    fs::path bin_dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
    if (ec || bin_dir.empty()) {
        bin_dir = fs::weakly_canonical(argv0 ? argv0 : ".", ec).parent_path();
    }
    const fs::path beside = bin_dir / "assets" / filename;
    if (fs::is_regular_file(beside, ec)) return beside;

#ifdef L01Q_ANIM_SOURCE_ASSETS_DIR
    const fs::path src = fs::path(L01Q_ANIM_SOURCE_ASSETS_DIR) / filename;
    if (fs::is_regular_file(src, ec)) return src;
#endif
    return filename;
}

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

void set_look_at(float ex, float ey, float ez, float cx, float cy, float cz) {
    float fx = cx - ex, fy = cy - ey, fz = cz - ez;
    const float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    if (fl > 1e-6f) { fx /= fl; fy /= fl; fz /= fl; }

    // side = normalize(f x up(0,1,0)) = (-fz, 0, fx)
    float sx = -fz, sy = 0.0f, sz = fx;
    const float sl = std::sqrt(sx * sx + sz * sz);
    if (sl > 1e-6f) { sx /= sl; sz /= sl; }

    // u = s x f
    const float ux = sy * fz - sz * fy;
    const float uy = sz * fx - sx * fz;
    const float uz = sx * fy - sy * fx;

    float m[16] = {
         sx,  ux, -fx, 0.0f,
         sy,  uy, -fy, 0.0f,
         sz,  uz, -fz, 0.0f,
         0.0f, 0.0f, 0.0f, 1.0f
    };
    m[12] = -(sx * ex + sy * ey + sz * ez);
    m[13] = -(ux * ex + uy * ey + uz * ez);
    m[14] =  (fx * ex + fy * ey + fz * ez);
    glMatrixMode(GL_MODELVIEW);
    glLoadMatrixf(m);
}

struct ViewerState {
    bool playing = true;
    bool center_root = true;
    bool crowd_mode = false;
    float phase = 0.0f;      // Normalized synchronized stride phase in [0, 1)
    float speed = 1.0f;
    float blend_weight = 0.0f; // 0 = Walk, 1 = Run

    float cam_yaw = 0.65f;
    float cam_pitch = 0.28f;
    float cam_dist = 65.0f;

    bool dragging = false;
    double last_mx = 0.0;
    double last_my = 0.0;
};

void draw_grid(float half_extent, float step) {
    glLineWidth(1.0f);
    glBegin(GL_LINES);
    for (float x = -half_extent; x <= half_extent + 0.01f; x += step) {
        const bool major = (std::fabs(std::fmod(x, step * 4.0f)) < 0.01f);
        if (major) glColor3f(0.28f, 0.30f, 0.35f);
        else       glColor3f(0.18f, 0.20f, 0.24f);
        glVertex3f(x, 0.0f, -half_extent);
        glVertex3f(x, 0.0f,  half_extent);
        glVertex3f(-half_extent, 0.0f, x);
        glVertex3f( half_extent, 0.0f, x);
    }
    // World axes at origin
    glColor3f(0.85f, 0.25f, 0.25f); glVertex3f(0, 0.05f, 0); glVertex3f(8, 0.05f, 0);
    glColor3f(0.25f, 0.85f, 0.25f); glVertex3f(0, 0.05f, 0); glVertex3f(0, 8.05f, 0);
    glColor3f(0.25f, 0.45f, 0.95f); glVertex3f(0, 0.05f, 0); glVertex3f(0, 0.05f, 8);
    glEnd();
}

void joint_color(const std::string& name, float& r, float& g, float& b) {
    if (name.find("Left") != std::string::npos || name.find("LHip") != std::string::npos) {
        r = 0.25f; g = 0.82f; b = 0.98f; // cyan for left side
    } else if (name.find("Right") != std::string::npos || name.find("RHip") != std::string::npos) {
        r = 0.98f; g = 0.55f; b = 0.28f; // coral/orange for right side
    } else {
        r = 0.96f; g = 0.92f; b = 0.45f; // warm yellow for spine/head
    }
}

void draw_skeleton(
    const anim::CrowdPoseSoA& world, int char_idx,
    const std::vector<int>& parents, const std::vector<std::string>& names,
    float ox, float oy, float oz) {
    const int stride = world.char_stride;

    // Bones
    glLineWidth(3.0f);
    glBegin(GL_LINES);
    for (int j = 1; j < world.joint_count; ++j) {
        const int p = parents[static_cast<std::size_t>(j)];
        if (p < 0) continue;
        const std::size_t ji = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(char_idx);
        const std::size_t pi = static_cast<std::size_t>(p) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(char_idx);
        float r, g, b;
        joint_color(names[static_cast<std::size_t>(j)], r, g, b);
        glColor3f(r, g, b);
        glVertex3f(world.tx[pi] + ox, world.ty[pi] + oy, world.tz[pi] + oz);
        glVertex3f(world.tx[ji] + ox, world.ty[ji] + oy, world.tz[ji] + oz);
    }
    glEnd();

    // Joint points
    glPointSize(6.5f);
    glBegin(GL_POINTS);
    for (int j = 0; j < world.joint_count; ++j) {
        const std::size_t ji = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(char_idx);
        if (j == 0) glColor3f(1.0f, 1.0f, 1.0f);
        else        glColor3f(0.95f, 0.96f, 1.0f);
        glVertex3f(world.tx[ji] + ox, world.ty[ji] + oy, world.tz[ji] + oz);
    }
    glEnd();
}

} // namespace

int main(int argc, char** argv) {
    const auto walk_path = (argc >= 2) ? std::filesystem::path(argv[1])
                                       : find_asset(argv[0], "cmu_02_01_walk.bvh");
    const auto run_path  = (argc >= 3) ? std::filesystem::path(argv[2])
                                       : find_asset(argv[0], "cmu_09_01_run.bvh");

    auto walk_clip = anim::cook_bvh(anim::load_bvh(walk_path));
    auto run_clip  = anim::cook_bvh(anim::load_bvh(run_path));
    const float run_phase_offset = anim::find_best_phase_offset(walk_clip, run_clip);

    std::cout << "Walk: " << anim::playback_mode_name(walk_clip.mode)
              << " (" << walk_clip.frame_count << " frames [" << walk_clip.source_frame_start
              << ".." << walk_clip.source_frame_end << "], seam_cost=" << walk_clip.loop_match_cost << ")\n"
              << "Run : " << anim::playback_mode_name(run_clip.mode)
              << " (" << run_clip.frame_count << " frames [" << run_clip.source_frame_start
              << ".." << run_clip.source_frame_end << "], seam_cost=" << run_clip.loop_match_cost
              << ", phase_align=" << run_phase_offset << ")\n";

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1120, 760, "L01Q BVH Animation Viewer", nullptr, nullptr);
    if (!win) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);

    ViewerState st;
    glfwSetWindowUserPointer(win, &st);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int /*scancode*/, int action, int /*mods*/) {
        auto* s = static_cast<ViewerState*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
        switch (key) {
            case GLFW_KEY_ESCAPE:
            case GLFW_KEY_Q:
                glfwSetWindowShouldClose(w, GLFW_TRUE);
                break;
            case GLFW_KEY_SPACE:
                if (action == GLFW_PRESS) s->playing = !s->playing;
                break;
            case GLFW_KEY_LEFT:
                s->phase -= 0.025f;
                break;
            case GLFW_KEY_RIGHT:
                s->phase += 0.025f;
                break;
            case GLFW_KEY_UP:
                s->blend_weight = std::clamp(s->blend_weight + 0.05f, 0.0f, 1.0f);
                break;
            case GLFW_KEY_DOWN:
                s->blend_weight = std::clamp(s->blend_weight - 0.05f, 0.0f, 1.0f);
                break;
            case GLFW_KEY_1:
                s->blend_weight = 0.0f;
                break;
            case GLFW_KEY_2:
                s->blend_weight = 0.5f;
                break;
            case GLFW_KEY_3:
                s->blend_weight = 1.0f;
                break;
            case GLFW_KEY_LEFT_BRACKET:
                s->speed = std::max(0.1f, s->speed - 0.15f);
                break;
            case GLFW_KEY_RIGHT_BRACKET:
                s->speed = std::min(3.0f, s->speed + 0.15f);
                break;
            case GLFW_KEY_C:
                if (action == GLFW_PRESS) s->center_root = !s->center_root;
                break;
            case GLFW_KEY_G:
                if (action == GLFW_PRESS) {
                    s->crowd_mode = !s->crowd_mode;
                    s->cam_dist = s->crowd_mode ? 150.0f : 65.0f;
                }
                break;
            case GLFW_KEY_R:
                s->phase = 0.0f;
                s->speed = 1.0f;
                s->blend_weight = 0.0f;
                s->cam_yaw = 0.65f;
                s->cam_pitch = 0.28f;
                s->cam_dist = s->crowd_mode ? 150.0f : 65.0f;
                break;
            default:
                break;
        }
    });

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int /*mods*/) {
        auto* s = static_cast<ViewerState*>(glfwGetWindowUserPointer(w));
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            s->dragging = (action == GLFW_PRESS);
            glfwGetCursorPos(w, &s->last_mx, &s->last_my);
        }
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double mx, double my) {
        auto* s = static_cast<ViewerState*>(glfwGetWindowUserPointer(w));
        if (!s->dragging) return;
        const float dx = static_cast<float>(mx - s->last_mx);
        const float dy = static_cast<float>(my - s->last_my);
        s->last_mx = mx;
        s->last_my = my;
        s->cam_yaw   -= dx * 0.008f;
        s->cam_pitch = std::clamp(s->cam_pitch + dy * 0.008f, -1.2f, 1.45f);
    });

    glfwSetScrollCallback(win, [](GLFWwindow* w, double /*xoff*/, double yoff) {
        auto* s = static_cast<ViewerState*>(glfwGetWindowUserPointer(w));
        s->cam_dist = std::clamp(s->cam_dist * (yoff > 0 ? 0.9f : 1.11f), 15.0f, 350.0f);
    });

    std::cout << "L01Q BVH Animation Viewer Controls:\n"
              << "  Space        : Play / Pause\n"
              << "  Left / Right : Scrub time\n"
              << "  Up / Down    : Blend Walk <-> Run (0.0 .. 1.0)\n"
              << "  1 / 2 / 3    : Snap blend to Walk / 50-50 / Run\n"
              << "  [ / ]        : Playback speed\n"
              << "  C            : Toggle root-XZ centering\n"
              << "  G            : Toggle 1 character vs 5x5 crowd (25 chars via L01Q AVX2 FK)\n"
              << "  Left-drag    : Orbit camera   |   Scroll: Zoom   |   R: Reset   |   Q/Esc: Quit\n";

    constexpr int kMaxChars = 25;
    anim::PoseSoA w_pose, r_pose, b_pose;
    w_pose.resize(walk_clip.joint_count);
    r_pose.resize(walk_clip.joint_count);
    b_pose.resize(walk_clip.joint_count);

    anim::CrowdPoseSoA crowd_local, crowd_world;
    crowd_local.resize(walk_clip.joint_count, kMaxChars);
    crowd_world.resize(walk_clip.joint_count, kMaxChars);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_POINT_SMOOTH);

    double prev_t = glfwGetTime();
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.1));
        prev_t = now;

        const float walk_dur = std::max(walk_clip.duration(), 0.01f);
        const float run_dur  = std::max(run_clip.duration(),  0.01f);
        const float blended_dur = (1.0f - st.blend_weight) * walk_dur + st.blend_weight * run_dur;

        if (st.playing) {
            st.phase += (dt * st.speed) / blended_dur;
        }
        st.phase = st.phase - std::floor(st.phase);

        const int active_chars = st.crowd_mode ? kMaxChars : 1;

        // Evaluate phase-synchronized pose(s) with L01Q AVX2 f32 kernels
        for (int c = 0; c < active_chars; ++c) {
            const float p = st.phase + (st.crowd_mode ? (0.13f * static_cast<float>(c)) : 0.0f);
            const float bw = st.crowd_mode
                ? std::clamp(static_cast<float>(c % 5) * 0.25f, 0.0f, 1.0f)
                : st.blend_weight;

            const float t_walk = (p - std::floor(p)) * walk_dur;
            const float p_run  = p + run_phase_offset;
            const float t_run  = (p_run - std::floor(p_run)) * run_dur;

            anim::sample_pose_l01q(walk_clip, t_walk, w_pose);
            anim::sample_pose_l01q(run_clip,  t_run,  r_pose);
            anim::blend_poses_l01q(w_pose, r_pose, bw, b_pose);

            for (int j = 0; j < walk_clip.joint_count; ++j) {
                const std::size_t dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(crowd_local.char_stride)
                                      + static_cast<std::size_t>(c);
                const std::size_t src = static_cast<std::size_t>(j);
                crowd_local.tx[dst] = b_pose.tx[src];
                crowd_local.ty[dst] = b_pose.ty[src];
                crowd_local.tz[dst] = b_pose.tz[src];
                crowd_local.qx[dst] = b_pose.qx[src];
                crowd_local.qy[dst] = b_pose.qy[src];
                crowd_local.qz[dst] = b_pose.qz[src];
                crowd_local.qw[dst] = b_pose.qw[src];
            }
        }

        // Run L01Q AVX2 f32 Forward Kinematics across all active characters
        anim::compute_fk_crowd_l01q(crowd_local, walk_clip.parent, crowd_world);

        // Render
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClearColor(0.09f, 0.10f, 0.13f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        set_perspective(45.0f, static_cast<float>(fb_w) / static_cast<float>(fb_h), 0.5f, 1000.0f);

        const float root_x = crowd_world.tx[0];
        const float root_z = crowd_world.tz[0];
        const float target_x = (st.center_root || st.crowd_mode) ? 0.0f : root_x;
        const float target_y = 16.0f;
        const float target_z = (st.center_root || st.crowd_mode) ? 0.0f : root_z;

        const float ex = target_x + st.cam_dist * std::cos(st.cam_pitch) * std::sin(st.cam_yaw);
        const float ey = target_y + st.cam_dist * std::sin(st.cam_pitch);
        const float ez = target_z + st.cam_dist * std::cos(st.cam_pitch) * std::cos(st.cam_yaw);
        set_look_at(ex, ey, ez, target_x, target_y, target_z);

        draw_grid(st.crowd_mode ? 120.0f : 60.0f, 5.0f);

        if (!st.crowd_mode) {
            const float ox = st.center_root ? -root_x : 0.0f;
            const float oz = st.center_root ? -root_z : 0.0f;
            draw_skeleton(crowd_world, 0, walk_clip.parent, walk_clip.names, ox, 0.0f, oz);
        } else {
            for (int c = 0; c < kMaxChars; ++c) {
                const int gx = (c % 5) - 2;
                const int gz = (c / 5) - 2;
                const float rx = crowd_world.tx[static_cast<std::size_t>(c)];
                const float rz = crowd_world.tz[static_cast<std::size_t>(c)];
                draw_skeleton(
                    crowd_world, c, walk_clip.parent, walk_clip.names,
                    gx * 28.0f - rx, 0.0f, gz * 28.0f - rz);
            }
        }

        std::snprintf(title_buf, sizeof(title_buf),
                      "L01Q BVH Viewer | %s | phase=%.0f%% | speed=%.2fx | blend=%.0f%% (W:%s/R:%s) | %s",
                      st.playing ? "PLAY" : "PAUSED",
                      st.phase * 100.0f, st.speed, st.blend_weight * 100.0f,
                      anim::playback_mode_name(walk_clip.mode),
                      anim::playback_mode_name(run_clip.mode),
                      st.crowd_mode ? "5x5 Crowd (25 chars)" : "Single Char");
        glfwSetWindowTitle(win, title_buf);

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
