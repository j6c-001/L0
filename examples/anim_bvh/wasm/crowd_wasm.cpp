// L01Q Crowd Animation 128-Bone FK + Prefix-LOD + FABRIK IK WebAssembly Demo
#include <l01q/skeleton.h>
#include "../rig_128.h"
#include "../getup_clip.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define EXPORT_FN extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT_FN extern "C"
#endif

namespace {

constexpr int kMaxChars = 10000;
constexpr std::size_t kBones = anim::kRig128Bones;
constexpr std::size_t kStride = kMaxChars;
constexpr std::size_t kRagParticles = 15;

// 15-particle humanoid ragdoll mapped onto core rig_128 bones
constexpr std::array<std::size_t, kRagParticles> kRagBones = {
    0,  // 0: Hips
    3,  // 1: Chest
    5,  // 2: Head
    7,  // 3: L_Hip
    8,  // 4: L_Knee
    9,  // 5: L_Ankle
    12, // 6: R_Hip
    13, // 7: R_Knee
    14, // 8: R_Ankle
    18, // 9: L_Shoulder
    19, // 10: L_Elbow
    20, // 11: L_Wrist
    25, // 12: R_Shoulder
    26, // 13: R_Elbow
    27  // 14: R_Wrist
};

// 14 anatomical bone lengths + 7 structural torso/pelvis/neck cross-braces
constexpr std::array<l01q::skel::DistConstraint, 21> kRagConstraints = {{
    {0, 1, 0.41f},  // Hips -> Chest
    {1, 2, 0.24f},  // Chest -> Head
    {0, 3, 0.11f},  // Hips -> L_Hip
    {3, 4, 0.43f},  // L_Hip -> L_Knee
    {4, 5, 0.42f},  // L_Knee -> L_Ankle
    {0, 6, 0.11f},  // Hips -> R_Hip
    {6, 7, 0.43f},  // R_Hip -> R_Knee
    {7, 8, 0.42f},  // R_Knee -> R_Ankle
    {1, 9, 0.22f},  // Chest -> L_Shoulder
    {9, 10, 0.28f}, // L_Shoulder -> L_Elbow
    {10, 11, 0.25f},// L_Elbow -> L_Wrist
    {1, 12, 0.22f}, // Chest -> R_Shoulder
    {12, 13, 0.28f},// R_Shoulder -> R_Elbow
    {13, 14, 0.25f},// R_Elbow -> R_Wrist
    // Structural cross-braces (keep torso & pelvis rigid while limbs flop freely)
    {3, 6, 0.20f},  // L_Hip <-> R_Hip
    {9, 12, 0.40f}, // L_Shoulder <-> R_Shoulder
    {3, 12, 0.54f}, // L_Hip <-> R_Shoulder
    {6, 9, 0.54f},  // R_Hip <-> L_Shoulder
    {2, 9, 0.26f},  // Head <-> L_Shoulder
    {2, 12, 0.26f}, // Head <-> R_Shoulder
    {0, 2, 0.65f}   // Hips <-> Head (anti-collapse spine brace)
}};

// ── Additional L01Q consteval SIMD128 Kernels (Terrain Heightfield & DQ Translation Extract) ──
inline constexpr auto kTerrainHeightSoa = l01q::compile<R"(
fn terrain_height_soa(inp: in_rec, out: out_rec, amp: f64, bias: f64) {
    let h = amp * (0.60 * sin(0.95 * inp.x + 0.35) * cos(0.85 * inp.z)
                 + 0.40 * sin(1.85 * inp.x - 1.15 * inp.z));
    out.gy = h + bias;
}
)">();

inline constexpr auto kDqTransSoa = l01q::compile<R"(
fn dq_trans_soa(inp: in_rec, out: out_rec) {
    let d = dq(vec4(inp.rx, inp.ry, inp.rz, inp.rw), vec4(inp.dx, inp.dy, inp.dz, inp.dw));
    let p = dq_transform(d, vec3(0.0, 0.0, 0.0));
    out.wx = p.x; out.wy = p.y; out.wz = p.z;
}
)">();

// Compile-time zero-branch / zero-idiv audit on all 6 active L01Q SIMD kernels!
static_assert(l01q::audit(l01q::skel::detail::kDqMulSoa).branches == 0);
static_assert(l01q::audit(l01q::skel::detail::kFabrikStepSoa).branches == 0);
static_assert(l01q::audit(l01q::skel::detail::kVerletStepSoa).branches == 0);
static_assert(l01q::audit(l01q::skel::detail::kDistConstraintSoa).branches == 0);
static_assert(l01q::audit(kTerrainHeightSoa).branches == 0 && l01q::audit(kTerrainHeightSoa).idivs == 0);
static_assert(l01q::audit(kDqTransSoa).branches == 0 && l01q::audit(kDqTransSoa).idivs == 0);

struct CrowdState {
    // SoA local & world Dual Quaternions [bone * kStride + char]
    std::vector<float> lrx, lry, lrz, lrw, ldx, ldy, ldz, ldw;
    std::vector<float> wrx, wry, wrz, wrw, wdx, wdy, wdz, wdw;
    // SoA extracted world positions scratch [kStride] for L01Q kDqTransSoa
    std::vector<float> tmp_wx, tmp_wy, tmp_wz;

    // SoA leg & arm FABRIK buffers (4 joints each) for Left/Right legs + Left/Right arms
    std::vector<float> l_jx, l_jy, l_jz, l_tx, l_ty, l_tz;
    std::vector<float> r_jx, r_jy, r_jz, r_tx, r_ty, r_tz;
    std::vector<float> la_jx, la_jy, la_jz, la_tx, la_ty, la_tz;
    std::vector<float> ra_jx, ra_jy, ra_jz, ra_tx, ra_ty, ra_tz;

    // Flat world positions for JS renderer: [char * kBones * 3 + bone * 3 + {0,1,2}]
    std::vector<float> render_pos;
    // Per-character rifle endpoints [char * 6] = {butt_xyz, muzzle_xyz}, hand targets [char * 6], and aim_active [char]
    std::vector<float> rifle_pos;
    std::vector<float> hand_tgt_pos;
    std::vector<uint8_t> char_aiming;
    // Moving 3D aim target orb [3] & Hero (character 0) world pelvis pos [3]
    float aim_target[3]{0.0f, 1.8f, 4.0f};
    float hero_pos[3]{0.0f, 0.9f, 0.0f};
    // Per-slot LOD tier (0, 1, 2), slot->char mapping, and orbit parameters
    std::vector<uint8_t> char_lod;
    std::vector<int> slot_to_char;
    std::vector<float> char_radius, char_angle0, char_speed, char_phase;
    // PBD / Verlet Ragdoll SoA buffers [particle * kStride + char_id] (indexed directly by char_id for O(1) mixed FK + Ragdoll!)
    std::vector<float> rag_x, rag_y, rag_z, rag_px, rag_py, rag_pz, rag_gy;
    // Per-character state: 0 = animated FK+IK, 1 = active PBD ragdoll, 2 = blending get-up from ragdoll -> standing
    std::vector<uint8_t> char_ragdoll;
    // Get-up blend progress [0..1] (negative = staggered delay before rising) & snapshot of settled ragdoll pose [char * 31 * 3]
    std::vector<float> char_getup_t;
    std::vector<float> getup_pose;
    // Per-character smoothed aim yaw & pitch (eliminates any snapping when aim target enters/leaves front cone!)
    std::vector<float> char_aim_yaw, char_aim_pitch;
    std::vector<uint8_t> char_aim_init;
    // Compact contiguous ragdoll SoA scratch & LOD partition scratch (heap-allocated for 10K chars!)
    std::vector<float> rsim_x, rsim_y, rsim_z, rsim_px, rsim_py, rsim_pz, rsim_gy;
    std::vector<int> rag_ids, b0_ids, b1_ids, b2_ids;
    int ragdoll_count = 0;
    int getup_count = 0;

    // Active grenade & shockwave visual state [9]:
    // [0]=gren_active, [1..3]=gren_xyz, [4]=blast_timer (0..1), [5..7]=blast_xyz, [8]=blast_radius
    float gren_vis[9]{};
    float gren_vx = 0.0f, gren_vy = 0.0f, gren_vz = 0.0f, gren_fuse = 0.0f;

    // Accumulated locomotion time (freezes cleanly when switched to Idle!)
    float walk_time = 0.0f;
    float last_t = 0.0f;

    double last_fk_us = 0.0;
    double last_ik_us = 0.0;
    double last_rag_us = 0.0;
    int last_bones_eval = 0;
    int last_lod0 = 0, last_lod1 = 0, last_lod2 = 0;
    bool initialized = false;
};

CrowdState g_state;
std::string g_json_buf;

inline float terrain_height(float x, float z, float amp) noexcept {
    if (amp <= 1e-4f) return 0.0f;
    // Steeper multi-frequency hills so left & right feet stand at visibly different heights
    return amp * (0.60f * std::sin(0.95f * x + 0.35f) * std::cos(0.85f * z)
                + 0.40f * std::sin(1.85f * x - 1.15f * z));
}

void ensure_init() {
    if (g_state.initialized) return;
    const std::size_t n_dq = kBones * kStride;
    g_state.lrx.assign(n_dq, 0.0f); g_state.lry.assign(n_dq, 0.0f);
    g_state.lrz.assign(n_dq, 0.0f); g_state.lrw.assign(n_dq, 1.0f);
    g_state.ldx.assign(n_dq, 0.0f); g_state.ldy.assign(n_dq, 0.0f);
    g_state.ldz.assign(n_dq, 0.0f); g_state.ldw.assign(n_dq, 0.0f);
    g_state.wrx.assign(n_dq, 0.0f); g_state.wry.assign(n_dq, 0.0f);
    g_state.wrz.assign(n_dq, 0.0f); g_state.wrw.assign(n_dq, 1.0f);
    g_state.wdx.assign(n_dq, 0.0f); g_state.wdy.assign(n_dq, 0.0f);
    g_state.wdz.assign(n_dq, 0.0f); g_state.wdw.assign(n_dq, 0.0f);
    g_state.tmp_wx.assign(kStride, 0.0f);
    g_state.tmp_wy.assign(kStride, 0.0f);
    g_state.tmp_wz.assign(kStride, 0.0f);

    const std::size_t n_leg = 4 * kStride;
    g_state.l_jx.assign(n_leg, 0.0f); g_state.l_jy.assign(n_leg, 0.0f); g_state.l_jz.assign(n_leg, 0.0f);
    g_state.l_tx.assign(kStride, 0.0f); g_state.l_ty.assign(kStride, 0.0f); g_state.l_tz.assign(kStride, 0.0f);
    g_state.r_jx.assign(n_leg, 0.0f); g_state.r_jy.assign(n_leg, 0.0f); g_state.r_jz.assign(n_leg, 0.0f);
    g_state.r_tx.assign(kStride, 0.0f); g_state.r_ty.assign(kStride, 0.0f); g_state.r_tz.assign(kStride, 0.0f);
    g_state.la_jx.assign(n_leg, 0.0f); g_state.la_jy.assign(n_leg, 0.0f); g_state.la_jz.assign(n_leg, 0.0f);
    g_state.la_tx.assign(kStride, 0.0f); g_state.la_ty.assign(kStride, 0.0f); g_state.la_tz.assign(kStride, 0.0f);
    g_state.ra_jx.assign(n_leg, 0.0f); g_state.ra_jy.assign(n_leg, 0.0f); g_state.ra_jz.assign(n_leg, 0.0f);
    g_state.ra_tx.assign(kStride, 0.0f); g_state.ra_ty.assign(kStride, 0.0f); g_state.ra_tz.assign(kStride, 0.0f);

    const std::size_t n_rag = kRagParticles * kStride;
    g_state.rag_x.assign(n_rag, 0.0f);   g_state.rag_y.assign(n_rag, 0.0f);   g_state.rag_z.assign(n_rag, 0.0f);
    g_state.rag_px.assign(n_rag, 0.0f);  g_state.rag_py.assign(n_rag, 0.0f);  g_state.rag_pz.assign(n_rag, 0.0f);
    g_state.rag_gy.assign(n_rag, 0.0f);
    g_state.rsim_x.assign(n_rag, 0.0f);  g_state.rsim_y.assign(n_rag, 0.0f);  g_state.rsim_z.assign(n_rag, 0.0f);
    g_state.rsim_px.assign(n_rag, 0.0f); g_state.rsim_py.assign(n_rag, 0.0f); g_state.rsim_pz.assign(n_rag, 0.0f);
    g_state.rsim_gy.assign(n_rag, 0.0f);
    g_state.char_ragdoll.assign(kMaxChars, 0);
    g_state.char_getup_t.assign(kMaxChars, 0.0f);
    g_state.getup_pose.assign(static_cast<std::size_t>(kMaxChars) * 31 * 3, 0.0f);
    g_state.char_aim_yaw.assign(kMaxChars, 0.0f);
    g_state.char_aim_pitch.assign(kMaxChars, -0.18f);
    g_state.char_aim_init.assign(kMaxChars, 0);
    g_state.rag_ids.assign(kMaxChars, 0);
    g_state.b0_ids.assign(kMaxChars, 0);
    g_state.b1_ids.assign(kMaxChars, 0);
    g_state.b2_ids.assign(kMaxChars, 0);

    g_state.render_pos.assign(static_cast<std::size_t>(kMaxChars) * kBones * 3, 0.0f);
    g_state.rifle_pos.assign(static_cast<std::size_t>(kMaxChars) * 6, 0.0f);
    g_state.hand_tgt_pos.assign(static_cast<std::size_t>(kMaxChars) * 6, 0.0f);
    g_state.char_aiming.assign(kMaxChars, 0);
    g_state.char_lod.assign(kMaxChars, 0);
    g_state.slot_to_char.assign(kMaxChars, 0);
    g_state.char_radius.assign(kMaxChars, 0.0f);
    g_state.char_angle0.assign(kMaxChars, 0.0f);
    g_state.char_speed.assign(kMaxChars, 1.35f);
    g_state.char_phase.assign(kMaxChars, 0.0f);

    // Arrange characters on concentric walking rings (actual locomotion across the terrain!)
    // Index 0 = Hero walking a small inner patrol loop (radius 1.4m)
    g_state.char_radius[0] = 1.40f;
    g_state.char_angle0[0] = 0.0f;
    g_state.char_speed[0]  = 1.25f;
    g_state.char_phase[0]  = 0.0f;
    int idx = 1;
    for (int ring = 1; idx < kMaxChars; ++ring) {
        const float radius = 2.1f + 1.65f * static_cast<float>(ring);
        const int count = std::max(6, static_cast<int>(2.0f * 3.14159265f * radius / 1.70f));
        const float dir = (ring % 2 == 0) ? 1.0f : -1.0f;
        for (int k = 0; k < count && idx < kMaxChars; ++k) {
            const float a = (2.0f * 3.14159265f * static_cast<float>(k)) / static_cast<float>(count) + 0.17f * static_cast<float>(ring);
            g_state.char_radius[idx] = radius;
            g_state.char_angle0[idx] = a;
            g_state.char_speed[idx]  = dir * (1.15f + 0.25f * static_cast<float>(idx % 3));
            g_state.char_phase[idx]  = 0.73f * static_cast<float>(idx);
            ++idx;
        }
    }
    g_state.initialized = true;
}

inline void write_local_bone(int c, std::size_t b, float rx, float ry, float rz, l01q::skel::Vec3f t) noexcept {
    const auto dq = anim::make_local_dq(rx, ry, rz, t);
    const std::size_t i = b * kStride + static_cast<std::size_t>(c);
    g_state.lrx[i] = dq.r[0]; g_state.lry[i] = dq.r[1]; g_state.lrz[i] = dq.r[2]; g_state.lrw[i] = dq.r[3];
    g_state.ldx[i] = dq.d[0]; g_state.ldy[i] = dq.d[1]; g_state.ldz[i] = dq.d[2]; g_state.ldw[i] = dq.d[3];
}

void detonate_at(float bx, float by, float bz, float radius, float blast_strength, int num_chars) {
    num_chars = std::clamp(num_chars, 1, kMaxChars);
    g_state.gren_vis[4] = 1.0f; // start shockwave visual
    g_state.gren_vis[5] = bx; g_state.gren_vis[6] = by; g_state.gren_vis[7] = bz;
    g_state.gren_vis[8] = radius;

    const float dt_imp = 1.0f / 60.0f;
    // Scan current render slots to find every character inside `radius`
    for (int slot = 0; slot < num_chars; ++slot) {
        const int id = g_state.slot_to_char[slot];
        if (id < 0 || id >= num_chars) continue;
        const bool already_rag = (g_state.char_ragdoll[id] != 0);
        const float* rp = g_state.render_pos.data() + static_cast<std::size_t>(slot) * kBones * 3;
        const float hx = already_rag ? g_state.rag_x[static_cast<std::size_t>(id)] : rp[0];
        const float hy = already_rag ? g_state.rag_y[static_cast<std::size_t>(id)] : rp[1];
        const float hz = already_rag ? g_state.rag_z[static_cast<std::size_t>(id)] : rp[2];

        const float dx = hx - bx, dy = hy - by, dz = hz - bz;
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (radius > 0.0f && dist > radius) continue;

        const float invd = (dist > 0.1f) ? (1.0f / dist) : 1.0f;
        const float falloff = (radius > 0.0f)
            ? blast_strength * (0.35f + 0.65f * (1.0f - dist / radius))
            : (blast_strength / (1.0f + 0.18f * dist));
        const float vx_base = dx * invd * falloff;
        const float vy_base = (0.72f + 0.28f * std::max(0.0f, dy * invd)) * falloff;
        const float vz_base = dz * invd * falloff;

        g_state.char_ragdoll[id] = 1;
        for (std::size_t p = 0; p < kRagParticles; ++p) {
            const std::size_t idx = p * kStride + static_cast<std::size_t>(id);
            if (!already_rag) {
                const std::size_t b = kRagBones[p];
                g_state.rag_x[idx]  = rp[b * 3 + 0];
                g_state.rag_y[idx]  = rp[b * 3 + 1];
                g_state.rag_z[idx]  = rp[b * 3 + 2];
                g_state.rag_px[idx] = g_state.rag_x[idx];
                g_state.rag_py[idx] = g_state.rag_y[idx];
                g_state.rag_pz[idx] = g_state.rag_z[idx];
            }
            const float spin = (p == 2 ? 1.35f : (p == 5 || p == 8 ? 0.65f : 1.0f));
            g_state.rag_px[idx] -= vx_base * spin * dt_imp;
            g_state.rag_py[idx] -= vy_base * spin * dt_imp;
            g_state.rag_pz[idx] -= vz_base * spin * dt_imp;
        }
    }
}

} // namespace

EXPORT_FN void crowd_init() {
    ensure_init();
}

EXPORT_FN void crowd_trigger_ragdoll(int enable, int num_chars, float blast_strength) {
    ensure_init();
    num_chars = std::clamp(num_chars, 1, kMaxChars);
    if (!enable) {
        // Begin staggered smooth get-up blend from each ragdoll's actual landed world position!
        for (int id = 0; id < kMaxChars; ++id) {
            if (g_state.char_ragdoll[id] == 1) {
                g_state.char_ragdoll[id] = 2; // getting up
                // Stagger start slightly (0.0 .. 0.45s) so crowd doesn't rise in robotic unison
                g_state.char_getup_t[id] = -0.045f * static_cast<float>(id % 10);

                // Relocate character's patrol ring/angle to where its ragdoll pelvis actually landed!
                const float hx = g_state.rag_x[static_cast<std::size_t>(id)];
                const float hz = g_state.rag_z[static_cast<std::size_t>(id)];
                const float new_rad = std::max(0.6f, std::sqrt(hx * hx + hz * hz));
                const float cur_ang = std::atan2(hz, hx);
                const float omega = g_state.char_speed[id] / std::max(new_rad, 0.5f);
                g_state.char_radius[id] = new_rad;
                g_state.char_angle0[id] = cur_ang - omega * g_state.walk_time;

                // Snapshot the 31-bone settled ragdoll pose for smooth interpolation
                float* gp = g_state.getup_pose.data() + static_cast<std::size_t>(id) * 31 * 3;
                for (std::size_t p = 0; p < kRagParticles; ++p) {
                    const std::size_t idx = p * kStride + static_cast<std::size_t>(id);
                    const std::size_t b = kRagBones[p];
                    gp[b * 3 + 0] = g_state.rag_x[idx];
                    gp[b * 3 + 1] = g_state.rag_y[idx];
                    gp[b * 3 + 2] = g_state.rag_z[idx];
                }
                auto lerp_g = [&](std::size_t dst_b, std::size_t a, std::size_t b, float w) {
                    for (int j = 0; j < 3; ++j) gp[dst_b * 3 + j] = gp[a * 3 + j] + (gp[b * 3 + j] - gp[a * 3 + j]) * w;
                };
                lerp_g(1, 0, 3, 0.33f); lerp_g(2, 0, 3, 0.67f);
                lerp_g(4, 3, 5, 0.50f); lerp_g(6, 3, 5, 1.35f);
                lerp_g(10, 8, 9, 1.18f); lerp_g(11, 8, 9, 1.28f);
                lerp_g(15, 13, 14, 1.18f); lerp_g(16, 13, 14, 1.28f);
                lerp_g(17, 3, 18, 0.45f); lerp_g(21, 19, 20, 1.25f); lerp_g(22, 19, 20, 1.15f); lerp_g(23, 19, 20, 1.38f);
                lerp_g(24, 3, 25, 0.45f); lerp_g(28, 26, 27, 1.25f); lerp_g(29, 26, 27, 1.15f); lerp_g(30, 26, 27, 1.38f);
            }
        }
        g_state.gren_vis[0] = 0.0f;
        return;
    }
    // radius <= 0 means global blast affecting all characters
    detonate_at(g_state.aim_target[0], g_state.aim_target[1] - 0.9f, g_state.aim_target[2],
                -1.0f, blast_strength, num_chars);
}

EXPORT_FN void crowd_throw_grenade(float sx, float sy, float sz, float tx, float ty, float tz, float blast_radius) {
    ensure_init();
    const float flight = 0.72f;
    g_state.gren_vis[0] = 1.0f;
    g_state.gren_vis[1] = sx;
    g_state.gren_vis[2] = sy;
    g_state.gren_vis[3] = sz;
    g_state.gren_vis[8] = std::max(1.5f, blast_radius);
    g_state.gren_vx = (tx - sx) / flight;
    g_state.gren_vz = (tz - sz) / flight;
    // Parabolic arc: y(T) = sy + vy*T - 0.5*9.81*T^2 = ty
    g_state.gren_vy = (ty - sy + 0.5f * 9.81f * flight * flight) / flight;
    g_state.gren_fuse = flight;
}

EXPORT_FN void crowd_step(
    float t, int num_chars, int use_lod, int use_ik, int is_walking, int cam_lod,
    float terrain_amp, float cam_x, float cam_z,
    int manual_aim, float aim_x, float aim_y, float aim_z) {
    ensure_init();
    num_chars = std::clamp(num_chars, 1, kMaxChars);

    const float dt_t = std::clamp(t - g_state.last_t, 0.001f, 0.033f);
    g_state.last_t = t;
    if (is_walking) g_state.walk_time += dt_t;
    const float wt = g_state.walk_time;

    // Update 3D aim target orb (manual user-placed or auto-orbiting)
    if (manual_aim) {
        g_state.aim_target[0] = aim_x;
        g_state.aim_target[1] = aim_y;
        g_state.aim_target[2] = aim_z;
    } else {
        g_state.aim_target[0] = 2.8f * std::sin(t * 0.65f);
        g_state.aim_target[1] = 1.65f + 0.65f * std::sin(t * 1.15f);
        g_state.aim_target[2] = 2.8f * std::cos(t * 0.45f);
    }

    // Step in-flight grenade parabola & shockwave decay
    if (g_state.gren_vis[4] > 0.0f) {
        g_state.gren_vis[4] = std::max(0.0f, g_state.gren_vis[4] - dt_t * 2.0f);
    }
    if (g_state.gren_vis[0] > 0.5f) {
        g_state.gren_vy -= 9.81f * dt_t;
        g_state.gren_vis[1] += g_state.gren_vx * dt_t;
        g_state.gren_vis[2] += g_state.gren_vy * dt_t;
        g_state.gren_vis[3] += g_state.gren_vz * dt_t;
        const float gy = terrain_height(g_state.gren_vis[1], g_state.gren_vis[3], terrain_amp) + 0.08f;
        if (g_state.gren_vis[2] < gy) {
            g_state.gren_vis[2] = gy;
            g_state.gren_vy = std::fabs(g_state.gren_vy) * 0.35f;
            g_state.gren_vx *= 0.55f;
            g_state.gren_vz *= 0.55f;
        }
        g_state.gren_fuse -= dt_t;
        if (g_state.gren_fuse <= 0.0f) {
            g_state.gren_vis[0] = 0.0f;
            detonate_at(g_state.gren_vis[1], g_state.gren_vis[2], g_state.gren_vis[3],
                        g_state.gren_vis[8], 12.0f, num_chars);
        }
    }

    // 1. Partition characters into contiguous buckets: [LOD0 | LOD1 | LOD2 | RAGDOLL]!
    int n_lod0 = 0, n_lod1 = 0, n_lod2 = 0, n_rag = 0, n_getup = 0;
    const float ref_x = cam_lod ? cam_x : 0.0f;
    const float ref_z = cam_lod ? cam_z : 0.0f;

    for (int id = 0; id < num_chars; ++id) {
        if (g_state.char_ragdoll[id] == 1) {
            g_state.rag_ids[n_rag++] = id;
            continue;
        }
        // Advance get-up blend timer for recovering characters (state 2 -> 0 over 2.2s CMU 140_08 mocap!)
        if (g_state.char_ragdoll[id] == 2) {
            g_state.char_getup_t[id] += dt_t / 2.20f;
            if (g_state.char_getup_t[id] >= 1.0f) {
                g_state.char_getup_t[id] = 1.0f;
                g_state.char_ragdoll[id] = 0;
            } else {
                ++n_getup;
            }
        }
        const float rad = g_state.char_radius[id];
        const float spd = g_state.char_speed[id];
        const float theta = g_state.char_angle0[id] + (spd / std::max(rad, 0.5f)) * wt;
        const float wx = rad * std::cos(theta);
        const float wz = rad * std::sin(theta);

        if (!use_lod) {
            g_state.b0_ids[n_lod0++] = id;
        } else if (cam_lod) {
            const float dx = wx - ref_x, dz = wz - ref_z;
            const float d2 = dx * dx + dz * dz;
            if (d2 < 7.5f * 7.5f)        g_state.b0_ids[n_lod0++] = id;
            else if (d2 < 14.0f * 14.0f) g_state.b1_ids[n_lod1++] = id;
            else                         g_state.b2_ids[n_lod2++] = id;
        } else {
            if (id < 16)       g_state.b0_ids[n_lod0++] = id;
            else if (id < 96)  g_state.b1_ids[n_lod1++] = id;
            else               g_state.b2_ids[n_lod2++] = id;
        }
    }

    const int n_anim = n_lod0 + n_lod1 + n_lod2;
    g_state.ragdoll_count = n_rag;
    g_state.getup_count = n_getup;
    int slot = 0;
    for (int k = 0; k < n_lod0; ++k) { g_state.slot_to_char[slot] = g_state.b0_ids[k]; g_state.char_lod[slot++] = (g_state.char_ragdoll[g_state.b0_ids[k]] == 2) ? 4 : 0; }
    for (int k = 0; k < n_lod1; ++k) { g_state.slot_to_char[slot] = g_state.b1_ids[k]; g_state.char_lod[slot++] = (g_state.char_ragdoll[g_state.b1_ids[k]] == 2) ? 4 : 1; }
    for (int k = 0; k < n_lod2; ++k) { g_state.slot_to_char[slot] = g_state.b2_ids[k]; g_state.char_lod[slot++] = (g_state.char_ragdoll[g_state.b2_ids[k]] == 2) ? 4 : 2; }
    for (int k = 0; k < n_rag;  ++k) { g_state.slot_to_char[slot] = g_state.rag_ids[k]; g_state.char_lod[slot++] = 3; }

    // 2. Procedural locomotion (Walk vs Idle) + gait + finger curl for ANIMATED characters [0..n_anim-1]
    for (int c = 0; c < n_anim; ++c) {
        const int id = g_state.slot_to_char[c];
        const float rad = g_state.char_radius[id];
        const float spd = g_state.char_speed[id];
        const float omega = spd / std::max(rad, 0.5f);
        const float theta = g_state.char_angle0[id] + omega * wt;
        const float wx = rad * std::cos(theta);
        const float wz = rad * std::sin(theta);

        // Character always faces its natural forward walking/patrol heading (no unnatural 180-deg spine snapping!)
        const float vx = -std::sin(theta) * (spd >= 0.0f ? 1.0f : -1.0f);
        const float vz =  std::cos(theta) * (spd >= 0.0f ? 1.0f : -1.0f);
        const float heading_yaw = std::atan2(vx, vz);

        // Freeze locomotion in place while a character is mid-getup (state 2) so they rise cleanly where they fell
        const bool getting_up = (g_state.char_ragdoll[id] == 2);
        const float gait_amp = (is_walking && !getting_up) ? 1.0f : 0.0f;
        if (getting_up && is_walking) {
            // Keep world position pinned while rising
            g_state.char_angle0[id] -= omega * dt_t;
        }
        const float ph = wt * std::fabs(spd) * 3.4f + g_state.char_phase[id];
        const float breath = std::sin(t * 2.2f + g_state.char_phase[id]);
        const float s = std::sin(ph) * gait_amp;
        const float cs = std::cos(ph) * gait_amp;
        const float s2 = std::sin(2.0f * ph) * gait_amp;

        // Keep hips at a smooth pelvis height slightly below peak ridges so feet must bend via IK to clear hills
        const float gy_center = terrain_height(wx, wz, terrain_amp);
        const float gy_l = terrain_height(wx - 0.14f, wz + 0.10f, terrain_amp);
        const float gy_r = terrain_height(wx + 0.14f, wz + 0.10f, terrain_amp);
        const float gy_hip = std::min(gy_center, 0.5f * (gy_l + gy_r));

        if (id == 0) {
            g_state.hero_pos[0] = wx;
            g_state.hero_pos[1] = gy_hip + 0.90f;
            g_state.hero_pos[2] = wz;
        }

        const std::size_t active_bones = (c < n_lod0) ? 128 : ((c < n_lod0 + n_lod1) ? 68 : 31);

        // Root (0): world locomotion + heading yaw + hip bob / idle breath
        write_local_bone(c, 0, 0.04f * cs, heading_yaw + 0.06f * s, 0.03f * s,
                         {wx, gy_hip + 0.86f + 0.03f * s2 + 0.01f * breath, wz});
        // Spine/Chest/Head (1..6)
        write_local_bone(c, 1, 0.05f + 0.015f * breath, -0.05f * s, 0.0f, anim::kRig128.rest_offset[1]);
        write_local_bone(c, 2, 0.04f, -0.05f * s, 0.0f, anim::kRig128.rest_offset[2]);
        write_local_bone(c, 3, 0.03f + 0.015f * breath, -0.06f * s, 0.0f, anim::kRig128.rest_offset[3]);
        write_local_bone(c, 4, -0.04f, 0.10f * std::sin(t * 0.9f + g_state.char_phase[id]) * gait_amp, 0.0f, anim::kRig128.rest_offset[4]);
        write_local_bone(c, 5, 0.02f * s2, 0.06f * cs, 0.0f, anim::kRig128.rest_offset[5]);
        write_local_bone(c, 6, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[6]);

        // Left Leg (7..11)
        const float l_hip = 0.55f * s;
        const float l_knee = is_walking ? std::max(0.05f, -0.85f * cs) : 0.08f;
        write_local_bone(c, 7, l_hip, 0.0f, 0.0f, anim::kRig128.rest_offset[7]);
        write_local_bone(c, 8, l_knee, 0.0f, 0.0f, anim::kRig128.rest_offset[8]);
        write_local_bone(c, 9, -0.35f * l_knee, 0.0f, 0.0f, anim::kRig128.rest_offset[9]);
        write_local_bone(c, 10, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[10]);
        write_local_bone(c, 11, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[11]);

        // Right Leg (12..16) — opposite phase
        const float r_hip = -0.55f * s;
        const float r_knee = is_walking ? std::max(0.05f, 0.85f * cs) : 0.08f;
        write_local_bone(c, 12, r_hip, 0.0f, 0.0f, anim::kRig128.rest_offset[12]);
        write_local_bone(c, 13, r_knee, 0.0f, 0.0f, anim::kRig128.rest_offset[13]);
        write_local_bone(c, 14, -0.35f * r_knee, 0.0f, 0.0f, anim::kRig128.rest_offset[14]);
        write_local_bone(c, 15, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[15]);
        write_local_bone(c, 16, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[16]);

        // Left Arm (17..23) — counter-swinging
        write_local_bone(c, 17, 0.0f, 0.0f,  0.12f, anim::kRig128.rest_offset[17]);
        write_local_bone(c, 18, -0.48f * s, 0.0f, 1.15f, anim::kRig128.rest_offset[18]);
        write_local_bone(c, 19, -0.25f - 0.25f * cs, 0.0f, 0.0f, anim::kRig128.rest_offset[19]);
        for (std::size_t b = 20; b <= 23; ++b) write_local_bone(c, b, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[b]);

        // Right Arm (24..30)
        write_local_bone(c, 24, 0.0f, 0.0f, -0.12f, anim::kRig128.rest_offset[24]);
        write_local_bone(c, 25,  0.48f * s, 0.0f, -1.15f, anim::kRig128.rest_offset[25]);
        write_local_bone(c, 26, -0.25f + 0.25f * cs, 0.0f, 0.0f, anim::kRig128.rest_offset[26]);
        for (std::size_t b = 27; b <= 30; ++b) write_local_bone(c, b, 0.0f, 0.0f, 0.0f, anim::kRig128.rest_offset[b]);

        // LOD1 + LOD0 detail bones (31..active_bones-1)
        const float curl = 0.25f + 0.15f * breath;
        for (std::size_t b = 31; b < active_bones; ++b) {
            const float rz = (b >= 48 && b < 88) ? ((b < 58 || (b >= 68 && b < 78)) ? curl : -curl) : 0.0f;
            write_local_bone(c, b, 0.0f, 0.0f, rz, anim::kRig128.rest_offset[b]);
        }
    }

    // 3. Timed L01Q SIMD128 Crowd FK (Prefix-LOD or Full 128-bone)
    const l01q::skel::ConstDualQuatSoA loc_soa{
        g_state.lrx.data(), g_state.lry.data(), g_state.lrz.data(), g_state.lrw.data(),
        g_state.ldx.data(), g_state.ldy.data(), g_state.ldz.data(), g_state.ldw.data(), kStride};
    const l01q::skel::DualQuatSoA wrd_soa{
        g_state.wrx.data(), g_state.wry.data(), g_state.wrz.data(), g_state.wrw.data(),
        g_state.wdx.data(), g_state.wdy.data(), g_state.wdz.data(), g_state.wdw.data(), kStride};
    const std::span<const int32_t> par128(anim::kRig128.parents);

    const auto t0 = std::chrono::steady_clock::now();
    if (n_anim > 0) {
        if (use_lod) {
            if (n_lod0 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128, 128, n_lod0, 0);
            if (n_lod1 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  68, n_lod1, n_lod0);
            if (n_lod2 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  31, n_lod2, n_lod0 + n_lod1);
            g_state.last_bones_eval = n_lod0 * 128 + n_lod1 * 68 + n_lod2 * 31;
        } else {
            l01q::skel::eval_fk_dq_crowd<l01q::SimdF32>(loc_soa, wrd_soa, par128, n_anim);
            g_state.last_bones_eval = n_anim * 128;
        }
    } else {
        g_state.last_bones_eval = 0;
    }
    const auto t1 = std::chrono::steady_clock::now();
    g_state.last_fk_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    g_state.last_lod0 = n_lod0; g_state.last_lod1 = n_lod1; g_state.last_lod2 = n_lod2;

    // 4. Extract world positions via L01Q SIMD128 kDqTransSoa (per bone across active LOD bucket!)
    if (n_anim > 0) {
        const std::size_t max_b = (n_lod0 > 0 || !use_lod) ? 128 : ((n_lod1 > 0) ? 68 : 31);
        for (std::size_t b = 0; b < max_b; ++b) {
            const int active_c = !use_lod ? n_anim
                : ((b < 31) ? n_anim : ((b < 68) ? (n_lod0 + n_lod1) : n_lod0));
            if (active_c <= 0) continue;
            const std::size_t bo = b * kStride;
            l01q::run_soa<l01q::SimdF32>(
                kDqTransSoa, active_c,
                l01q::soa_fields(
                    l01q::soa_in<"rx">(g_state.wrx.data() + bo), l01q::soa_in<"ry">(g_state.wry.data() + bo),
                    l01q::soa_in<"rz">(g_state.wrz.data() + bo), l01q::soa_in<"rw">(g_state.wrw.data() + bo),
                    l01q::soa_in<"dx">(g_state.wdx.data() + bo), l01q::soa_in<"dy">(g_state.wdy.data() + bo),
                    l01q::soa_in<"dz">(g_state.wdz.data() + bo), l01q::soa_in<"dw">(g_state.wdw.data() + bo)),
                l01q::soa_fields(
                    l01q::soa_out<"wx">(g_state.tmp_wx.data()),
                    l01q::soa_out<"wy">(g_state.tmp_wy.data()),
                    l01q::soa_out<"wz">(g_state.tmp_wz.data())));
            for (int c = 0; c < active_c; ++c) {
                float* dst = g_state.render_pos.data() + static_cast<std::size_t>(c) * kBones * 3 + b * 3;
                dst[0] = g_state.tmp_wx[static_cast<std::size_t>(c)];
                dst[1] = g_state.tmp_wy[static_cast<std::size_t>(c)];
                dst[2] = g_state.tmp_wz[static_cast<std::size_t>(c)];
            }
        }
    }

    // 5. Optional Crowd SIMD128 FABRIK: Foot Placement IK (both legs) + Two-Handed Rifle Aiming IK (both arms!)
    g_state.last_ik_us = 0.0;
    if (use_ik && n_anim > 0) {
        const int ik_chars = use_lod ? (n_lod0 + n_lod1) : n_anim;
        if (ik_chars > 0) {
            constexpr std::array<std::size_t, 4> kLeftLeg  = {7, 8, 9, 10};
            constexpr std::array<std::size_t, 4> kRightLeg = {12, 13, 14, 15};
            constexpr std::array<std::size_t, 4> kLeftArm  = {18, 19, 20, 21};
            constexpr std::array<std::size_t, 4> kRightArm = {25, 26, 27, 28};
            constexpr std::array<float, 3> kLegLens = {0.43f, 0.42f, 0.134f};
            constexpr std::array<float, 3> kArmLens = {0.28f, 0.25f, 0.08f};

            const float atx = g_state.aim_target[0];
            const float aty = g_state.aim_target[1];
            const float atz = g_state.aim_target[2];

            for (int c = 0; c < ik_chars; ++c) {
                const float* rp = g_state.render_pos.data() + static_cast<std::size_t>(c) * kBones * 3;
                for (std::size_t j = 0; j < 4; ++j) {
                    const std::size_t li = j * kStride + static_cast<std::size_t>(c);
                    g_state.l_jx[li]  = rp[kLeftLeg[j]  * 3 + 0]; g_state.l_jy[li]  = rp[kLeftLeg[j]  * 3 + 1]; g_state.l_jz[li]  = rp[kLeftLeg[j]  * 3 + 2];
                    g_state.r_jx[li]  = rp[kRightLeg[j] * 3 + 0]; g_state.r_jy[li]  = rp[kRightLeg[j] * 3 + 1]; g_state.r_jz[li]  = rp[kRightLeg[j] * 3 + 2];
                    g_state.la_jx[li] = rp[kLeftArm[j]  * 3 + 0]; g_state.la_jy[li] = rp[kLeftArm[j]  * 3 + 1]; g_state.la_jz[li] = rp[kLeftArm[j]  * 3 + 2];
                    g_state.ra_jx[li] = rp[kRightArm[j] * 3 + 0]; g_state.ra_jy[li] = rp[kRightArm[j] * 3 + 1]; g_state.ra_jz[li] = rp[kRightArm[j] * 3 + 2];
                }

                // A) Independent terrain foot targets synced to walking gait phase (or flat planted in Idle)
                const int id = g_state.slot_to_char[c];
                const float ph = wt * std::fabs(g_state.char_speed[id]) * 3.4f + g_state.char_phase[id];
                const float lx = rp[10 * 3 + 0], lz = rp[10 * 3 + 2];
                const float l_ground = terrain_height(lx, lz, terrain_amp);
                const float l_lift = is_walking ? (std::max(0.0f, std::sin(ph)) * 0.22f) : 0.0f;
                g_state.l_tx[c] = lx; g_state.l_tz[c] = lz;
                g_state.l_ty[c] = l_ground + 0.02f + l_lift;

                const float rx = rp[15 * 3 + 0], rz = rp[15 * 3 + 2];
                const float r_ground = terrain_height(rx, rz, terrain_amp);
                const float r_lift = is_walking ? (std::max(0.0f, -std::sin(ph)) * 0.22f) : 0.0f;
                g_state.r_tx[c] = rx; g_state.r_tz[c] = rz;
                g_state.r_ty[c] = r_ground + 0.02f + r_lift;

                // B) Constrained front-cone two-handed rifle aiming (±55 deg yaw, ±35 deg pitch around character forward!)
                const float shx = rp[25 * 3 + 0], shy = rp[25 * 3 + 1], shz = rp[25 * 3 + 2];
                const float lshx = rp[18 * 3 + 0], lshy = rp[18 * 3 + 1], lshz = rp[18 * 3 + 2];

                // Compute character's true forward vector in XZ from heading_yaw
                const float rad_c = g_state.char_radius[id];
                const float spd_c = g_state.char_speed[id];
                const float th_c  = g_state.char_angle0[id] + (spd_c / std::max(rad_c, 0.5f)) * wt;
                const float fx_c  = -std::sin(th_c) * (spd_c >= 0.0f ? 1.0f : -1.0f);
                const float fz_c  =  std::cos(th_c) * (spd_c >= 0.0f ? 1.0f : -1.0f);
                const float fwd_yaw = std::atan2(fx_c, fz_c);

                // Vector from chest/shoulder to aim target
                const float tdx = atx - shx, tdy = aty - shy, tdz = atz - shz;
                const float horiz = std::sqrt(tdx * tdx + tdz * tdz);
                const float tgt_yaw = std::atan2(tdx, tdz);
                float dyaw = tgt_yaw - fwd_yaw;
                while (dyaw >  3.14159265f) dyaw -= 6.28318530f;
                while (dyaw < -3.14159265f) dyaw += 6.28318530f;

                constexpr float kMaxYaw = 0.96f;   // ~55 deg front cone half-angle
                constexpr float kMaxPitch = 0.62f; // ~35 deg vertical pitch limit
                const bool in_front_cone = (g_state.char_ragdoll[id] == 0) && (std::fabs(dyaw) <= kMaxYaw) && (horiz > 0.35f);
                g_state.char_aiming[c] = in_front_cone ? 1 : 0;

                float desired_yaw = fwd_yaw;
                float desired_pitch = -0.18f; // Natural forward low-ready stance when target is behind/out of cone
                if (in_front_cone) {
                    desired_yaw = fwd_yaw + dyaw;
                    desired_pitch = std::clamp(std::atan2(tdy, std::max(horiz, 0.1f)), -kMaxPitch, kMaxPitch);
                }

                // Smoothly blend aim yaw & pitch (visible ~0.45s time constant — NEVER snaps when target leaves cone!)
                if (!g_state.char_aim_init[id]) {
                    g_state.char_aim_yaw[id] = desired_yaw;
                    g_state.char_aim_pitch[id] = desired_pitch;
                    g_state.char_aim_init[id] = 1;
                } else {
                    const float alpha = 1.0f - std::exp(-2.2f * dt_t);
                    float err_y = desired_yaw - g_state.char_aim_yaw[id];
                    while (err_y >  3.14159265f) err_y -= 6.28318530f;
                    while (err_y < -3.14159265f) err_y += 6.28318530f;
                    g_state.char_aim_yaw[id] += err_y * alpha;
                    g_state.char_aim_pitch[id] += (desired_pitch - g_state.char_aim_pitch[id]) * alpha;
                }

                const float aim_yaw_final = g_state.char_aim_yaw[id];
                const float aim_pitch_final = g_state.char_aim_pitch[id];

                const float cp = std::cos(aim_pitch_final);
                const float adx = std::sin(aim_yaw_final) * cp;
                const float ady = std::sin(aim_pitch_final);
                const float adz = std::cos(aim_yaw_final) * cp;

                // Rifle stock tucked into right shoulder pocket (slightly inward toward collarbone for natural two-hand reach)
                const float bx = 0.72f * shx + 0.28f * lshx + adx * 0.04f;
                const float by = 0.72f * shy + 0.28f * lshy + ady * 0.04f - 0.03f;
                const float bz = 0.72f * shz + 0.28f * lshz + adz * 0.04f;

                // Right hand target = pistol grip (+0.28m along barrel, slightly below)
                const float rtx = bx + adx * 0.28f;
                const float rty = by + ady * 0.28f - 0.05f;
                const float rtz = bz + adz * 0.28f;
                g_state.ra_tx[c] = rtx; g_state.ra_ty[c] = rty; g_state.ra_tz[c] = rtz;

                // Left hand target = foregrip (+0.46m along barrel — comfortably inside left arm 0.61m reach)
                const float ltx = bx + adx * 0.46f;
                const float lty = by + ady * 0.46f - 0.03f;
                const float ltz = bz + adz * 0.46f;
                g_state.la_tx[c] = ltx; g_state.la_ty[c] = lty; g_state.la_tz[c] = ltz;

                // Pole-vector hint: pre-place elbows slightly downward & outward so FABRIK bends naturally!
                const std::size_t e_idx = 1 * kStride + static_cast<std::size_t>(c);
                const std::size_t w_idx = 2 * kStride + static_cast<std::size_t>(c);
                const std::size_t h_idx = 3 * kStride + static_cast<std::size_t>(c);
                // Right arm initial guess (elbow drops down -0.22m below midpoint)
                g_state.ra_jx[e_idx] = 0.5f * (shx + rtx); g_state.ra_jy[e_idx] = 0.5f * (shy + rty) - 0.24f; g_state.ra_jz[e_idx] = 0.5f * (shz + rtz);
                g_state.ra_jx[w_idx] = rtx - adx * 0.07f;  g_state.ra_jy[w_idx] = rty - 0.02f;                g_state.ra_jz[w_idx] = rtz - adz * 0.07f;
                g_state.ra_jx[h_idx] = rtx;                g_state.ra_jy[h_idx] = rty;                        g_state.ra_jz[h_idx] = rtz;
                // Left arm initial guess (elbow drops down -0.22m below midpoint)
                g_state.la_jx[e_idx] = 0.5f * (lshx + ltx); g_state.la_jy[e_idx] = 0.5f * (lshy + lty) - 0.24f; g_state.la_jz[e_idx] = 0.5f * (lshz + ltz);
                g_state.la_jx[w_idx] = ltx - adx * 0.07f;   g_state.la_jy[w_idx] = lty - 0.02f;                 g_state.la_jz[w_idx] = ltz - adz * 0.07f;
                g_state.la_jx[h_idx] = ltx;                 g_state.la_jy[h_idx] = lty;                         g_state.la_jz[h_idx] = ltz;

                // Save rifle butt & muzzle (+0.90m) and exact hand target positions for rendering
                float* rf = g_state.rifle_pos.data() + static_cast<std::size_t>(c) * 6;
                rf[0] = bx; rf[1] = by; rf[2] = bz;
                rf[3] = bx + adx * 0.90f; rf[4] = by + ady * 0.90f; rf[5] = bz + adz * 0.90f;

                float* ht = g_state.hand_tgt_pos.data() + static_cast<std::size_t>(c) * 6;
                ht[0] = ltx; ht[1] = lty; ht[2] = ltz;
                ht[3] = rtx; ht[4] = rty; ht[5] = rtz;
            }

            const l01q::skel::Vec3SoA l_soa{g_state.l_jx.data(), g_state.l_jy.data(), g_state.l_jz.data(), kStride};
            const l01q::skel::Vec3SoA r_soa{g_state.r_jx.data(), g_state.r_jy.data(), g_state.r_jz.data(), kStride};
            const l01q::skel::Vec3SoA la_soa{g_state.la_jx.data(), g_state.la_jy.data(), g_state.la_jz.data(), kStride};
            const l01q::skel::Vec3SoA ra_soa{g_state.ra_jx.data(), g_state.ra_jy.data(), g_state.ra_jz.data(), kStride};
            const l01q::skel::ConstTargetSoA l_tgt{g_state.l_tx.data(), g_state.l_ty.data(), g_state.l_tz.data()};
            const l01q::skel::ConstTargetSoA r_tgt{g_state.r_tx.data(), g_state.r_ty.data(), g_state.r_tz.data()};
            const l01q::skel::ConstTargetSoA la_tgt{g_state.la_tx.data(), g_state.la_ty.data(), g_state.la_tz.data()};
            const l01q::skel::ConstTargetSoA ra_tgt{g_state.ra_tx.data(), g_state.ra_ty.data(), g_state.ra_tz.data()};

            const auto ik0 = std::chrono::steady_clock::now();
            l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(l_soa,  4, kLegLens, l_tgt,  ik_chars, 4);
            l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(r_soa,  4, kLegLens, r_tgt,  ik_chars, 4);
            l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(la_soa, 4, kArmLens, la_tgt, ik_chars, 4);
            l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(ra_soa, 4, kArmLens, ra_tgt, ik_chars, 4);
            const auto ik1 = std::chrono::steady_clock::now();
            g_state.last_ik_us = std::chrono::duration<double, std::micro>(ik1 - ik0).count();

            // Write solved leg + arm joint positions back, and keep hand/finger detail bones attached to solved wrists!
            for (int c = 0; c < ik_chars; ++c) {
                float* rp = g_state.render_pos.data() + static_cast<std::size_t>(c) * kBones * 3;

                for (std::size_t j = 1; j < 4; ++j) {
                    const std::size_t li = j * kStride + static_cast<std::size_t>(c);
                    rp[kLeftLeg[j]  * 3 + 0] = g_state.l_jx[li];  rp[kLeftLeg[j]  * 3 + 1] = g_state.l_jy[li];  rp[kLeftLeg[j]  * 3 + 2] = g_state.l_jz[li];
                    rp[kRightLeg[j] * 3 + 0] = g_state.r_jx[li];  rp[kRightLeg[j] * 3 + 1] = g_state.r_jy[li];  rp[kRightLeg[j] * 3 + 2] = g_state.r_jz[li];
                    rp[kLeftArm[j]  * 3 + 0] = g_state.la_jx[li]; rp[kLeftArm[j]  * 3 + 1] = g_state.la_jy[li]; rp[kLeftArm[j]  * 3 + 2] = g_state.la_jz[li];
                    rp[kRightArm[j] * 3 + 0] = g_state.ra_jx[li]; rp[kRightArm[j] * 3 + 1] = g_state.ra_jy[li]; rp[kRightArm[j] * 3 + 2] = g_state.ra_jz[li];
                }

                // Wrap hand/finger bones cleanly around the rifle foregrip (left) and pistol grip (right)
                // so fingers visibly curl around the gun at both LOD1 (meta+prox) and LOD0 (all 4 segments)!
                const std::size_t active_bones = (c < n_lod0) ? 128 : ((c < n_lod0 + n_lod1) ? 68 : 31);
                auto place_hand_detail = [&](std::size_t wrist_b, std::size_t hand_b, std::size_t thumb_b, std::size_t tip_b,
                                             std::size_t meta_start, std::size_t prox_start, std::size_t mid_start, std::size_t dist_start,
                                             bool is_left) {
                    const float wx0 = rp[wrist_b * 3 + 0], wy0 = rp[wrist_b * 3 + 1], wz0 = rp[wrist_b * 3 + 2];
                    float hx = rp[hand_b * 3 + 0] - wx0, hy = rp[hand_b * 3 + 1] - wy0, hz = rp[hand_b * 3 + 2] - wz0;
                    const float hl = std::sqrt(hx * hx + hy * hy + hz * hz);
                    const float hinv = (hl > 1e-4f) ? (1.0f / hl) : 1.0f;
                    hx *= hinv; hy *= hinv; hz *= hinv;
                    // Side axis perpendicular to hand dir and +Y
                    float sx = -hz, sz = hx;
                    const float sl = std::sqrt(sx * sx + sz * sz);
                    if (sl > 1e-4f) { sx /= sl; sz /= sl; } else { sx = 1.0f; sz = 0.0f; }
                    const float side_sign = is_left ? 1.0f : -1.0f;

                    auto set_b = [&](std::size_t b, float f_off, float s_off, float u_off) {
                        if (b < active_bones) {
                            rp[b * 3 + 0] = wx0 + hx * f_off + sx * s_off;
                            rp[b * 3 + 1] = wy0 + hy * f_off + u_off;
                            rp[b * 3 + 2] = wz0 + hz * f_off + sz * s_off;
                        }
                    };
                    // Thumb wraps around the opposite side of the grip/foregrip
                    set_b(thumb_b, 0.045f, -side_sign * 0.032f, is_left ? 0.025f : 0.015f);
                    set_b(tip_b,   0.068f,  side_sign * 0.012f, is_left ? 0.018f : -0.018f);

                    for (std::size_t f = 0; f < 5; ++f) {
                        const float spread = (static_cast<float>(f) - 2.0f) * 0.011f;
                        if (is_left) {
                            // Left hand cradles under foregrip and curls UP & IN around barrel
                            set_b(meta_start + f, 0.042f + spread,  side_sign * 0.010f, -0.012f);
                            set_b(prox_start + f, 0.062f + spread,  side_sign * 0.028f,  0.012f);
                            set_b(mid_start  + f, 0.056f + spread,  side_sign * 0.014f,  0.034f);
                            set_b(dist_start + f, 0.044f + spread, -side_sign * 0.006f,  0.032f);
                        } else {
                            // Right hand wraps horizontally around vertical pistol grip (index on trigger)
                            const float trig = (f == 1) ? 0.016f : 0.0f;
                            set_b(meta_start + f, 0.040f,  side_sign * 0.014f,  0.008f - static_cast<float>(f) * 0.010f);
                            set_b(prox_start + f, 0.064f + trig,  side_sign * 0.024f,  0.002f - static_cast<float>(f) * 0.011f);
                            set_b(mid_start  + f, 0.060f + trig, -side_sign * 0.004f, -0.002f - static_cast<float>(f) * 0.011f);
                            set_b(dist_start + f, 0.046f, -side_sign * 0.018f, -0.004f - static_cast<float>(f) * 0.011f);
                        }
                    }
                };
                place_hand_detail(20, 21, 22, 23, 48, 53, 68, 73, true);
                place_hand_detail(27, 28, 29, 30, 58, 63, 78, 83, false);
                // Keep arm twist bones centered on the solved upper/lower arms
                if (active_bones > 38) {
                    for (int k = 0; k < 3; ++k) {
                        rp[35 * 3 + k] = 0.5f * (rp[18 * 3 + k] + rp[19 * 3 + k]);
                        rp[36 * 3 + k] = 0.5f * (rp[19 * 3 + k] + rp[20 * 3 + k]);
                        rp[37 * 3 + k] = 0.5f * (rp[25 * 3 + k] + rp[26 * 3 + k]);
                        rp[38 * 3 + k] = 0.5f * (rp[26 * 3 + k] + rp[27 * 3 + k]);
                    }
                }
            }
        }
    }

    // 5b. Real CMU 140_08 BVH Get-Up Mocap Playback + Ragdoll-In / Standing-Out Cross-Fade!
    for (int c = 0; c < n_anim; ++c) {
        const int id = g_state.slot_to_char[c];
        if (g_state.char_ragdoll[id] != 2) continue;
        const float u_raw = std::clamp(g_state.char_getup_t[id], 0.0f, 1.0f);

        // Map u_raw into CMU 140_08 keyframes [0 .. kGetupFrames-1] with smooth in/out cross-fades
        const float f_pos = std::clamp((u_raw - 0.12f) / 0.76f, 0.0f, 1.0f) * static_cast<float>(anim::kGetupFrames - 1);
        const std::size_t f0 = static_cast<std::size_t>(f_pos);
        const std::size_t f1 = std::min(f0 + 1, anim::kGetupFrames - 1);
        const float frac = f_pos - static_cast<float>(f0);

        const float w_in_raw  = std::clamp(u_raw / 0.20f, 0.0f, 1.0f);
        const float w_in      = w_in_raw * w_in_raw * (3.0f - 2.0f * w_in_raw);
        const float w_out_raw = std::clamp((u_raw - 0.82f) / 0.18f, 0.0f, 1.0f);
        const float w_out     = w_out_raw * w_out_raw * (3.0f - 2.0f * w_out_raw);

        float* rp = g_state.render_pos.data() + static_cast<std::size_t>(c) * kBones * 3;
        const float* gp = g_state.getup_pose.data() + static_cast<std::size_t>(id) * 31 * 3;
        const std::size_t active_bones = (c < n_lod0) ? 128 : ((c < n_lod0 + n_lod1) ? 68 : 31);

        // Anchor CMU clip at the character's standing XZ & terrain floor height, rotated to heading_yaw
        const float rad_g = g_state.char_radius[id];
        const float spd_g = g_state.char_speed[id];
        const float th_g  = g_state.char_angle0[id] + (spd_g / std::max(rad_g, 0.5f)) * wt;
        const float ax = rad_g * std::cos(th_g);
        const float az = rad_g * std::sin(th_g);
        const float ay = terrain_height(ax, az, terrain_amp);
        const float vx_g = -std::sin(th_g) * (spd_g >= 0.0f ? 1.0f : -1.0f);
        const float vz_g =  std::cos(th_g) * (spd_g >= 0.0f ? 1.0f : -1.0f);
        const float yaw_g = std::atan2(vx_g, vz_g);
        const float cy = std::cos(yaw_g), sy = std::sin(yaw_g);

        const float prev_lw[3] = {rp[20*3], rp[20*3+1], rp[20*3+2]};
        const float prev_rw[3] = {rp[27*3], rp[27*3+1], rp[27*3+2]};

        for (std::size_t b = 0; b < 31; ++b) {
            const std::size_t i0 = (f0 * 31 + b) * 3;
            const std::size_t i1 = (f1 * 31 + b) * 3;
            const float lx = anim::kGetupPos[i0 + 0] + (anim::kGetupPos[i1 + 0] - anim::kGetupPos[i0 + 0]) * frac;
            const float ly = anim::kGetupPos[i0 + 1] + (anim::kGetupPos[i1 + 1] - anim::kGetupPos[i0 + 1]) * frac;
            const float lz = anim::kGetupPos[i0 + 2] + (anim::kGetupPos[i1 + 2] - anim::kGetupPos[i0 + 2]) * frac;
            const float mx = ax + cy * lx + sy * lz;
            const float my = ay + ly;
            const float mz = az - sy * lx + cy * lz;

            float bx = gp[b * 3 + 0] + (mx - gp[b * 3 + 0]) * w_in;
            float by = gp[b * 3 + 1] + (my - gp[b * 3 + 1]) * w_in;
            float bz = gp[b * 3 + 2] + (mz - gp[b * 3 + 2]) * w_in;

            bx = bx + (rp[b * 3 + 0] - bx) * w_out;
            by = by + (rp[b * 3 + 1] - by) * w_out;
            bz = bz + (rp[b * 3 + 2] - bz) * w_out;

            const float gy_b = terrain_height(bx, bz, terrain_amp) + 0.03f;
            if (by < gy_b) by = gy_b;
            rp[b * 3 + 0] = bx; rp[b * 3 + 1] = by; rp[b * 3 + 2] = bz;
        }
        // Shift detail bones (31..active_bones-1) smoothly alongside their parent torso/wrists
        const float dl[3] = {rp[20*3] - prev_lw[0], rp[20*3+1] - prev_lw[1], rp[20*3+2] - prev_lw[2]};
        const float dr[3] = {rp[27*3] - prev_rw[0], rp[27*3+1] - prev_rw[1], rp[27*3+2] - prev_rw[2]};
        for (std::size_t b = 31; b < active_bones; ++b) {
            const bool is_lh = (b >= 48 && b <= 57) || (b >= 68 && b <= 77);
            const bool is_rh = (b >= 58 && b <= 67) || (b >= 78 && b <= 87);
            if (is_lh) {
                rp[b*3] += dl[0]; rp[b*3+1] += dl[1]; rp[b*3+2] += dl[2];
            } else if (is_rh) {
                rp[b*3] += dr[0]; rp[b*3+1] += dr[1]; rp[b*3+2] += dr[2];
            } else {
                const int32_t par = anim::kRig128.parents[b];
                if (par >= 0 && par < 31) {
                    rp[b*3] = rp[par*3]; rp[b*3+1] = rp[par*3+1]; rp[b*3+2] = rp[par*3+2];
                }
            }
        }
        // Hide rifle/hand targets while mid-getup until mostly upright (u_raw > 0.85)
        if (u_raw < 0.85f) {
            float* rf = g_state.rifle_pos.data() + static_cast<std::size_t>(c) * 6;
            for (int k = 0; k < 6; ++k) rf[k] = 0.0f;
            float* ht = g_state.hand_tgt_pos.data() + static_cast<std::size_t>(c) * 6;
            for (int k = 0; k < 6; ++k) ht[k] = 0.0f;
        }
    }

    // 6. Simultaneous PBD / Verlet Ragdoll step for blasted characters [n_anim..num_chars-1]!
    g_state.last_rag_us = 0.0;
    if (n_rag > 0) {
        for (std::size_t p = 0; p < kRagParticles; ++p) {
            const std::size_t off = p * kStride;
            for (int k = 0; k < n_rag; ++k) {
                const int id = g_state.rag_ids[k];
                const std::size_t src = off + static_cast<std::size_t>(id);
                const std::size_t dst = off + static_cast<std::size_t>(k);
                g_state.rsim_x[dst]  = g_state.rag_x[src];
                g_state.rsim_y[dst]  = g_state.rag_y[src];
                g_state.rsim_z[dst]  = g_state.rag_z[src];
                g_state.rsim_px[dst] = g_state.rag_px[src];
                g_state.rsim_py[dst] = g_state.rag_py[src];
                g_state.rsim_pz[dst] = g_state.rag_pz[src];
            }
            // Evaluate terrain heightfield beneath all ragdoll particles via L01Q SIMD128 kTerrainHeightSoa!
            l01q::run_soa<l01q::SimdF32>(
                kTerrainHeightSoa, n_rag,
                l01q::soa_fields(l01q::soa_in<"x">(g_state.rsim_x.data() + off), l01q::soa_in<"z">(g_state.rsim_z.data() + off)),
                l01q::soa_fields(l01q::soa_out<"gy">(g_state.rsim_gy.data() + off)),
                static_cast<double>(terrain_amp), 0.04);
        }
        const l01q::skel::RagdollSoA rag{
            g_state.rsim_x.data(), g_state.rsim_y.data(), g_state.rsim_z.data(),
            g_state.rsim_px.data(), g_state.rsim_py.data(), g_state.rsim_pz.data(),
            g_state.rsim_gy.data(), kStride};
        const auto r0 = std::chrono::steady_clock::now();
        l01q::skel::step_ragdoll_crowd<l01q::SimdF32>(rag, kRagParticles, kRagConstraints, n_rag, dt_t, -9.81f, 0.992f, 0.42f, 5);
        const auto r1 = std::chrono::steady_clock::now();
        g_state.last_rag_us = std::chrono::duration<double, std::micro>(r1 - r0).count();
        g_state.last_bones_eval += n_rag * static_cast<int>(kRagParticles);

        for (int k = 0; k < n_rag; ++k) {
            const int id = g_state.rag_ids[k];
            const int c_slot = n_anim + k;
            g_state.char_aiming[c_slot] = 0;
            float* rp = g_state.render_pos.data() + static_cast<std::size_t>(c_slot) * kBones * 3;
            for (std::size_t p = 0; p < kRagParticles; ++p) {
                const std::size_t off = p * kStride;
                const std::size_t src = off + static_cast<std::size_t>(k);
                const std::size_t dst = off + static_cast<std::size_t>(id);
                g_state.rag_x[dst]  = g_state.rsim_x[src];
                g_state.rag_y[dst]  = g_state.rsim_y[src];
                g_state.rag_z[dst]  = g_state.rsim_z[src];
                g_state.rag_px[dst] = g_state.rsim_px[src];
                g_state.rag_py[dst] = g_state.rsim_py[src];
                g_state.rag_pz[dst] = g_state.rsim_pz[src];
                const std::size_t b = kRagBones[p];
                rp[b * 3 + 0] = g_state.rsim_x[src];
                rp[b * 3 + 1] = g_state.rsim_y[src];
                rp[b * 3 + 2] = g_state.rsim_z[src];
            }
            auto lerp_b = [&](std::size_t dst_b, std::size_t a, std::size_t b, float w) {
                for (int j = 0; j < 3; ++j) rp[dst_b * 3 + j] = rp[a * 3 + j] + (rp[b * 3 + j] - rp[a * 3 + j]) * w;
            };
            lerp_b(1, 0, 3, 0.33f); lerp_b(2, 0, 3, 0.67f);
            lerp_b(4, 3, 5, 0.50f); lerp_b(6, 3, 5, 1.35f);
            lerp_b(10, 8, 9, 1.18f); lerp_b(11, 8, 9, 1.28f);
            lerp_b(15, 13, 14, 1.18f); lerp_b(16, 13, 14, 1.28f);
            lerp_b(17, 3, 18, 0.45f); lerp_b(21, 19, 20, 1.25f); lerp_b(22, 19, 20, 1.15f); lerp_b(23, 19, 20, 1.38f);
            lerp_b(24, 3, 25, 0.45f); lerp_b(28, 26, 27, 1.25f); lerp_b(29, 26, 27, 1.15f); lerp_b(30, 26, 27, 1.38f);
            if (id == 0) {
                g_state.hero_pos[0] = rp[0]; g_state.hero_pos[1] = rp[1]; g_state.hero_pos[2] = rp[2];
            }
        }
    }
}

EXPORT_FN float* crowd_positions_ptr() { return g_state.render_pos.data(); }
EXPORT_FN float* crowd_rifles_ptr() { return g_state.rifle_pos.data(); }
EXPORT_FN float* crowd_hand_targets_ptr() { return g_state.hand_tgt_pos.data(); }
EXPORT_FN const uint8_t* crowd_aiming_ptr() { return g_state.char_aiming.data(); }
EXPORT_FN float* crowd_aim_target_ptr() { return g_state.aim_target; }
EXPORT_FN float* crowd_hero_pos_ptr() { return g_state.hero_pos; }
EXPORT_FN float* crowd_grenade_ptr() { return g_state.gren_vis; }
EXPORT_FN const int32_t* crowd_parents_ptr() { return anim::kRig128.parents.data(); }
EXPORT_FN const uint8_t* crowd_lods_ptr() { return g_state.char_lod.data(); }

EXPORT_FN const char* crowd_stats_json() {
    char buf[340];
    std::snprintf(buf, sizeof(buf),
        "{\"fk_us\":%.1f,\"ik_us\":%.1f,\"rag_us\":%.1f,\"ragdoll\":%d,\"getup\":%d,\"bones\":%d,\"lod0\":%d,\"lod1\":%d,\"lod2\":%d}",
        g_state.last_fk_us, g_state.last_ik_us, g_state.last_rag_us, g_state.ragdoll_count, g_state.getup_count,
        g_state.last_bones_eval, g_state.last_lod0, g_state.last_lod1, g_state.last_lod2);
    g_json_buf = buf;
    return g_json_buf.c_str();
}

EXPORT_FN const char* crowd_run_benchmark(int num_chars) {
    ensure_init();
    num_chars = std::clamp(num_chars, 8, kMaxChars);
    constexpr int kIters = 12;
    const std::span<const int32_t> par128(anim::kRig128.parents);

    // Prepare AoS DualQuat copy
    std::vector<l01q::skel::DualQuatf> aos_loc(static_cast<std::size_t>(num_chars) * kBones);
    std::vector<l01q::skel::DualQuatf> aos_wrd(static_cast<std::size_t>(num_chars) * kBones);
    for (int c = 0; c < num_chars; ++c) {
        for (std::size_t b = 0; b < kBones; ++b) {
            const std::size_t si = b * kStride + static_cast<std::size_t>(c);
            aos_loc[static_cast<std::size_t>(c) * kBones + b] = {
                {g_state.lrx[si], g_state.lry[si], g_state.lrz[si], g_state.lrw[si]},
                {g_state.ldx[si], g_state.ldy[si], g_state.ldz[si], g_state.ldw[si]}
            };
        }
    }

    const l01q::skel::ConstDualQuatSoA loc_soa{
        g_state.lrx.data(), g_state.lry.data(), g_state.lrz.data(), g_state.lrw.data(),
        g_state.ldx.data(), g_state.ldy.data(), g_state.ldz.data(), g_state.ldw.data(), kStride};
    const l01q::skel::DualQuatSoA wrd_soa{
        g_state.wrx.data(), g_state.wry.data(), g_state.wrz.data(), g_state.wrw.data(),
        g_state.wdx.data(), g_state.wdy.data(), g_state.wdz.data(), g_state.wdw.data(), kStride};

    auto bench_us = [&](auto&& fn) -> double {
        fn(); // warmup
        const auto s = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) fn();
        const auto e = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(e - s).count() / static_cast<double>(kIters);
    };

    const double fk_aos_us = bench_us([&] {
        for (int c = 0; c < num_chars; ++c) {
            const std::size_t off = static_cast<std::size_t>(c) * kBones;
            l01q::skel::eval_fk_dq({aos_loc.data() + off, kBones}, {aos_wrd.data() + off, kBones}, par128);
        }
    });
    const double fk_simd_us = bench_us([&] {
        l01q::skel::eval_fk_dq_crowd<l01q::SimdF32>(loc_soa, wrd_soa, par128, num_chars);
    });
    const int n0 = std::min(num_chars, 16);
    const int n1 = std::min(num_chars - n0, 80);
    const int n2 = num_chars - n0 - n1;
    const double fk_lod_us = bench_us([&] {
        if (n0 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128, 128, n0, 0);
        if (n1 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  68, n1, n0);
        if (n2 > 0) l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  31, n2, n0 + n1);
    });

    // FABRIK benchmark (1 leg x 4 joints x 4 iters per char)
    constexpr std::array<float, 3> kLegLens = {0.43f, 0.42f, 0.134f};
    std::vector<std::array<l01q::skel::Vec3f, 4>> aos_ik(static_cast<std::size_t>(num_chars));
    std::vector<l01q::skel::Vec3f> aos_tgt(static_cast<std::size_t>(num_chars));
    for (int c = 0; c < num_chars; ++c) {
        aos_ik[c] = {{{0, 0.9f, 0}, {0, 0.47f, 0}, {0, 0.05f, 0}, {0, 0.0f, 0.12f}}};
        aos_tgt[c] = {0.1f, 0.15f, 0.15f};
    }
    const l01q::skel::Vec3SoA l_soa{g_state.l_jx.data(), g_state.l_jy.data(), g_state.l_jz.data(), kStride};
    const l01q::skel::ConstTargetSoA l_tgt{g_state.l_tx.data(), g_state.l_ty.data(), g_state.l_tz.data()};

    const double ik_aos_us = bench_us([&] {
        for (int c = 0; c < num_chars; ++c) l01q::skel::solve_fabrik(aos_ik[c], kLegLens, aos_tgt[c], 4);
    });
    const double ik_simd_us = bench_us([&] {
        l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(l_soa, 4, kLegLens, l_tgt, num_chars, 4);
    });

    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "{\"chars\":%d,\"bones_full\":%d,\"fk_aos_us\":%.1f,\"fk_simd_us\":%.1f,\"fk_lod_us\":%.1f,"
        "\"ik_aos_us\":%.1f,\"ik_simd_us\":%.1f}",
        num_chars, num_chars * 128, fk_aos_us, fk_simd_us, fk_lod_us, ik_aos_us, ik_simd_us);
    g_json_buf = buf;
    return g_json_buf.c_str();
}
