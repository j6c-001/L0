#pragma once
// 128-Bone Prefix-LOD Humanoid Rig Topology (<examples/anim_bvh/rig_128.h>)
//
// Ordered by LOD tier first while strictly preserving topological order (parents[i] < i):
//   - Bones   0..30  (LOD2 =  31 bones): Core humanoid (CMU-compatible torso, head, limbs)
//   - Bones  31..67  (LOD1 =  68 bones): Twist/roll bones, clavicles, metacarpals, toes, base fingers
//   - Bones  68..127 (LOD0 = 128 bones): Full 10-finger phalanges + facial rig (jaw, eyes, brows, cheeks)
//
// Validated at compile time via l01q::skel::is_lod_prefix_valid().

#include <l01q/skeleton.h>

#include <array>
#include <cmath>
#include <cstdint>

namespace anim {

inline constexpr std::size_t kRig128Bones = 128;
inline constexpr std::array<std::size_t, 3> kRig128LodCounts = {128, 68, 31}; // LOD0, LOD1, LOD2

struct Rig128Def {
    std::array<int32_t, kRig128Bones> parents{};
    std::array<l01q::skel::Vec3f, kRig128Bones> rest_offset{};
};

constexpr Rig128Def make_rig_128() noexcept {
    Rig128Def r{};
    auto set = [&](std::size_t idx, int32_t p, float ox, float oy, float oz) {
        r.parents[idx] = p;
        r.rest_offset[idx] = {ox, oy, oz};
    };

    // ── LOD2: Core 31-bone humanoid (0..30) ───────────────────────────────────
    set(0,  -1,  0.00f,  0.95f,  0.00f); // 0  Hips (root)
    set(1,   0,  0.00f,  0.12f,  0.00f); // 1  Spine
    set(2,   1,  0.00f,  0.14f,  0.00f); // 2  Spine1
    set(3,   2,  0.00f,  0.15f,  0.00f); // 3  Chest
    set(4,   3,  0.00f,  0.12f,  0.00f); // 4  Neck
    set(5,   4,  0.00f,  0.12f,  0.00f); // 5  Head
    set(6,   5,  0.00f,  0.12f,  0.00f); // 6  HeadTop

    // Left Leg (7..11)
    set(7,   0, -0.10f, -0.04f,  0.00f); // 7  L_Hip
    set(8,   7,  0.00f, -0.43f,  0.00f); // 8  L_Knee
    set(9,   8,  0.00f, -0.42f,  0.00f); // 9  L_Ankle
    set(10,  9,  0.00f, -0.06f,  0.12f); // 10 L_Ball
    set(11, 10,  0.00f,  0.00f,  0.07f); // 11 L_Toe

    // Right Leg (12..16)
    set(12,  0,  0.10f, -0.04f,  0.00f); // 12 R_Hip
    set(13, 12,  0.00f, -0.43f,  0.00f); // 13 R_Knee
    set(14, 13,  0.00f, -0.42f,  0.00f); // 14 R_Ankle
    set(15, 14,  0.00f, -0.06f,  0.12f); // 15 R_Ball
    set(16, 15,  0.00f,  0.00f,  0.07f); // 16 R_Toe

    // Left Arm (17..23)
    set(17,  3, -0.08f,  0.08f,  0.00f); // 17 L_Clavicle
    set(18, 17, -0.12f,  0.00f,  0.00f); // 18 L_Shoulder
    set(19, 18, -0.28f,  0.00f,  0.00f); // 19 L_Elbow
    set(20, 19, -0.25f,  0.00f,  0.00f); // 20 L_Wrist
    set(21, 20, -0.08f,  0.00f,  0.00f); // 21 L_HandMid
    set(22, 20, -0.05f, -0.02f,  0.04f); // 22 L_Thumb0
    set(23, 21, -0.07f,  0.00f,  0.00f); // 23 L_FingersTip

    // Right Arm (24..30)
    set(24,  3,  0.08f,  0.08f,  0.00f); // 24 R_Clavicle
    set(25, 24,  0.12f,  0.00f,  0.00f); // 25 R_Shoulder
    set(26, 25,  0.28f,  0.00f,  0.00f); // 26 R_Elbow
    set(27, 26,  0.25f,  0.00f,  0.00f); // 27 R_Wrist
    set(28, 27,  0.08f,  0.00f,  0.00f); // 28 R_HandMid
    set(29, 27,  0.05f, -0.02f,  0.04f); // 29 R_Thumb0
    set(30, 28,  0.07f,  0.00f,  0.00f); // 30 R_FingersTip

    // ── LOD1: Mid-detail twist, rib, metacarpal & toe bones (31..67) ──────────
    set(31,  7,  0.00f, -0.21f,  0.00f); // L_ThighTwist
    set(32,  8,  0.00f, -0.21f,  0.00f); // L_CalfTwist
    set(33, 12,  0.00f, -0.21f,  0.00f); // R_ThighTwist
    set(34, 13,  0.00f, -0.21f,  0.00f); // R_CalfTwist
    set(35, 18, -0.14f,  0.00f,  0.00f); // L_UpperArmTwist
    set(36, 19, -0.13f,  0.00f,  0.00f); // L_ForearmTwist
    set(37, 25,  0.14f,  0.00f,  0.00f); // R_UpperArmTwist
    set(38, 26,  0.13f,  0.00f,  0.00f); // R_ForearmTwist
    set(39,  2, -0.11f,  0.04f,  0.05f); // L_Ribcage
    set(40,  2,  0.11f,  0.04f,  0.05f); // R_Ribcage
    set(41,  3, -0.09f,  0.04f, -0.07f); // L_Scapula
    set(42,  3,  0.09f,  0.04f, -0.07f); // R_Scapula
    set(43,  0, -0.09f,  0.00f, -0.05f); // L_Glute
    set(44,  0,  0.09f,  0.00f, -0.05f); // R_Glute
    set(45,  5,  0.00f, -0.04f,  0.06f); // Jaw
    set(46,  5, -0.03f,  0.04f,  0.07f); // L_Eye
    set(47,  5,  0.03f,  0.04f,  0.07f); // R_Eye

    // Left hand metacarpals + base phalanges (48..57)
    for (int f = 0; f < 5; ++f) {
        const float z_off = (2.0f - static_cast<float>(f)) * 0.018f;
        set(48 + static_cast<std::size_t>(f), 20, -0.05f, 0.00f, z_off); // L_Meta_f
        set(53 + static_cast<std::size_t>(f), 48 + f, -0.035f, 0.00f, 0.00f); // L_Prox_f
    }
    // Right hand metacarpals + base phalanges (58..67)
    for (int f = 0; f < 5; ++f) {
        const float z_off = (2.0f - static_cast<float>(f)) * 0.018f;
        set(58 + static_cast<std::size_t>(f), 27,  0.05f, 0.00f, z_off); // R_Meta_f
        set(63 + static_cast<std::size_t>(f), 58 + f,  0.035f, 0.00f, 0.00f); // R_Prox_f
    }

    // ── LOD0: Fine finger phalanges, toes & facial micro-rig (68..127) ────────
    // Left fingers mid + distal (68..77)
    for (int f = 0; f < 5; ++f) {
        set(68 + static_cast<std::size_t>(f), 53 + f, -0.028f, 0.00f, 0.00f);
        set(73 + static_cast<std::size_t>(f), 68 + f, -0.022f, 0.00f, 0.00f);
    }
    // Right fingers mid + distal (78..87)
    for (int f = 0; f < 5; ++f) {
        set(78 + static_cast<std::size_t>(f), 63 + f,  0.028f, 0.00f, 0.00f);
        set(83 + static_cast<std::size_t>(f), 78 + f,  0.022f, 0.00f, 0.00f);
    }
    // Left & Right individual toes (88..97)
    for (int t = 0; t < 5; ++t) {
        const float x_off = (static_cast<float>(t) - 2.0f) * 0.015f;
        set(88 + static_cast<std::size_t>(t), 10, x_off, 0.00f, 0.05f);
        set(93 + static_cast<std::size_t>(t), 15, x_off, 0.00f, 0.05f);
    }
    // Facial & secondary detail bones (98..127: brows, lids, cheeks, lips, ears, neck muscles)
    for (int k = 0; k < 30; ++k) {
        const int32_t parent = (k < 10) ? 45 : ((k < 24) ? 5 : 4);
        const float side = (k % 2 == 0) ? -1.0f : 1.0f;
        const float ang = static_cast<float>(k) * 0.25f;
        set(98 + static_cast<std::size_t>(k), parent,
            side * (0.02f + 0.015f * static_cast<float>(k % 4)),
            0.01f * static_cast<float>((k % 5) - 2),
            0.05f + 0.01f * (ang - static_cast<float>(k / 2) * 0.25f));
    }
    return r;
}

inline constexpr Rig128Def kRig128 = make_rig_128();
static_assert(l01q::skel::is_lod_prefix_valid(kRig128.parents, kRig128LodCounts));

/// Helper: build a unit DualQuatf from Euler XYZ angles and local offset.
inline l01q::skel::DualQuatf make_local_dq(float rx, float ry, float rz, l01q::skel::Vec3f t) noexcept {
    const float cx = std::cos(0.5f * rx), sx = std::sin(0.5f * rx);
    const float cy = std::cos(0.5f * ry), sy = std::sin(0.5f * ry);
    const float cz = std::cos(0.5f * rz), sz = std::sin(0.5f * rz);
    const float qx = sx * cy * cz - cx * sy * sz;
    const float qy = cx * sy * cz + sx * cy * sz;
    const float qz = cx * cy * sz - sx * sy * cz;
    const float qw = cx * cy * cz + sx * sy * sz;
    l01q::skel::DualQuatf dq{};
    dq.r[0] = qx; dq.r[1] = qy; dq.r[2] = qz; dq.r[3] = qw;
    dq.d[0] =  0.5f * ( t.x * qw + t.y * qz - t.z * qy);
    dq.d[1] =  0.5f * ( t.y * qw - t.x * qz + t.z * qx);
    dq.d[2] =  0.5f * ( t.z * qw + t.x * qy - t.y * qx);
    dq.d[3] = -0.5f * ( t.x * qx + t.y * qy + t.z * qz);
    return dq;
}

/// Extract world translation from a unit DualQuatf.
inline l01q::skel::Vec3f dq_translation(const l01q::skel::DualQuatf& q) noexcept {
    const float rx = q.r[0], ry = q.r[1], rz = q.r[2], rw = q.r[3];
    const float dx = q.d[0], dy = q.d[1], dz = q.d[2], dw = q.d[3];
    return {
        2.0f * (rw * dx - dw * rx + ry * dz - rz * dy),
        2.0f * (rw * dy - dw * ry + rz * dx - rx * dz),
        2.0f * (rw * dz - dw * rz + rx * dy - ry * dx)
    };
}

} // namespace anim
