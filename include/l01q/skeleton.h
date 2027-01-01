#pragma once
// L01Q Skeletal Hierarchy & Forward Kinematics Module (<l01q/skeleton.h>)
//
// Fast topological forward kinematics (world[i] = world[parent[i]] * local[i]) for
// topologically sorted bone arrays (parents[i] < i, root has parents[i] < 0):
//   - Single-skeleton AoS FK: Mat4f (64B), Mat3x4f (48B), DualQuatf (32B) with parent prefetching
//   - Multi-character crowd SoA FK: DualQuatSoA & Mat3x4SoA powered by consteval L01Q SIMD kernels
//     (8-wide AVX2 / 4-wide ARM64 NEON / 4-wide WASM SIMD128 across characters with 0 dependency stalls)
//   - Skinning matrix palette helper: skin[i] = world[i] * inv_bind[i]

#include <l01q/batch.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace l01q::skel {

// ── Compact Cache-Friendly Transform Types ────────────────────────────────────

/// Row-major 4x4 float matrix (64 bytes = 1 cache line).
struct alignas(16) Mat4f {
    float m[16]{};

    static constexpr Mat4f identity() noexcept {
        return {{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f
        }};
    }
};

/// Row-major 3x4 affine matrix (48 bytes; implicit bottom row [0, 0, 0, 1]).
/// Cuts bandwidth by 25% and FMA work by ~44% vs Mat4f.
struct alignas(16) Mat3x4f {
    float m[12]{};

    static constexpr Mat3x4f identity() noexcept {
        return {{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        }};
    }
};

/// Unit Dual Quaternion (32 bytes = 2 bones per cache line; 128-bone rig fits in 4 KB L1d).
/// Real part r = (x, y, z, w), dual part d = (x, y, z, w).
struct alignas(16) DualQuatf {
    float r[4]{};
    float d[4]{};

    static constexpr DualQuatf identity() noexcept {
        return {{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    }
};

// ── Topological Validation ────────────────────────────────────────────────────

/// Returns true iff every bone's parent index precedes it (parents[i] < i and >= -1).
constexpr bool is_topologically_sorted(std::span<const int32_t> parents) noexcept {
    for (std::size_t i = 0; i < parents.size(); ++i) {
        const int32_t p = parents[i];
        if (p < -1 || p >= static_cast<int32_t>(i)) return false;
    }
    return true;
}

/// Returns true iff `parents` is topologically sorted and every LOD bone count in
/// `lod_bone_counts` (e.g. {64, 40, 16} for LOD0/LOD1/LOD2) is a valid prefix of `parents`.
constexpr bool is_lod_prefix_valid(
    std::span<const int32_t> parents,
    std::span<const std::size_t> lod_bone_counts) noexcept {
    if (!is_topologically_sorted(parents)) return false;
    std::size_t prev = parents.size();
    for (std::size_t count : lod_bone_counts) {
        if (count > prev) return false;
        prev = count;
    }
    return true;
}

// ── Low-Level Transform Multiplies (auto-vectorize to 4-wide FMA) ─────────────

[[gnu::always_inline]] inline void mul_mat4(
    const Mat4f& __restrict a, const Mat4f& __restrict b, Mat4f& __restrict out) noexcept {
    for (int r = 0; r < 4; ++r) {
        const float a0 = a.m[r * 4 + 0];
        const float a1 = a.m[r * 4 + 1];
        const float a2 = a.m[r * 4 + 2];
        const float a3 = a.m[r * 4 + 3];
        for (int c = 0; c < 4; ++c) {
            out.m[r * 4 + c] = a0 * b.m[0 + c] + a1 * b.m[4 + c] + a2 * b.m[8 + c] + a3 * b.m[12 + c];
        }
    }
}

[[gnu::always_inline]] inline void mul_mat3x4(
    const Mat3x4f& __restrict a, const Mat3x4f& __restrict b, Mat3x4f& __restrict out) noexcept {
    for (int r = 0; r < 3; ++r) {
        const float a0 = a.m[r * 4 + 0];
        const float a1 = a.m[r * 4 + 1];
        const float a2 = a.m[r * 4 + 2];
        const float a3 = a.m[r * 4 + 3];
        out.m[r * 4 + 0] = a0 * b.m[0] + a1 * b.m[4] + a2 * b.m[8];
        out.m[r * 4 + 1] = a0 * b.m[1] + a1 * b.m[5] + a2 * b.m[9];
        out.m[r * 4 + 2] = a0 * b.m[2] + a1 * b.m[6] + a2 * b.m[10];
        out.m[r * 4 + 3] = a0 * b.m[3] + a1 * b.m[7] + a2 * b.m[11] + a3;
    }
}

[[gnu::always_inline]] inline void mul_dq(
    const DualQuatf& __restrict a, const DualQuatf& __restrict b, DualQuatf& __restrict out) noexcept {
    const float arx = a.r[0], ary = a.r[1], arz = a.r[2], arw = a.r[3];
    const float adx = a.d[0], ady = a.d[1], adz = a.d[2], adw = a.d[3];
    const float brx = b.r[0], bry = b.r[1], brz = b.r[2], brw = b.r[3];
    const float bdx = b.d[0], bdy = b.d[1], bdz = b.d[2], bdw = b.d[3];

    out.r[0] = arw * brx + arx * brw + ary * brz - arz * bry;
    out.r[1] = arw * bry - arx * brz + ary * brw + arz * brx;
    out.r[2] = arw * brz + arx * bry - ary * brx + arz * brw;
    out.r[3] = arw * brw - arx * brx - ary * bry - arz * brz;

    const float d1x = arw * bdx + arx * bdw + ary * bdz - arz * bdy;
    const float d1y = arw * bdy - arx * bdz + ary * bdw + arz * bdx;
    const float d1z = arw * bdz + arx * bdy - ary * bdx + arz * bdw;
    const float d1w = arw * bdw - arx * bdx - ary * bdy - arz * bdz;

    const float d2x = adw * brx + adx * brw + ady * brz - adz * bry;
    const float d2y = adw * bry - adx * brz + ady * brw + adz * brx;
    const float d2z = adw * brz + adx * bry - ady * brx + adz * brw;
    const float d2w = adw * brw - adx * brx - ady * bry - adz * brz;

    out.d[0] = d1x + d2x;
    out.d[1] = d1y + d2y;
    out.d[2] = d1z + d2z;
    out.d[3] = d1w + d2w;
}

// ── Single-Skeleton Topological Forward Kinematics (AoS) ──────────────────────

/// Evaluates world-space Mat4f transforms for a topologically sorted skeleton (parents[i] < i).
inline void eval_fk_mat4(
    std::span<const Mat4f> local,
    std::span<Mat4f> world,
    std::span<const int32_t> parents) noexcept {
    const std::size_t n = parents.size();
    const Mat4f* __restrict loc = local.data();
    Mat4f* __restrict wrd = world.data();
    const int32_t* __restrict par = parents.data();

    for (std::size_t i = 0; i < n; ++i) {
        if (i + 2 < n) {
            const int32_t p2 = par[i + 2];
            if (p2 >= 0) __builtin_prefetch(&wrd[p2], 0, 3);
        }
        const int32_t p = par[i];
        if (p < 0) wrd[i] = loc[i];
        else mul_mat4(wrd[p], loc[i], wrd[i]);
    }
}

/// Evaluates world-space Mat3x4f affine transforms for a topologically sorted skeleton.
inline void eval_fk_mat3x4(
    std::span<const Mat3x4f> local,
    std::span<Mat3x4f> world,
    std::span<const int32_t> parents) noexcept {
    const std::size_t n = parents.size();
    const Mat3x4f* __restrict loc = local.data();
    Mat3x4f* __restrict wrd = world.data();
    const int32_t* __restrict par = parents.data();

    for (std::size_t i = 0; i < n; ++i) {
        if (i + 2 < n) {
            const int32_t p2 = par[i + 2];
            if (p2 >= 0) __builtin_prefetch(&wrd[p2], 0, 3);
        }
        const int32_t p = par[i];
        if (p < 0) wrd[i] = loc[i];
        else mul_mat3x4(wrd[p], loc[i], wrd[i]);
    }
}

/// Evaluates world-space DualQuatf transforms for a topologically sorted skeleton.
inline void eval_fk_dq(
    std::span<const DualQuatf> local,
    std::span<DualQuatf> world,
    std::span<const int32_t> parents) noexcept {
    const std::size_t n = parents.size();
    const DualQuatf* __restrict loc = local.data();
    DualQuatf* __restrict wrd = world.data();
    const int32_t* __restrict par = parents.data();

    for (std::size_t i = 0; i < n; ++i) {
        if (i + 2 < n) {
            const int32_t p2 = par[i + 2];
            if (p2 >= 0) __builtin_prefetch(&wrd[p2], 0, 3);
        }
        const int32_t p = par[i];
        if (p < 0) wrd[i] = loc[i];
        else mul_dq(wrd[p], loc[i], wrd[i]);
    }
}

// ── Skinning Matrix Palette Helpers (skin[i] = world[i] * inv_bind[i]) ────────

inline void compute_skin_mat4(
    std::span<const Mat4f> world,
    std::span<const Mat4f> inv_bind,
    std::span<Mat4f> skin_out) noexcept {
    const std::size_t n = world.size();
    for (std::size_t i = 0; i < n; ++i) {
        mul_mat4(world[i], inv_bind[i], skin_out[i]);
    }
}

inline void compute_skin_mat3x4(
    std::span<const Mat3x4f> world,
    std::span<const Mat3x4f> inv_bind,
    std::span<Mat3x4f> skin_out) noexcept {
    const std::size_t n = world.size();
    for (std::size_t i = 0; i < n; ++i) {
        mul_mat3x4(world[i], inv_bind[i], skin_out[i]);
    }
}

// ── Multi-Character Crowd Batched FK (SoA across characters via L01Q SIMD) ────
// Each plane pointer has layout: plane[bone_idx * stride + char_idx], where
// stride >= num_chars (recommended: multiple of 8 for AVX2 / 4 for NEON & WASM).

#if L01Q_HAS_ANIM

struct DualQuatSoA {
    float* rx = nullptr;
    float* ry = nullptr;
    float* rz = nullptr;
    float* rw = nullptr;
    float* dx = nullptr;
    float* dy = nullptr;
    float* dz = nullptr;
    float* dw = nullptr;
    std::size_t stride = 0;
};

struct ConstDualQuatSoA {
    const float* rx = nullptr;
    const float* ry = nullptr;
    const float* rz = nullptr;
    const float* rw = nullptr;
    const float* dx = nullptr;
    const float* dy = nullptr;
    const float* dz = nullptr;
    const float* dw = nullptr;
    std::size_t stride = 0;
};

namespace detail {
inline constexpr auto kDqMulSoa = l01q::compile<R"(
fn dq_mul_soa(inp: in_rec, out: out_rec) {
    let a = dq(vec4(inp.arx, inp.ary, inp.arz, inp.arw), vec4(inp.adx, inp.ady, inp.adz, inp.adw));
    let b = dq(vec4(inp.brx, inp.bry, inp.brz, inp.brw), vec4(inp.bdx, inp.bdy, inp.bdz, inp.bdw));
    let c = dq_mul(a, b);
    out.rx = c.real.x; out.ry = c.real.y; out.rz = c.real.z; out.rw = c.real.w;
    out.dx = c.dual.x; out.dy = c.dual.y; out.dz = c.dual.z; out.dw = c.dual.w;
}
)">();
} // namespace detail

/// Evaluates topological Dual Quaternion FK across `num_chars` characters simultaneously
/// using L01Q's auto-vectorized SoA kernel (8-wide AVX2, 4-wide NEON, 4-wide WASM SIMD128).
template <typename VecT = l01q::SimdF32>
inline void eval_fk_dq_crowd(
    const ConstDualQuatSoA& local,
    const DualQuatSoA& world,
    std::span<const int32_t> parents,
    int num_chars) noexcept {
    const std::size_t n_bones = parents.size();
    const std::size_t copy_bytes = static_cast<std::size_t>(num_chars) * sizeof(float);
    for (std::size_t i = 0; i < n_bones; ++i) {
        const std::size_t lo = i * local.stride;
        const std::size_t wo = i * world.stride;
        const int32_t p = parents[i];
        if (p < 0) {
            std::memcpy(world.rx + wo, local.rx + lo, copy_bytes);
            std::memcpy(world.ry + wo, local.ry + lo, copy_bytes);
            std::memcpy(world.rz + wo, local.rz + lo, copy_bytes);
            std::memcpy(world.rw + wo, local.rw + lo, copy_bytes);
            std::memcpy(world.dx + wo, local.dx + lo, copy_bytes);
            std::memcpy(world.dy + wo, local.dy + lo, copy_bytes);
            std::memcpy(world.dz + wo, local.dz + lo, copy_bytes);
            std::memcpy(world.dw + wo, local.dw + lo, copy_bytes);
        } else {
            const std::size_t po = static_cast<std::size_t>(p) * world.stride;
            l01q::run_soa<VecT>(
                detail::kDqMulSoa, num_chars,
                l01q::soa_fields(
                    l01q::soa_in<"arx">(world.rx + po), l01q::soa_in<"ary">(world.ry + po),
                    l01q::soa_in<"arz">(world.rz + po), l01q::soa_in<"arw">(world.rw + po),
                    l01q::soa_in<"adx">(world.dx + po), l01q::soa_in<"ady">(world.dy + po),
                    l01q::soa_in<"adz">(world.dz + po), l01q::soa_in<"adw">(world.dw + po),
                    l01q::soa_in<"brx">(local.rx + lo), l01q::soa_in<"bry">(local.ry + lo),
                    l01q::soa_in<"brz">(local.rz + lo), l01q::soa_in<"brw">(local.rw + lo),
                    l01q::soa_in<"bdx">(local.dx + lo), l01q::soa_in<"bdy">(local.dy + lo),
                    l01q::soa_in<"bdz">(local.dz + lo), l01q::soa_in<"bdw">(local.dw + lo)),
                l01q::soa_fields(
                    l01q::soa_out<"rx">(world.rx + wo), l01q::soa_out<"ry">(world.ry + wo),
                    l01q::soa_out<"rz">(world.rz + wo), l01q::soa_out<"rw">(world.rw + wo),
                    l01q::soa_out<"dx">(world.dx + wo), l01q::soa_out<"dy">(world.dy + wo),
                    l01q::soa_out<"dz">(world.dz + wo), l01q::soa_out<"dw">(world.dw + wo)));
        }
    }
}

/// Prefix-truncated LOD + Update-Rate Optimization (URO) wrapper over `eval_fk_dq_crowd`.
/// - `lod_bone_count`: evaluates only bones `0..lod_bone_count-1` (requires prefix-ordered LOD rig).
/// - `char_offset` / `num_chars`: optionally updates a sub-slice of a crowd bucket per frame (URO).
template <typename VecT = l01q::SimdF32>
inline void eval_fk_dq_crowd_lod(
    const ConstDualQuatSoA& local,
    const DualQuatSoA& world,
    std::span<const int32_t> parents,
    std::size_t lod_bone_count,
    int num_chars,
    int char_offset = 0) noexcept {
    if (lod_bone_count == 0 || num_chars <= 0) return;
    const std::size_t clamped = lod_bone_count < parents.size() ? lod_bone_count : parents.size();
    const std::size_t off = static_cast<std::size_t>(char_offset);
    const ConstDualQuatSoA loc_slice{
        local.rx + off, local.ry + off, local.rz + off, local.rw + off,
        local.dx + off, local.dy + off, local.dz + off, local.dw + off, local.stride
    };
    const DualQuatSoA wrd_slice{
        world.rx + off, world.ry + off, world.rz + off, world.rw + off,
        world.dx + off, world.dy + off, world.dz + off, world.dw + off, world.stride
    };
    eval_fk_dq_crowd<VecT>(loc_slice, wrd_slice, parents.first(clamped), num_chars);
}

#endif // L01Q_HAS_ANIM

// ── FABRIK Inverse Kinematics (Single-Chain AoS & Multi-Character Crowd SoA) ─

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

/// Single-chain FABRIK (Forward And Backward Reaching Inverse Kinematics).
/// - `joints` has length N >= 2 (`joints[0]` stays pinned as the root; `joints[N-1]` reaches `target`).
/// - `bone_lengths` has length N - 1 (`bone_lengths[i]` = distance between `joints[i]` and `joints[i+1]`).
/// - Runs `iterations` fixed passes (typically 4..6) with zero heap allocations and NaN-safe normalization.
inline void solve_fabrik(
    std::span<Vec3f> joints,
    std::span<const float> bone_lengths,
    Vec3f target,
    int iterations = 4) noexcept {
    const std::size_t n = joints.size();
    if (n < 2 || bone_lengths.size() < n - 1) return;

    auto pull = [](Vec3f p, Vec3f anchor, float len) noexcept -> Vec3f {
        const float dx = p.x - anchor.x;
        const float dy = p.y - anchor.y;
        const float dz = p.z - anchor.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float inv = (d2 > 1e-12f) ? (len / std::sqrt(d2)) : 0.0f;
        return {anchor.x + dx * inv, anchor.y + dy * inv, anchor.z + dz * inv};
    };

    for (int it = 0; it < iterations; ++it) {
        // Forward reaching (tip -> joint 1; joint 0 stays pinned at root)
        joints[n - 1] = target;
        for (std::size_t i = n - 2; i >= 1; --i) {
            joints[i] = pull(joints[i], joints[i + 1], bone_lengths[i]);
        }
        // Backward reaching (root -> tip)
        for (std::size_t i = 1; i < n; ++i) {
            joints[i] = pull(joints[i], joints[i - 1], bone_lengths[i - 1]);
        }
    }
}

#if L01Q_HAS_LINALG

/// SoA 3D joint positions for crowd IK: `x[joint_idx * stride + char_idx]`.
struct Vec3SoA {
    float* x = nullptr;
    float* y = nullptr;
    float* z = nullptr;
    std::size_t stride = 0;
};

/// SoA per-character IK targets: `x[char_idx]`, `y[char_idx]`, `z[char_idx]`.
struct ConstTargetSoA {
    const float* x = nullptr;
    const float* y = nullptr;
    const float* z = nullptr;
};

namespace detail {
inline constexpr auto kFabrikStepSoa = l01q::compile<R"(
fn fabrik_step(inp: in_rec, out: out_rec, len: f64) {
    let d = vec3(inp.px - inp.ax, inp.py - inp.ay, inp.pz - inp.az);
    let n = normalize(d);
    out.ox = inp.ax + n.x * len;
    out.oy = inp.ay + n.y * len;
    out.oz = inp.az + n.z * len;
}
)">();
} // namespace detail

/// Multi-character crowd SIMD FABRIK solver.
/// Solves `num_chars` completely independent IK targets in parallel across SIMD lanes
/// (8-wide AVX2, 4-wide ARM64 NEON, 4-wide WASM SIMD128) with zero allocations.
/// - `joints`: N joints in SoA layout (`plane[joint_idx * stride + char_idx]`), `joints[0]` stays pinned.
/// - `bone_lengths`: N - 1 segment lengths shared by the rig.
/// - `targets`: per-character target positions (`targets.x[char_idx]`, etc.).
template <typename VecT = l01q::SimdF32>
inline void solve_fabrik_crowd(
    const Vec3SoA& joints,
    std::size_t num_joints,
    std::span<const float> bone_lengths,
    const ConstTargetSoA& targets,
    int num_chars,
    int iterations = 4) noexcept {
    if (num_joints < 2 || bone_lengths.size() < num_joints - 1 || num_chars <= 0) return;

    const std::size_t stride = joints.stride;
    const std::size_t copy_bytes = static_cast<std::size_t>(num_chars) * sizeof(float);
    const std::size_t tip_off = (num_joints - 1) * stride;

    auto step = [&](std::size_t p_off, std::size_t a_off, float len) noexcept {
        l01q::run_soa<VecT>(
            detail::kFabrikStepSoa, num_chars,
            l01q::soa_fields(
                l01q::soa_in<"px">(joints.x + p_off), l01q::soa_in<"py">(joints.y + p_off), l01q::soa_in<"pz">(joints.z + p_off),
                l01q::soa_in<"ax">(joints.x + a_off), l01q::soa_in<"ay">(joints.y + a_off), l01q::soa_in<"az">(joints.z + a_off)),
            l01q::soa_fields(
                l01q::soa_out<"ox">(joints.x + p_off), l01q::soa_out<"oy">(joints.y + p_off), l01q::soa_out<"oz">(joints.z + p_off)),
            static_cast<double>(len));
    };

    for (int it = 0; it < iterations; ++it) {
        // Forward reaching: snap tip to each character's independent target, pull joints N-2..1
        std::memcpy(joints.x + tip_off, targets.x, copy_bytes);
        std::memcpy(joints.y + tip_off, targets.y, copy_bytes);
        std::memcpy(joints.z + tip_off, targets.z, copy_bytes);
        for (std::size_t i = num_joints - 2; i >= 1; --i) {
            step(i * stride, (i + 1) * stride, bone_lengths[i]);
        }
        // Backward reaching: pull joints 1..N-1 from pinned root (joint 0)
        for (std::size_t i = 1; i < num_joints; ++i) {
            step(i * stride, (i - 1) * stride, bone_lengths[i - 1]);
        }
    }
}

// ── PBD / Verlet Crowd Ragdoll Physics (Zero-Branch SIMD via L01Q) ────────────

struct DistConstraint {
    uint16_t a = 0;
    uint16_t b = 0;
    float rest_len = 0.0f;
};

/// SoA particle buffers for crowd PBD/Verlet ragdolls: `plane[particle_idx * stride + char_idx]`.
/// `gy` holds the per-particle terrain/floor height beneath each particle.
struct RagdollSoA {
    float* x  = nullptr;
    float* y  = nullptr;
    float* z  = nullptr;
    float* px = nullptr;
    float* py = nullptr;
    float* pz = nullptr;
    const float* gy = nullptr;
    std::size_t stride = 0;
};

namespace detail {
inline constexpr auto kVerletStepSoa = l01q::compile<R"(
fn verlet_step(inp: in_rec, out: out_rec, damp: f64, g_dt2: f64, ground_damp: f64) {
    let vx = (inp.x - inp.px) * damp;
    let vy = (inp.y - inp.py) * damp + g_dt2;
    let vz = (inp.z - inp.pz) * damp;
    let nx = inp.x + vx;
    let ny = inp.y + vy;
    let nz = inp.z + vz;
    let hit = ny < inp.gy;
    out.ox  = nx;
    out.oy  = if hit { inp.gy } else { ny };
    out.oz  = nz;
    out.opx = if hit { nx - vx * ground_damp } else { inp.x };
    out.opy = if hit { inp.gy } else { inp.y };
    out.opz = if hit { nz - vz * ground_damp } else { inp.z };
}
)">();

inline constexpr auto kDistConstraintSoa = l01q::compile<R"(
fn dist_constraint(inp: in_rec, out: out_rec, rest_len: f64) {
    let d = vec3(inp.bx - inp.ax, inp.by - inp.ay, inp.bz - inp.az);
    let dist = max(length(d), 1e-6);
    let diff = ((dist - rest_len) * 0.5) / dist;
    out.oax = inp.ax + d.x * diff;
    out.oay = inp.ay + d.y * diff;
    out.oaz = inp.az + d.z * diff;
    out.obx = inp.bx - d.x * diff;
    out.oby = inp.by - d.y * diff;
    out.obz = inp.bz - d.z * diff;
}
)">();
} // namespace detail

/// Advances `num_chars` independent Verlet/PBD ragdolls in parallel across SIMD lanes
/// (8-wide AVX2, 4-wide ARM64 NEON, 4-wide WASM SIMD128) with zero branches & zero allocations.
template <typename VecT = l01q::SimdF32>
inline void step_ragdoll_crowd(
    const RagdollSoA& rag,
    std::size_t num_particles,
    std::span<const DistConstraint> constraints,
    int num_chars,
    float dt,
    float gravity = -9.81f,
    float damp = 0.992f,
    float ground_damp = 0.45f,
    int iterations = 4) noexcept {
    if (num_particles == 0 || num_chars <= 0) return;

    const std::size_t stride = rag.stride;
    const double g_dt2 = static_cast<double>(gravity * dt * dt);

    // 1. Branchless Verlet integration + terrain collision + tangential ground friction
    for (std::size_t p = 0; p < num_particles; ++p) {
        const std::size_t off = p * stride;
        l01q::run_soa<VecT>(
            detail::kVerletStepSoa, num_chars,
            l01q::soa_fields(
                l01q::soa_in<"x">(rag.x + off),   l01q::soa_in<"y">(rag.y + off),   l01q::soa_in<"z">(rag.z + off),
                l01q::soa_in<"px">(rag.px + off), l01q::soa_in<"py">(rag.py + off), l01q::soa_in<"pz">(rag.pz + off),
                l01q::soa_in<"gy">(rag.gy + off)),
            l01q::soa_fields(
                l01q::soa_out<"ox">(rag.x + off),   l01q::soa_out<"oy">(rag.y + off),   l01q::soa_out<"oz">(rag.z + off),
                l01q::soa_out<"opx">(rag.px + off), l01q::soa_out<"opy">(rag.py + off), l01q::soa_out<"opz">(rag.pz + off)),
            static_cast<double>(damp), g_dt2, static_cast<double>(ground_damp));
    }

    // 2. PBD distance constraint relaxation (bone lengths + torso cross-braces)
    for (int it = 0; it < iterations; ++it) {
        for (const auto& con : constraints) {
            const std::size_t ao = static_cast<std::size_t>(con.a) * stride;
            const std::size_t bo = static_cast<std::size_t>(con.b) * stride;
            l01q::run_soa<VecT>(
                detail::kDistConstraintSoa, num_chars,
                l01q::soa_fields(
                    l01q::soa_in<"ax">(rag.x + ao), l01q::soa_in<"ay">(rag.y + ao), l01q::soa_in<"az">(rag.z + ao),
                    l01q::soa_in<"bx">(rag.x + bo), l01q::soa_in<"by">(rag.y + bo), l01q::soa_in<"bz">(rag.z + bo)),
                l01q::soa_fields(
                    l01q::soa_out<"oax">(rag.x + ao), l01q::soa_out<"oay">(rag.y + ao), l01q::soa_out<"oaz">(rag.z + ao),
                    l01q::soa_out<"obx">(rag.x + bo), l01q::soa_out<"oby">(rag.y + bo), l01q::soa_out<"obz">(rag.z + bo)),
                static_cast<double>(con.rest_len));
        }
    }
}

#endif // L01Q_HAS_LINALG

} // namespace l01q::skel
