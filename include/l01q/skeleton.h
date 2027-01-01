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

#endif // L01Q_HAS_ANIM

} // namespace l01q::skel
