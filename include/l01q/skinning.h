#pragma once
// L01Q Skeletal Mesh Skinning Module (<l01q/skinning.h>)
//
// Modular, optional skinning routines built on <l01q/skeleton.h>:
//   - L01Q consteval SIMD 2-bone Dual-Quaternion Skinning (DQS): `skin_dqs_2bone_soa<SimdF32>`
//     (8 vertices/AVX2, 4/ARM64 NEON, 4/WASM SIMD128 — zero candy-wrapper twist collapse)
//   - Indexed 4-bone CPU Dual-Quaternion Skinning (`skin_dqs_4bone`) & Linear Blend Skinning (`skin_lbs_4bone`)
//   - GPU RGBA32F Dual-Quaternion bone palette packer (`pack_dq_palette_rgba32f`) for WebGL2 / Vulkan / GL

#include <l01q/skeleton.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace l01q::skin {

// ── Indexed 4-Bone Vertex Format ──────────────────────────────────────────────

struct SkinVertex {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
    uint16_t bone[4]{0, 0, 0, 0};
    float weight[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

struct SkinnedPosNorm {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float nx = 0.0f, ny = 1.0f, nz = 0.0f;
};

// ── 1. Indexed 4-Bone Linear Blend Skinning (LBS, Mat3x4f palette) ────────────

inline void skin_lbs_4bone(
    std::span<const SkinVertex> verts,
    std::span<const skel::Mat3x4f> skin_palette,
    std::span<SkinnedPosNorm> out) noexcept {
    const std::size_t n = verts.size();
    const skel::Mat3x4f* __restrict pal = skin_palette.data();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& v = verts[i];
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float w = v.weight[k];
            if (w <= 0.0f) continue;
            const auto& m = pal[v.bone[k]].m;
            px += w * (m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3]);
            py += w * (m[4] * v.x + m[5] * v.y + m[6] * v.z + m[7]);
            pz += w * (m[8] * v.x + m[9] * v.y + m[10] * v.z + m[11]);
            nx += w * (m[0] * v.nx + m[1] * v.ny + m[2] * v.nz);
            ny += w * (m[4] * v.nx + m[5] * v.ny + m[6] * v.nz);
            nz += w * (m[8] * v.nx + m[9] * v.ny + m[10] * v.nz);
        }
        const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        const float inv = (nl > 1e-6f) ? (1.0f / nl) : 1.0f;
        out[i] = {px, py, pz, nx * inv, ny * inv, nz * inv};
    }
}

// ── 2. Indexed 4-Bone Dual-Quaternion Skinning (DQS, DualQuatf palette) ───────

inline void skin_dqs_4bone(
    std::span<const SkinVertex> verts,
    std::span<const skel::DualQuatf> dq_palette,
    std::span<SkinnedPosNorm> out) noexcept {
    const std::size_t n = verts.size();
    const skel::DualQuatf* __restrict pal = dq_palette.data();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& v = verts[i];
        const auto& q0 = pal[v.bone[0]];
        float rx = q0.r[0] * v.weight[0], ry = q0.r[1] * v.weight[0], rz = q0.r[2] * v.weight[0], rw = q0.r[3] * v.weight[0];
        float dx = q0.d[0] * v.weight[0], dy = q0.d[1] * v.weight[0], dz = q0.d[2] * v.weight[0], dw = q0.d[3] * v.weight[0];

        for (int k = 1; k < 4; ++k) {
            const float w = v.weight[k];
            if (w <= 0.0f) continue;
            const auto& qk = pal[v.bone[k]];
            // Antipodality check (shortest-arc hemisphere alignment)
            const float dp = q0.r[0] * qk.r[0] + q0.r[1] * qk.r[1] + q0.r[2] * qk.r[2] + q0.r[3] * qk.r[3];
            const float sw = (dp < 0.0f) ? -w : w;
            rx += qk.r[0] * sw; ry += qk.r[1] * sw; rz += qk.r[2] * sw; rw += qk.r[3] * sw;
            dx += qk.d[0] * sw; dy += qk.d[1] * sw; dz += qk.d[2] * sw; dw += qk.d[3] * sw;
        }

        const float len2 = rx * rx + ry * ry + rz * rz + rw * rw;
        const float inv = (len2 > 1e-12f) ? (1.0f / std::sqrt(len2)) : 1.0f;
        rx *= inv; ry *= inv; rz *= inv; rw *= inv;
        dx *= inv; dy *= inv; dz *= inv; dw *= inv;

        // Rotate vertex & normal by real quat r
        const float tx = 2.0f * (ry * v.z - rz * v.y);
        const float ty = 2.0f * (rz * v.x - rx * v.z);
        const float tz = 2.0f * (rx * v.y - ry * v.x);
        const float rpx = v.x + rw * tx + (ry * tz - rz * ty);
        const float rpy = v.y + rw * ty + (rz * tx - rx * tz);
        const float rpz = v.z + rw * tz + (rx * ty - ry * tx);

        // Translation from dual part: 2 * (rw*d.xyz - dw*r.xyz + cross(r.xyz, d.xyz))
        const float tr_x = 2.0f * (rw * dx - dw * rx + (ry * dz - rz * dy));
        const float tr_y = 2.0f * (rw * dy - dw * ry + (rz * dx - rx * dz));
        const float tr_z = 2.0f * (rw * dz - dw * rz + (rx * dy - ry * dx));

        const float ntx = 2.0f * (ry * v.nz - rz * v.ny);
        const float nty = 2.0f * (rz * v.nx - rx * v.nz);
        const float ntz = 2.0f * (rx * v.ny - ry * v.nx);
        const float rnx = v.nx + rw * ntx + (ry * ntz - rz * nty);
        const float rny = v.ny + rw * nty + (rz * ntx - rx * ntz);
        const float rnz = v.nz + rw * ntz + (rx * nty - ry * ntx);

        out[i] = {rpx + tr_x, rpy + tr_y, rpz + tr_z, rnx, rny, rnz};
    }
}

// ── 3. L01Q Consteval SIMD 2-Bone Dual-Quaternion Skinning (SoA) ──────────────

#if L01Q_HAS_ANIM

struct SkinDqs2SoAIn {
    const float* vx = nullptr; const float* vy = nullptr; const float* vz = nullptr;
    const float* arx = nullptr; const float* ary = nullptr; const float* arz = nullptr; const float* arw = nullptr;
    const float* adx = nullptr; const float* ady = nullptr; const float* adz = nullptr; const float* adw = nullptr;
    const float* brx = nullptr; const float* bry = nullptr; const float* brz = nullptr; const float* brw = nullptr;
    const float* bdx = nullptr; const float* bdy = nullptr; const float* bdz = nullptr; const float* bdw = nullptr;
    const float* w1  = nullptr; // blend weight for bone B (bone A weight = 1 - w1)
};

struct SkinPosSoAOut {
    float* ox = nullptr;
    float* oy = nullptr;
    float* oz = nullptr;
};

namespace detail {
inline constexpr auto kSkinDqs2Soa = l01q::compile<R"(
fn skin_dqs2_soa(inp: in_rec, out: out_rec) {
    let qa = dq(vec4(inp.arx, inp.ary, inp.arz, inp.arw), vec4(inp.adx, inp.ady, inp.adz, inp.adw));
    let qb = dq(vec4(inp.brx, inp.bry, inp.brz, inp.brw), vec4(inp.bdx, inp.bdy, inp.bdz, inp.bdw));
    let q  = dq_blend(qa, qb, inp.w1);
    let p  = dq_transform(q, vec3(inp.vx, inp.vy, inp.vz));
    out.ox = p.x; out.oy = p.y; out.oz = p.z;
}
)">();
static_assert(l01q::audit(kSkinDqs2Soa).branches == 0 && l01q::audit(kSkinDqs2Soa).idivs == 0);
} // namespace detail

/// Zero-branch L01Q SIMD 2-bone Dual-Quaternion Skinning across `num_verts` vertices
/// (8-wide AVX2, 4-wide ARM64 NEON, 4-wide WASM SIMD128).
template <typename VecT = l01q::SimdF32>
inline void skin_dqs_2bone_soa(
    const SkinDqs2SoAIn& in,
    const SkinPosSoAOut& out,
    int num_verts) noexcept {
    if (num_verts <= 0) return;
    l01q::run_soa<VecT>(
        detail::kSkinDqs2Soa, num_verts,
        l01q::soa_fields(
            l01q::soa_in<"vx">(in.vx),   l01q::soa_in<"vy">(in.vy),   l01q::soa_in<"vz">(in.vz),
            l01q::soa_in<"arx">(in.arx), l01q::soa_in<"ary">(in.ary), l01q::soa_in<"arz">(in.arz), l01q::soa_in<"arw">(in.arw),
            l01q::soa_in<"adx">(in.adx), l01q::soa_in<"ady">(in.ady), l01q::soa_in<"adz">(in.adz), l01q::soa_in<"adw">(in.adw),
            l01q::soa_in<"brx">(in.brx), l01q::soa_in<"bry">(in.bry), l01q::soa_in<"brz">(in.brz), l01q::soa_in<"brw">(in.brw),
            l01q::soa_in<"bdx">(in.bdx), l01q::soa_in<"bdy">(in.bdy), l01q::soa_in<"bdz">(in.bdz), l01q::soa_in<"bdw">(in.bdw),
            l01q::soa_in<"w1">(in.w1)),
        l01q::soa_fields(
            l01q::soa_out<"ox">(out.ox), l01q::soa_out<"oy">(out.oy), l01q::soa_out<"oz">(out.oz)));
}

#endif // L01Q_HAS_ANIM

// ── 4. GPU RGBA32F Bone Palette Packer (2 RGBA32F texels per DualQuatf) ───────

/// Packs `dq_palette` into `out_rgba32f` (requires >= dq_palette.size() * 8 floats):
///   texel 2*b + 0 = (rx, ry, rz, rw), texel 2*b + 1 = (dx, dy, dz, dw).
inline void pack_dq_palette_rgba32f(
    std::span<const skel::DualQuatf> dq_palette,
    std::span<float> out_rgba32f) noexcept {
    const std::size_t n = dq_palette.size();
    float* __restrict dst = out_rgba32f.data();
    for (std::size_t b = 0; b < n; ++b) {
        const auto& q = dq_palette[b];
        dst[b * 8 + 0] = q.r[0]; dst[b * 8 + 1] = q.r[1]; dst[b * 8 + 2] = q.r[2]; dst[b * 8 + 3] = q.r[3];
        dst[b * 8 + 4] = q.d[0]; dst[b * 8 + 5] = q.d[1]; dst[b * 8 + 6] = q.d[2]; dst[b * 8 + 7] = q.d[3];
    }
}

} // namespace l01q::skin
