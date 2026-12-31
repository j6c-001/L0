#pragma once

#include "bvh.h"

#include <l01q/l01q.h>
#include <l01q/batch.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace anim {

// =============================================================================
// 1. Consteval-compiled L01Q Animation Kernels (Zero branches, zero hardware idiv)
// =============================================================================

/// Branchless 3-channel translation LERP (executes 8-wide in AVX2 SimdF32).
constexpr auto kVec3Lerp = l01q::compile<R"(
    fn vec3_lerp(v: in_rec, alpha: f64, out: out_rec) -> u64 {
        let om = 1.0 - alpha;
        out.x = om * v.ax + alpha * v.bx;
        out.y = om * v.ay + alpha * v.by;
        out.z = om * v.az + alpha * v.bz;
        return 0;
    }
)">();

/// Branchless shortest-path quaternion NLERP using fast_rsqrt (8-wide AVX2 SimdF32).
constexpr auto kQuatNlerp = l01q::compile<R"(
    fn quat_nlerp(q: in_rec, alpha: f64, out: out_rec) -> u64 {
        let dot = q.ax * q.bx + q.ay * q.by + q.az * q.bz + q.aw * q.bw;
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        let om = 1.0 - alpha;
        let x = om * q.ax + alpha * (sign * q.bx);
        let y = om * q.ay + alpha * (sign * q.by);
        let z = om * q.az + alpha * (sign * q.bz);
        let w = om * q.aw + alpha * (sign * q.bw);
        let len2 = x * x + y * y + z * z + w * w;
        let inv = fast_rsqrt(max(len2, 1e-12));
        out.x = x * inv;
        out.y = y * inv;
        out.z = z * inv;
        out.w = w * inv;
        return 0;
    }
)">();

/// Branchless quaternion multiplication for Forward Kinematics: world_q = parent_q * local_q.
constexpr auto kQuatMul = l01q::compile<R"(
    fn quat_mul(q: in_rec, out: out_rec) -> u64 {
        out.x = q.aw * q.bx + q.ax * q.bw + q.ay * q.bz - q.az * q.by;
        out.y = q.aw * q.by - q.ax * q.bz + q.ay * q.bw + q.az * q.bx;
        out.z = q.aw * q.bz + q.ax * q.by - q.ay * q.bx + q.az * q.bw;
        out.w = q.aw * q.bw - q.ax * q.bx - q.ay * q.by - q.az * q.bz;
        return 0;
    }
)">();

/// Branchless vector rotation + translation for Forward Kinematics:
/// world_p = parent_p + rotate(parent_q, local_p)
constexpr auto kQuatRotateAdd = l01q::compile<R"(
    fn quat_rotate_add(t: in_rec, out: out_rec) -> u64 {
        let tx = 2.0 * (t.qy * t.vz - t.qz * t.vy);
        let ty = 2.0 * (t.qz * t.vx - t.qx * t.vz);
        let tz = 2.0 * (t.qx * t.vy - t.qy * t.vx);
        out.x = t.px + t.vx + t.qw * tx + (t.qy * tz - t.qz * ty);
        out.y = t.py + t.vy + t.qw * ty + (t.qz * tx - t.qx * tz);
        out.z = t.pz + t.vz + t.qw * tz + (t.qx * ty - t.qy * tx);
        return 0;
    }
)">();

/// Smallest-three 64-bit quaternion unpacker using L01Q `bitfield` + `fast_sqrt`.
/// Extracts (largest, a, b, c), dequantizes to [-1/sqrt(2), +1/sqrt(2)], reconstructs
/// the dropped largest component, and routes (x, y, z, w) branchlessly into `out`.
constexpr auto kUnpackQuat = l01q::compile<R"(
    bitfield PackedQuat : u64 {
        largest: 2,
        a: 20,
        b: 20,
        c: 20
    }

    fn unpack_quat(raw: u64, out: out_rec) -> u64 {
        let pq = PackedQuat(raw);
        let idx = pq.largest;
        let scale = 1.4142135623730951 / 1048575.0;
        let bias  = -0.7071067811865475;
        let fa = f64(pq.a) * scale + bias;
        let fb = f64(pq.b) * scale + bias;
        let fc = f64(pq.c) * scale + bias;
        let d = fast_sqrt(max(0.0, 1.0 - (fa * fa + fb * fb + fc * fc)));

        let is0 = idx == 0;
        let is1 = idx == 1;
        let is2 = idx == 2;
        let is3 = idx == 3;

        out.x = if is0 { d } else { fa };
        out.y = if is0 { fa } else { if is1 { d } else { fb } };
        out.z = if is0 { fb } else { if is1 { fb } else { if is2 { d } else { fc } } };
        out.w = if is3 { d } else { fc };
        return 0;
    }
)">();

// Compile-time static audits: every animation kernel is strictly branchless & division-free
static_assert(l01q::audit(kVec3Lerp).branches == 0 && l01q::audit(kVec3Lerp).idivs == 0);
static_assert(l01q::audit(kQuatNlerp).branches == 0 && l01q::audit(kQuatNlerp).idivs == 0);
static_assert(l01q::audit(kQuatMul).branches == 0 && l01q::audit(kQuatMul).idivs == 0);
static_assert(l01q::audit(kQuatRotateAdd).branches == 0 && l01q::audit(kQuatRotateAdd).idivs == 0);
static_assert(l01q::audit(kUnpackQuat).branches == 0 && l01q::audit(kUnpackQuat).idivs == 0);

// =============================================================================
// 2. Native 8-Wide AVX2 SimdF32 SoA Dispatchers for the L01Q Kernels
// =============================================================================

inline Quat unpack_quat_l01q(uint64_t raw) noexcept {
    constexpr auto IR = kUnpackQuat.ir;
    std::array<uint64_t, IR.reg_count> r{};
    r[0] = raw;
    l01q::detail::run_straight_line_range<IR, 0>(r, std::make_index_sequence<IR.inst_count>{});
    constexpr int rx = IR.find_out_field("x");
    constexpr int ry = IR.find_out_field("y");
    constexpr int rz = IR.find_out_field("z");
    constexpr int rw = IR.find_out_field("w");
    return {
        static_cast<float>(std::bit_cast<double>(r[rx])),
        static_cast<float>(std::bit_cast<double>(r[ry])),
        static_cast<float>(std::bit_cast<double>(r[rz])),
        static_cast<float>(std::bit_cast<double>(r[rw]))
    };
}

#if defined(__AVX2__) && L01Q_HAS_QUANT_F32

inline void eval_vec3_lerp_f32(
    int count,
    const float* __restrict ax, const float* __restrict ay, const float* __restrict az,
    const float* __restrict bx, const float* __restrict by, const float* __restrict bz,
    float alpha,
    float* __restrict ox, float* __restrict oy, float* __restrict oz) noexcept {
    l01q::run_soa<l01q::SimdF32>(
        kVec3Lerp, count,
        l01q::soa_fields(
            l01q::soa_in<"ax">(ax), l01q::soa_in<"ay">(ay), l01q::soa_in<"az">(az),
            l01q::soa_in<"bx">(bx), l01q::soa_in<"by">(by), l01q::soa_in<"bz">(bz)),
        l01q::soa_fields(
            l01q::soa_out<"x">(ox), l01q::soa_out<"y">(oy), l01q::soa_out<"z">(oz)),
        alpha);
}

inline void eval_quat_nlerp_f32(
    int count,
    const float* __restrict ax, const float* __restrict ay, const float* __restrict az, const float* __restrict aw,
    const float* __restrict bx, const float* __restrict by, const float* __restrict bz, const float* __restrict bw,
    float alpha,
    float* __restrict ox, float* __restrict oy, float* __restrict oz, float* __restrict ow) noexcept {
    l01q::run_soa<l01q::SimdF32>(
        kQuatNlerp, count,
        l01q::soa_fields(
            l01q::soa_in<"ax">(ax), l01q::soa_in<"ay">(ay), l01q::soa_in<"az">(az), l01q::soa_in<"aw">(aw),
            l01q::soa_in<"bx">(bx), l01q::soa_in<"by">(by), l01q::soa_in<"bz">(bz), l01q::soa_in<"bw">(bw)),
        l01q::soa_fields(
            l01q::soa_out<"x">(ox), l01q::soa_out<"y">(oy), l01q::soa_out<"z">(oz), l01q::soa_out<"w">(ow)),
        alpha);
}

inline void eval_quat_mul_f32(
    int count,
    const float* __restrict ax, const float* __restrict ay, const float* __restrict az, const float* __restrict aw,
    const float* __restrict bx, const float* __restrict by, const float* __restrict bz, const float* __restrict bw,
    float* __restrict ox, float* __restrict oy, float* __restrict oz, float* __restrict ow) noexcept {
    l01q::run_soa<l01q::SimdF32>(
        kQuatMul, count,
        l01q::soa_fields(
            l01q::soa_in<"ax">(ax), l01q::soa_in<"ay">(ay), l01q::soa_in<"az">(az), l01q::soa_in<"aw">(aw),
            l01q::soa_in<"bx">(bx), l01q::soa_in<"by">(by), l01q::soa_in<"bz">(bz), l01q::soa_in<"bw">(bw)),
        l01q::soa_fields(
            l01q::soa_out<"x">(ox), l01q::soa_out<"y">(oy), l01q::soa_out<"z">(oz), l01q::soa_out<"w">(ow)));
}

inline void eval_quat_rotate_add_f32(
    int count,
    const float* __restrict px, const float* __restrict py, const float* __restrict pz,
    const float* __restrict qx, const float* __restrict qy, const float* __restrict qz, const float* __restrict qw,
    const float* __restrict vx, const float* __restrict vy, const float* __restrict vz,
    float* __restrict ox, float* __restrict oy, float* __restrict oz) noexcept {
    l01q::run_soa<l01q::SimdF32>(
        kQuatRotateAdd, count,
        l01q::soa_fields(
            l01q::soa_in<"px">(px), l01q::soa_in<"py">(py), l01q::soa_in<"pz">(pz),
            l01q::soa_in<"qx">(qx), l01q::soa_in<"qy">(qy), l01q::soa_in<"qz">(qz), l01q::soa_in<"qw">(qw),
            l01q::soa_in<"vx">(vx), l01q::soa_in<"vy">(vy), l01q::soa_in<"vz">(vz)),
        l01q::soa_fields(
            l01q::soa_out<"x">(ox), l01q::soa_out<"y">(oy), l01q::soa_out<"z">(oz)));
}

#endif

// =============================================================================
// 3. High-Level L01Q Animation Pipeline Operations
// =============================================================================

inline void sample_pose_l01q(const CookedClip& clip, float time_sec, PoseSoA& out) noexcept {
#if defined(__AVX2__) && L01Q_HAS_QUANT_F32
    int f0 = 0, f1 = 0;
    float a = 0.0f;
    frame_bracket(clip, time_sec, f0, f1, a);
    const std::size_t b0 = static_cast<std::size_t>(f0) * static_cast<std::size_t>(clip.stride);
    const std::size_t b1 = static_cast<std::size_t>(f1) * static_cast<std::size_t>(clip.stride);

    eval_vec3_lerp_f32(
        clip.stride,
        clip.tx.data() + b0, clip.ty.data() + b0, clip.tz.data() + b0,
        clip.tx.data() + b1, clip.ty.data() + b1, clip.tz.data() + b1,
        a,
        out.tx.data(), out.ty.data(), out.tz.data());

    eval_quat_nlerp_f32(
        clip.stride,
        clip.qx.data() + b0, clip.qy.data() + b0, clip.qz.data() + b0, clip.qw.data() + b0,
        clip.qx.data() + b1, clip.qy.data() + b1, clip.qz.data() + b1, clip.qw.data() + b1,
        a,
        out.qx.data(), out.qy.data(), out.qz.data(), out.qw.data());
#else
    sample_pose_scalar(clip, time_sec, out);
#endif
}

inline void blend_poses_l01q(const PoseSoA& a, const PoseSoA& b, float weight, PoseSoA& out) noexcept {
#if defined(__AVX2__) && L01Q_HAS_QUANT_F32
    eval_vec3_lerp_f32(
        a.stride,
        a.tx.data(), a.ty.data(), a.tz.data(),
        b.tx.data(), b.ty.data(), b.tz.data(),
        weight,
        out.tx.data(), out.ty.data(), out.tz.data());

    eval_quat_nlerp_f32(
        a.stride,
        a.qx.data(), a.qy.data(), a.qz.data(), a.qw.data(),
        b.qx.data(), b.qy.data(), b.qz.data(), b.qw.data(),
        weight,
        out.qx.data(), out.qy.data(), out.qz.data(), out.qw.data());
#else
    blend_poses_scalar(a, b, weight, out);
#endif
}

inline void compute_fk_crowd_l01q(
    const CrowdPoseSoA& local, const std::vector<int>& parents, CrowdPoseSoA& world) noexcept {
#if defined(__AVX2__) && L01Q_HAS_QUANT_F32
    const int stride = local.char_stride;
    for (int j = 0; j < local.joint_count; ++j) {
        const int p = parents[static_cast<std::size_t>(j)];
        const std::size_t joff = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride);
        if (p < 0) {
            std::copy_n(local.tx.data() + joff, stride, world.tx.data() + joff);
            std::copy_n(local.ty.data() + joff, stride, world.ty.data() + joff);
            std::copy_n(local.tz.data() + joff, stride, world.tz.data() + joff);
            std::copy_n(local.qx.data() + joff, stride, world.qx.data() + joff);
            std::copy_n(local.qy.data() + joff, stride, world.qy.data() + joff);
            std::copy_n(local.qz.data() + joff, stride, world.qz.data() + joff);
            std::copy_n(local.qw.data() + joff, stride, world.qw.data() + joff);
        } else {
            const std::size_t poff = static_cast<std::size_t>(p) * static_cast<std::size_t>(stride);
            eval_quat_rotate_add_f32(
                stride,
                world.tx.data() + poff, world.ty.data() + poff, world.tz.data() + poff,
                world.qx.data() + poff, world.qy.data() + poff, world.qz.data() + poff, world.qw.data() + poff,
                local.tx.data() + joff, local.ty.data() + joff, local.tz.data() + joff,
                world.tx.data() + joff, world.ty.data() + joff, world.tz.data() + joff);

            eval_quat_mul_f32(
                stride,
                world.qx.data() + poff, world.qy.data() + poff, world.qz.data() + poff, world.qw.data() + poff,
                local.qx.data() + joff, local.qy.data() + joff, local.qz.data() + joff, local.qw.data() + joff,
                world.qx.data() + joff, world.qy.data() + joff, world.qz.data() + joff, world.qw.data() + joff);
        }
    }
#else
    compute_fk_crowd_scalar(local, parents, world);
#endif
}

} // namespace anim
