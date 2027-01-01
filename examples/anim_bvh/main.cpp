#include "anim_kernels.h"
#include "bvh.h"
#include "rig_128.h"

#include <l01q/bench.h>
#include <l01q/skinning.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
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

template <typename Prog>
void print_kernel_audit(const char* label, const Prog& prog) {
    const auto a = l01q::audit(prog);
    std::cout << "  " << std::left << std::setw(18) << label
              << " insts=" << std::setw(3) << a.instrs
              << " regs=" << std::setw(3) << a.regs
              << " branches=" << a.branches
              << " idivs=" << a.idivs
              << " selects=" << a.selects << "\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto walk_path = (argc >= 2) ? std::filesystem::path(argv[1])
                                       : find_asset(argv[0], "cmu_02_01_walk.bvh");
    const auto run_path  = (argc >= 3) ? std::filesystem::path(argv[2])
                                       : find_asset(argv[0], "cmu_09_01_run.bvh");

    std::cout << "=== L01Q BVH Skeletal Animation & Crowd Posing Demo ===\n";
    const auto walk_bvh = anim::load_bvh(walk_path);
    const auto run_bvh  = anim::load_bvh(run_path);

    const auto walk_clip = anim::cook_bvh(walk_bvh);
    const auto run_clip  = anim::cook_bvh(run_bvh);

    std::cout << "Loaded Walk: " << walk_path.filename().string()
              << " (" << walk_clip.joint_count << " joints, "
              << walk_clip.frame_count << " frames @ "
              << std::fixed << std::setprecision(1) << (1.0f / walk_clip.frame_time) << " fps, "
              << std::setprecision(2) << walk_clip.duration() << "s, mode="
              << anim::playback_mode_name(walk_clip.mode)
              << " [" << walk_clip.source_frame_start << ".." << walk_clip.source_frame_end
              << "], seam_cost=" << std::setprecision(4) << walk_clip.loop_match_cost << ")\n";
    std::cout << "Loaded Run : " << run_path.filename().string()
              << " (" << run_clip.joint_count << " joints, "
              << run_clip.frame_count << " frames @ "
              << std::setprecision(1) << (1.0f / run_clip.frame_time) << " fps, "
              << std::setprecision(2) << run_clip.duration() << "s, mode="
              << anim::playback_mode_name(run_clip.mode)
              << " [" << run_clip.source_frame_start << ".." << run_clip.source_frame_end
              << "], seam_cost=" << std::setprecision(4) << run_clip.loop_match_cost << ")\n\n";

    std::cout << "Static L01Q Kernel Audits (consteval-verified):\n";
    print_kernel_audit("vec3_lerp",       anim::kVec3Lerp);
    print_kernel_audit("quat_nlerp",      anim::kQuatNlerp);
    print_kernel_audit("quat_mul",        anim::kQuatMul);
    print_kernel_audit("quat_rotate_add", anim::kQuatRotateAdd);
    print_kernel_audit("unpack_quat",     anim::kUnpackQuat);
    std::cout << "\n";

    // 1. Verify smallest-three 64-bit quaternion compression + L01Q bitfield unpack
    float max_unpack_err = 0.0f;
    for (int f = 0; f < walk_clip.frame_count; ++f) {
        const std::size_t base = static_cast<std::size_t>(f) * static_cast<std::size_t>(walk_clip.stride);
        for (int j = 0; j < walk_clip.joint_count; ++j) {
            const std::size_t idx = base + static_cast<std::size_t>(j);
            const anim::Quat u = anim::unpack_quat_l01q(walk_clip.packed_q[idx]);
            const float dot = std::fabs(u.x * walk_clip.qx[idx] + u.y * walk_clip.qy[idx]
                                      + u.z * walk_clip.qz[idx] + u.w * walk_clip.qw[idx]);
            max_unpack_err = std::max(max_unpack_err, 1.0f - std::min(dot, 1.0f));
        }
    }
    const std::size_t raw_q_bytes = walk_clip.qx.size() * 4 * sizeof(float);
    const std::size_t packed_q_bytes = walk_clip.packed_q.size() * sizeof(uint64_t);
    std::cout << "Smallest-three u64 quaternion track (L01Q bitfield unpack):\n"
              << "  size: " << (packed_q_bytes / 1024) << " KB vs " << (raw_q_bytes / 1024)
              << " KB raw f32x4 (50.0% smaller), max (1 - |dot|) = "
              << std::scientific << std::setprecision(2) << max_unpack_err << std::fixed << "\n\n";

    // 2. Verify Walk + Run sampling & 50/50 cross-fade pose accuracy (Scalar vs L01Q 8-wide SimdF32)
    anim::PoseSoA w_ref, r_ref, b_ref;
    anim::PoseSoA w_l01q,  r_l01q,  b_l01q;
    w_ref.resize(walk_clip.joint_count); r_ref.resize(walk_clip.joint_count); b_ref.resize(walk_clip.joint_count);
    w_l01q.resize(walk_clip.joint_count);  r_l01q.resize(walk_clip.joint_count);  b_l01q.resize(walk_clip.joint_count);

    anim::sample_pose_scalar(walk_clip, 0.73f, w_ref);
    anim::sample_pose_scalar(run_clip,  0.41f, r_ref);
    anim::blend_poses_scalar(w_ref, r_ref, 0.35f, b_ref);

    anim::sample_pose_l01q(walk_clip, 0.73f, w_l01q);
    anim::sample_pose_l01q(run_clip,  0.41f, r_l01q);
    anim::blend_poses_l01q(w_l01q, r_l01q, 0.35f, b_l01q);

    float max_pos_err = 0.0f;
    float max_rot_err = 0.0f;
    for (int j = 0; j < walk_clip.joint_count; ++j) {
        const std::size_t ji = static_cast<std::size_t>(j);
        max_pos_err = std::max(max_pos_err, std::fabs(b_ref.tx[ji] - b_l01q.tx[ji]));
        max_pos_err = std::max(max_pos_err, std::fabs(b_ref.ty[ji] - b_l01q.ty[ji]));
        max_pos_err = std::max(max_pos_err, std::fabs(b_ref.tz[ji] - b_l01q.tz[ji]));
        const float dot = std::fabs(b_ref.qx[ji] * b_l01q.qx[ji] + b_ref.qy[ji] * b_l01q.qy[ji]
                                  + b_ref.qz[ji] * b_l01q.qz[ji] + b_ref.qw[ji] * b_l01q.qw[ji]);
        max_rot_err = std::max(max_rot_err, 1.0f - std::min(dot, 1.0f));
    }
    std::cout << "Pose Sample + Walk/Run Cross-Fade Verification:\n"
              << "  max pos diff = " << std::scientific << max_pos_err
              << ", max rot (1 - |dot|) = " << max_rot_err << std::fixed << "\n";

    // 3. Build a crowd of 1,024 characters at staggered phases for Forward Kinematics verification & benchmark
    constexpr int kCrowd = 1024;
    anim::CrowdPoseSoA crowd_local, crowd_world_ref, crowd_world_l01q;
    crowd_local.resize(walk_clip.joint_count, kCrowd);
    crowd_world_ref.resize(walk_clip.joint_count, kCrowd);
    crowd_world_l01q.resize(walk_clip.joint_count, kCrowd);

    for (int c = 0; c < kCrowd; ++c) {
        const float t_w = 0.017f * static_cast<float>(c);
        const float t_r = 0.011f * static_cast<float>(c);
        const float blend_w = static_cast<float>(c % 100) * 0.01f;
        anim::sample_pose_l01q(walk_clip, t_w, w_l01q);
        anim::sample_pose_l01q(run_clip,  t_r, r_l01q);
        anim::blend_poses_l01q(w_l01q, r_l01q, blend_w, b_l01q);
        for (int j = 0; j < walk_clip.joint_count; ++j) {
            const std::size_t dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(crowd_local.char_stride)
                                  + static_cast<std::size_t>(c);
            const std::size_t src = static_cast<std::size_t>(j);
            crowd_local.tx[dst] = b_l01q.tx[src];
            crowd_local.ty[dst] = b_l01q.ty[src];
            crowd_local.tz[dst] = b_l01q.tz[src];
            crowd_local.qx[dst] = b_l01q.qx[src];
            crowd_local.qy[dst] = b_l01q.qy[src];
            crowd_local.qz[dst] = b_l01q.qz[src];
            crowd_local.qw[dst] = b_l01q.qw[src];
        }
    }

    anim::compute_fk_crowd_scalar(crowd_local, walk_clip.parent, crowd_world_ref);
    anim::compute_fk_crowd_l01q(crowd_local, walk_clip.parent, crowd_world_l01q);

    float max_fk_pos_err = 0.0f;
    for (std::size_t i = 0; i < crowd_world_ref.tx.size(); ++i) {
        max_fk_pos_err = std::max(max_fk_pos_err, std::fabs(crowd_world_ref.tx[i] - crowd_world_l01q.tx[i]));
        max_fk_pos_err = std::max(max_fk_pos_err, std::fabs(crowd_world_ref.ty[i] - crowd_world_l01q.ty[i]));
        max_fk_pos_err = std::max(max_fk_pos_err, std::fabs(crowd_world_ref.tz[i] - crowd_world_l01q.tz[i]));
    }
    std::cout << "Crowd FK Verification (" << kCrowd << " chars x " << walk_clip.joint_count << " joints = "
              << (kCrowd * walk_clip.joint_count) << " bones):\n"
              << "  max world pos diff = " << std::scientific << max_fk_pos_err << std::fixed << "\n\n";

    if (max_pos_err > 1e-4f || max_rot_err > 1e-4f || max_fk_pos_err > 1e-3f) {
        std::cerr << "ERROR: verification tolerance exceeded!\n";
        return EXIT_FAILURE;
    }

    // 4. Benchmarks via l01q::compare
    std::cout << "=== Benchmarks (Interleaved AB/BA via l01q::compare) ===\n";

    l01q::compare<200, 10>(
        "Sample+Blend (scalar C++, 64 chars)",
        [&](std::size_t iter) {
            float acc = 0.0f;
            const float dt = 0.001f * static_cast<float>(iter & 63);
            for (int c = 0; c < 64; ++c) {
                anim::sample_pose_scalar(walk_clip, dt + 0.01f * static_cast<float>(c), w_ref);
                anim::sample_pose_scalar(run_clip,  dt + 0.02f * static_cast<float>(c), r_ref);
                anim::blend_poses_scalar(w_ref, r_ref, 0.4f, b_ref);
                acc += b_ref.tx[0] + b_ref.qw[10];
            }
            return acc;
        },
        "Sample+Blend (L01Q AVX2 f32, 64 chars)",
        [&](std::size_t iter) {
            float acc = 0.0f;
            const float dt = 0.001f * static_cast<float>(iter & 63);
            for (int c = 0; c < 64; ++c) {
                anim::sample_pose_l01q(walk_clip, dt + 0.01f * static_cast<float>(c), w_l01q);
                anim::sample_pose_l01q(run_clip,  dt + 0.02f * static_cast<float>(c), r_l01q);
                anim::blend_poses_l01q(w_l01q, r_l01q, 0.4f, b_l01q);
                acc += b_l01q.tx[0] + b_l01q.qw[10];
            }
            return acc;
        });

    l01q::compare<200, 10>(
        "Crowd FK (L01Q AVX2 f32, 1024 chars x 31 joints)",
        [&](std::size_t) {
            anim::compute_fk_crowd_l01q(crowd_local, walk_clip.parent, crowd_world_l01q);
            return crowd_world_l01q.tx.back();
        },
        "Crowd FK (scalar C++, 1024 chars x 31 joints)",
        [&](std::size_t) {
            anim::compute_fk_crowd_scalar(crowd_local, walk_clip.parent, crowd_world_ref);
            return crowd_world_ref.tx.back();
        });

    // 5. High-Density 128-Bone Prefix-LOD Crowd FK & FABRIK IK Benchmarks (<l01q/skeleton.h>)
    std::cout << "\n=== 128-Bone High-Density Crowd FK, Prefix-LOD & FABRIK IK (1024 chars x 128 bones = 131,072 bones) ===\n";
    {
        constexpr int kN = 1024;
        constexpr std::size_t kB = anim::kRig128Bones;
        constexpr std::size_t kStride = kN;

        // AoS buffers (1024 characters x 128 bones)
        std::vector<l01q::skel::Mat4f> aos_loc4(kN * kB), aos_wrd4(kN * kB);
        std::vector<l01q::skel::Mat3x4f> aos_loc34(kN * kB), aos_wrd34(kN * kB);
        std::vector<l01q::skel::DualQuatf> aos_loc_dq(kN * kB), aos_wrd_dq(kN * kB);

        // SoA Dual-Quaternion buffers
        std::vector<float> lrx(kB * kStride), lry(kB * kStride), lrz(kB * kStride), lrw(kB * kStride);
        std::vector<float> ldx(kB * kStride), ldy(kB * kStride), ldz(kB * kStride), ldw(kB * kStride);
        std::vector<float> wrx(kB * kStride), wry(kB * kStride), wrz(kB * kStride), wrw(kB * kStride);
        std::vector<float> wdx(kB * kStride), wdy(kB * kStride), wdz(kB * kStride), wdw(kB * kStride);

        for (int c = 0; c < kN; ++c) {
            const float phase = 0.03f * static_cast<float>(c);
            for (std::size_t b = 0; b < kB; ++b) {
                const float rx = 0.15f * std::sin(phase + 0.1f * static_cast<float>(b));
                const float ry = 0.10f * std::cos(phase + 0.07f * static_cast<float>(b));
                const auto t = anim::kRig128.rest_offset[b];
                const auto dq = anim::make_local_dq(rx, ry, 0.0f, t);

                aos_loc_dq[static_cast<std::size_t>(c) * kB + b] = dq;
                aos_loc4[static_cast<std::size_t>(c) * kB + b] = l01q::skel::Mat4f::identity();
                aos_loc4[static_cast<std::size_t>(c) * kB + b].m[3] = t.x;
                aos_loc4[static_cast<std::size_t>(c) * kB + b].m[7] = t.y;
                aos_loc4[static_cast<std::size_t>(c) * kB + b].m[11] = t.z;
                aos_loc34[static_cast<std::size_t>(c) * kB + b] = l01q::skel::Mat3x4f::identity();
                aos_loc34[static_cast<std::size_t>(c) * kB + b].m[3] = t.x;
                aos_loc34[static_cast<std::size_t>(c) * kB + b].m[7] = t.y;
                aos_loc34[static_cast<std::size_t>(c) * kB + b].m[11] = t.z;

                const std::size_t si = b * kStride + static_cast<std::size_t>(c);
                lrx[si] = dq.r[0]; lry[si] = dq.r[1]; lrz[si] = dq.r[2]; lrw[si] = dq.r[3];
                ldx[si] = dq.d[0]; ldy[si] = dq.d[1]; ldz[si] = dq.d[2]; ldw[si] = dq.d[3];
            }
        }

        const l01q::skel::ConstDualQuatSoA loc_soa{lrx.data(), lry.data(), lrz.data(), lrw.data(), ldx.data(), ldy.data(), ldz.data(), ldw.data(), kStride};
        const l01q::skel::DualQuatSoA wrd_soa{wrx.data(), wry.data(), wrz.data(), wrw.data(), wdx.data(), wdy.data(), wdz.data(), wdw.data(), kStride};
        const std::span<const int32_t> par128(anim::kRig128.parents);

        l01q::compare<100, 10>(
            "128-Bone FK AoS Mat4f (1024 chars)",
            [&](std::size_t) {
                for (int c = 0; c < kN; ++c) {
                    const std::size_t off = static_cast<std::size_t>(c) * kB;
                    l01q::skel::eval_fk_mat4({aos_loc4.data() + off, kB}, {aos_wrd4.data() + off, kB}, par128);
                }
                return aos_wrd4.back().m[3];
            },
            "128-Bone FK AoS Mat3x4f (1024 chars)",
            [&](std::size_t) {
                for (int c = 0; c < kN; ++c) {
                    const std::size_t off = static_cast<std::size_t>(c) * kB;
                    l01q::skel::eval_fk_mat3x4({aos_loc34.data() + off, kB}, {aos_wrd34.data() + off, kB}, par128);
                }
                return aos_wrd34.back().m[3];
            });

        l01q::compare<100, 10>(
            "128-Bone FK AoS DualQuat (1024 chars)",
            [&](std::size_t) {
                for (int c = 0; c < kN; ++c) {
                    const std::size_t off = static_cast<std::size_t>(c) * kB;
                    l01q::skel::eval_fk_dq({aos_loc_dq.data() + off, kB}, {aos_wrd_dq.data() + off, kB}, par128);
                }
                return aos_wrd_dq.back().d[0];
            },
            "128-Bone FK L01Q AVX2 SoA DualQuat (1024 chars)",
            [&](std::size_t) {
                l01q::skel::eval_fk_dq_crowd<l01q::SimdF32>(loc_soa, wrd_soa, par128, kN);
                return wdx.back();
            });

        l01q::compare<100, 10>(
            "128-Bone FK Full LOD0 (1024 x 128 = 131k bones)",
            [&](std::size_t) {
                l01q::skel::eval_fk_dq_crowd<l01q::SimdF32>(loc_soa, wrd_soa, par128, kN);
                return wdx.back();
            },
            "128-Bone FK Prefix-LOD (64@128 + 256@68 + 704@31)",
            [&](std::size_t) {
                l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128, 128,  64,   0);
                l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  68, 256,  64);
                l01q::skel::eval_fk_dq_crowd_lod<l01q::SimdF32>(loc_soa, wrd_soa, par128,  31, 704, 320);
                return wdx[30 * kStride + 1023];
            });

        // Crowd FABRIK IK: 1024 characters x 4-joint limb (4 iterations, independent uneven-terrain targets)
        constexpr std::size_t kJ = 4;
        constexpr std::array<float, 3> kLens = {0.43f, 0.42f, 0.14f};
        std::vector<std::array<l01q::skel::Vec3f, kJ>> aos_ik(kN);
        std::vector<l01q::skel::Vec3f> aos_tgt(kN);
        std::vector<float> jx(kJ * kStride), jy(kJ * kStride), jz(kJ * kStride);
        std::vector<float> tx(kStride), ty(kStride), tz(kStride);
        for (int c = 0; c < kN; ++c) {
            const float x0 = static_cast<float>(c % 32) * 1.5f;
            const float z0 = static_cast<float>(c / 32) * 1.5f;
            aos_ik[c] = {{{x0, 0.91f, z0}, {x0, 0.48f, z0}, {x0, 0.06f, z0}, {x0, 0.0f, z0 + 0.12f}}};
            aos_tgt[c] = {x0 + 0.15f * std::sin(static_cast<float>(c)),
                          0.12f + 0.10f * std::cos(0.3f * static_cast<float>(c)),
                          z0 + 0.18f};
            for (std::size_t j = 0; j < kJ; ++j) {
                jx[j * kStride + static_cast<std::size_t>(c)] = aos_ik[c][j].x;
                jy[j * kStride + static_cast<std::size_t>(c)] = aos_ik[c][j].y;
                jz[j * kStride + static_cast<std::size_t>(c)] = aos_ik[c][j].z;
            }
            tx[c] = aos_tgt[c].x; ty[c] = aos_tgt[c].y; tz[c] = aos_tgt[c].z;
        }
        const l01q::skel::Vec3SoA ik_soa{jx.data(), jy.data(), jz.data(), kStride};
        const l01q::skel::ConstTargetSoA tgt_soa{tx.data(), ty.data(), tz.data()};

        l01q::compare<200, 10>(
            "FABRIK IK AoS Scalar (1024 chars x 4 joints x 4 iters)",
            [&](std::size_t) {
                for (int c = 0; c < kN; ++c) {
                    l01q::skel::solve_fabrik(aos_ik[c], kLens, aos_tgt[c], 4);
                }
                return aos_ik.back()[3].y;
            },
            "FABRIK IK L01Q AVX2 SoA (1024 chars x 4 joints x 4 iters)",
            [&](std::size_t) {
                l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(ik_soa, kJ, kLens, tgt_soa, kN, 4);
                return jy[3 * kStride + 1023];
            });

        // 6. Skeletal Mesh Skinning Benchmark (16,384 vertices: LBS vs DQS vs L01Q AVX2 DQS SoA)
        std::cout << "\n=== Skeletal Mesh Skinning (<l01q/skinning.h>, 16,384 vertices) ===\n";
        constexpr int kVerts = 16384;
        std::vector<l01q::skin::SkinVertex> verts(kVerts);
        std::vector<l01q::skin::SkinnedPosNorm> out_lbs(kVerts), out_dqs(kVerts);
        std::vector<float> svx(kVerts), svy(kVerts), svz(kVerts), sw1(kVerts);
        std::vector<float> arx(kVerts), ary(kVerts), arz(kVerts), arw(kVerts), adx(kVerts), ady(kVerts), adz(kVerts), adw(kVerts);
        std::vector<float> brx(kVerts), bry(kVerts), brz(kVerts), brw(kVerts), bdx(kVerts), bdy(kVerts), bdz(kVerts), bdw(kVerts);
        std::vector<float> sox(kVerts), soy(kVerts), soz(kVerts);

        const std::span<const l01q::skel::Mat3x4f> pal34(aos_wrd34.data(), kB);
        const std::span<const l01q::skel::DualQuatf> pal_dq(aos_wrd_dq.data(), kB);
        for (int v = 0; v < kVerts; ++v) {
            const uint16_t b0 = static_cast<uint16_t>(v % 64);
            const uint16_t b1 = static_cast<uint16_t>((v + 1) % 64);
            const float w = 0.25f + 0.5f * static_cast<float>(v & 15) / 15.0f;
            verts[v] = {0.1f * static_cast<float>(v % 7), 0.2f, -0.1f, 0.0f, 1.0f, 0.0f, {b0, b1, 0, 0}, {1.0f - w, w, 0.0f, 0.0f}};
            svx[v] = verts[v].x; svy[v] = verts[v].y; svz[v] = verts[v].z; sw1[v] = w;
            const auto& qa = pal_dq[b0]; const auto& qb = pal_dq[b1];
            arx[v] = qa.r[0]; ary[v] = qa.r[1]; arz[v] = qa.r[2]; arw[v] = qa.r[3];
            adx[v] = qa.d[0]; ady[v] = qa.d[1]; adz[v] = qa.d[2]; adw[v] = qa.d[3];
            brx[v] = qb.r[0]; bry[v] = qb.r[1]; brz[v] = qb.r[2]; brw[v] = qb.r[3];
            bdx[v] = qb.d[0]; bdy[v] = qb.d[1]; bdz[v] = qb.d[2]; bdw[v] = qb.d[3];
        }
        const l01q::skin::SkinDqs2SoAIn dqs_in{
            svx.data(), svy.data(), svz.data(),
            arx.data(), ary.data(), arz.data(), arw.data(), adx.data(), ady.data(), adz.data(), adw.data(),
            brx.data(), bry.data(), brz.data(), brw.data(), bdx.data(), bdy.data(), bdz.data(), bdw.data(), sw1.data()};
        const l01q::skin::SkinPosSoAOut dqs_out{sox.data(), soy.data(), soz.data()};

        l01q::compare<200, 10>(
            "Skinning 4-Bone LBS AoS (16,384 verts)",
            [&](std::size_t) { l01q::skin::skin_lbs_4bone(verts, pal34, out_lbs); return out_lbs.back().x; },
            "Skinning 4-Bone DQS AoS (16,384 verts)",
            [&](std::size_t) { l01q::skin::skin_dqs_4bone(verts, pal_dq, out_dqs); return out_dqs.back().x; });

        l01q::compare<200, 10>(
            "Skinning DQS AoS Scalar (16,384 verts)",
            [&](std::size_t) { l01q::skin::skin_dqs_4bone(verts, pal_dq, out_dqs); return out_dqs.back().x; },
            "Skinning DQS L01Q AVX2 SoA (16,384 verts)",
            [&](std::size_t) { l01q::skin::skin_dqs_2bone_soa<l01q::SimdF32>(dqs_in, dqs_out, kVerts); return sox.back(); });
    }

    return EXIT_SUCCESS;
}
