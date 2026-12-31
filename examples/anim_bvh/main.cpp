#include "anim_kernels.h"
#include "bvh.h"

#include <l01q/bench.h>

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
        "Crowd FK (scalar C++, 1024 chars x 31 joints)",
        [&](std::size_t) {
            anim::compute_fk_crowd_scalar(crowd_local, walk_clip.parent, crowd_world_ref);
            return crowd_world_ref.tx.back();
        },
        "Crowd FK (L01Q AVX2 f32, 1024 chars x 31 joints)",
        [&](std::size_t) {
            anim::compute_fk_crowd_l01q(crowd_local, walk_clip.parent, crowd_world_l01q);
            return crowd_world_l01q.tx.back();
        });

    return EXIT_SUCCESS;
}
