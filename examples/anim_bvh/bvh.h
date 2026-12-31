#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace anim {

enum class Channel : uint8_t {
    Xpos, Ypos, Zpos,
    Xrot, Yrot, Zrot
};

enum class PlaybackMode : uint8_t {
    Auto,
    Loop,
    OneShot
};

inline const char* playback_mode_name(PlaybackMode m) noexcept {
    switch (m) {
        case PlaybackMode::Loop:    return "Loop";
        case PlaybackMode::OneShot: return "OneShot";
        default:                    return "Auto";
    }
}

struct Joint {
    std::string name;
    int parent = -1;
    float offset[3] = {0.0f, 0.0f, 0.0f};
    int channel_offset = 0;
    int channel_count = 0;
    std::array<Channel, 6> channels{};
};

struct BvhAsset {
    std::vector<Joint> joints;
    int frame_count = 0;
    float frame_time = 1.0f / 60.0f;
    int total_channels = 0;
    std::vector<float> motion; // frame_count * total_channels
};

struct Quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Quat quat_mul_scalar(Quat a, Quat b) noexcept {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
}

inline Vec3 quat_rotate_scalar(Quat q, Vec3 v) noexcept {
    // v' = v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)
    const float tx = 2.0f * (q.y * v.z - q.z * v.y);
    const float ty = 2.0f * (q.z * v.x - q.x * v.z);
    const float tz = 2.0f * (q.x * v.y - q.y * v.x);
    return {
        v.x + q.w * tx + (q.y * tz - q.z * ty),
        v.y + q.w * ty + (q.z * tx - q.x * tz),
        v.z + q.w * tz + (q.x * ty - q.y * tx)
    };
}

inline Quat quat_axis_deg(Channel rot_axis, float deg) noexcept {
    const float half = 0.5f * deg * (std::numbers::pi_v<float> / 180.0f);
    const float s = std::sin(half);
    const float c = std::cos(half);
    switch (rot_axis) {
        case Channel::Xrot: return {s, 0.0f, 0.0f, c};
        case Channel::Yrot: return {0.0f, s, 0.0f, c};
        case Channel::Zrot: return {0.0f, 0.0f, s, c};
        default:            return {0.0f, 0.0f, 0.0f, 1.0f};
    }
}

inline Quat quat_normalize_scalar(Quat q) noexcept {
    const float len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    const float inv = (len2 > 1e-12f) ? (1.0f / std::sqrt(len2)) : 1.0f;
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

/// Smallest-three 64-bit quaternion packer:
/// Layout: [largest:2 | a:20 | b:20 | c:20] (62 bits used, LSB-first matching L01Q bitfield)
/// Each stored component is in [-1/sqrt(2), +1/sqrt(2)], quantized to [0, (1<<20)-1].
inline constexpr float kInvSqrt2 = 0.7071067811865475244f;
inline constexpr float kQuantMax = 1048575.0f; // (1 << 20) - 1

inline uint64_t pack_smallest_three(Quat q) noexcept {
    q = quat_normalize_scalar(q);
    const float c[4] = {q.x, q.y, q.z, q.w};
    uint32_t largest = 0;
    float best = std::fabs(c[0]);
    for (uint32_t i = 1; i < 4; ++i) {
        if (std::fabs(c[i]) > best) {
            best = std::fabs(c[i]);
            largest = i;
        }
    }
    const float sign = (c[largest] < 0.0f) ? -1.0f : 1.0f;
    float kept[3];
    int k = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (i != largest) kept[k++] = c[i] * sign;
    }
    auto quant = [](float v) -> uint64_t {
        const float norm = std::clamp((v + kInvSqrt2) / (2.0f * kInvSqrt2), 0.0f, 1.0f);
        return static_cast<uint64_t>(std::llround(norm * kQuantMax));
    };
    const uint64_t qa = quant(kept[0]);
    const uint64_t qb = quant(kept[1]);
    const uint64_t qc = quant(kept[2]);
    return (static_cast<uint64_t>(largest) & 0x3ULL)
         | ((qa & 0xFFFFFULL) << 2)
         | ((qb & 0xFFFFFULL) << 22)
         | ((qc & 0xFFFFFULL) << 42);
}

inline BvhAsset load_bvh(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open BVH file: " + path.string());
    }

    BvhAsset asset;
    std::vector<int> parent_stack;
    bool in_end_site = false;
    int brace_depth_in_end_site = 0;
    std::string tok;

    while (ifs >> tok) {
        if (tok == "HIERARCHY") {
            continue;
        } else if (tok == "ROOT" || tok == "JOINT") {
            Joint j;
            ifs >> j.name;
            j.parent = parent_stack.empty() ? -1 : parent_stack.back();
            j.channel_offset = asset.total_channels;
            const int idx = static_cast<int>(asset.joints.size());
            asset.joints.push_back(std::move(j));
            parent_stack.push_back(idx);
        } else if (tok == "End") {
            std::string site_tok;
            ifs >> site_tok; // "Site"
            in_end_site = true;
            brace_depth_in_end_site = 0;
        } else if (tok == "{") {
            if (in_end_site) ++brace_depth_in_end_site;
        } else if (tok == "}") {
            if (in_end_site) {
                --brace_depth_in_end_site;
                if (brace_depth_in_end_site <= 0) in_end_site = false;
            } else if (!parent_stack.empty()) {
                parent_stack.pop_back();
            }
        } else if (tok == "OFFSET") {
            float x = 0.0f, y = 0.0f, z = 0.0f;
            ifs >> x >> y >> z;
            if (!in_end_site && !parent_stack.empty()) {
                auto& j = asset.joints[static_cast<std::size_t>(parent_stack.back())];
                j.offset[0] = x;
                j.offset[1] = y;
                j.offset[2] = z;
            }
        } else if (tok == "CHANNELS") {
            int n = 0;
            ifs >> n;
            auto& j = asset.joints[static_cast<std::size_t>(parent_stack.back())];
            j.channel_count = n;
            for (int i = 0; i < n; ++i) {
                std::string cname;
                ifs >> cname;
                Channel ch = Channel::Xrot;
                if (cname == "Xposition")      ch = Channel::Xpos;
                else if (cname == "Yposition") ch = Channel::Ypos;
                else if (cname == "Zposition") ch = Channel::Zpos;
                else if (cname == "Xrotation") ch = Channel::Xrot;
                else if (cname == "Yrotation") ch = Channel::Yrot;
                else if (cname == "Zrotation") ch = Channel::Zrot;
                if (i < 6) j.channels[static_cast<std::size_t>(i)] = ch;
            }
            asset.total_channels += n;
        } else if (tok == "MOTION") {
            break;
        }
    }

    // Parse MOTION header: "Frames: N" and "Frame Time: dt"
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.find("Frames:") != std::string::npos) {
            const auto pos = line.find(':');
            asset.frame_count = std::stoi(line.substr(pos + 1));
        } else if (line.find("Frame Time:") != std::string::npos) {
            const auto pos = line.find(':');
            asset.frame_time = std::stof(line.substr(pos + 1));
            break;
        }
    }

    asset.motion.resize(static_cast<std::size_t>(asset.frame_count) * static_cast<std::size_t>(asset.total_channels));
    for (std::size_t i = 0; i < asset.motion.size(); ++i) {
        if (!(ifs >> asset.motion[i])) {
            throw std::runtime_error("Unexpected EOF while reading BVH motion data: " + path.string());
        }
    }
    return asset;
}

/// Cooked SoA clip ready for 8-wide AVX2 f32 SIMD evaluation.
/// Each frame is padded to `stride` (multiple of 8) so SIMD loads never read out of bounds.
struct CookedClip {
    int joint_count = 0;
    int frame_count = 0;
    int stride = 0;
    float frame_time = 1.0f / 60.0f;

    PlaybackMode mode = PlaybackMode::Loop;
    int source_frame_start = 0;
    int source_frame_end = 0;
    float loop_match_cost = 0.0f;

    std::vector<int> parent;
    std::vector<std::string> names;

    // SoA per-(frame, joint): index = frame * stride + joint
    std::vector<float> tx, ty, tz;
    std::vector<float> qx, qy, qz, qw;

    // Compressed smallest-three quaternion track (8 bytes/quat vs 16 bytes/quat)
    std::vector<uint64_t> packed_q;

    float duration() const noexcept {
        return (frame_count > 1) ? static_cast<float>(frame_count - 1) * frame_time : 0.0f;
    }
};

inline bool is_leading_tpose_frame(const BvhAsset& bvh) noexcept {
    if (bvh.frame_count < 2 || bvh.total_channels < 6) return false;
    const float* f0 = bvh.motion.data();
    const float* f1 = bvh.motion.data() + bvh.total_channels;
    // CMU BVH files prepend a calibration rest frame at frame 0 with the same root
    // position as frame 1 and >= 80% zero rotation channels.
    const bool same_root_pos =
        std::fabs(f0[0] - f1[0]) < 1e-4f &&
        std::fabs(f0[1] - f1[1]) < 1e-4f &&
        std::fabs(f0[2] - f1[2]) < 1e-4f;
    if (!same_root_pos) return false;

    int rot_channels = 0;
    int f0_zeros = 0;
    int f1_nonzeros = 0;
    for (int i = 3; i < bvh.total_channels; ++i) {
        ++rot_channels;
        if (std::fabs(f0[i]) < 1e-6f) ++f0_zeros;
        if (std::fabs(f1[i]) > 1e-3f) ++f1_nonzeros;
    }
    return rot_channels > 0
        && (f0_zeros * 10 >= rot_channels * 8)
        && (f1_nonzeros * 4 >= rot_channels);
}

inline Quat quat_conj_scalar(Quat q) noexcept {
    return {-q.x, -q.y, -q.z, q.w};
}

inline Quat quat_nlerp_scalar(Quat a, Quat b, float alpha) noexcept {
    const float dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    const float s = (dot < 0.0f) ? -1.0f : 1.0f;
    const float om = 1.0f - alpha;
    return quat_normalize_scalar({
        om * a.x + alpha * (s * b.x),
        om * a.y + alpha * (s * b.y),
        om * a.z + alpha * (s * b.z),
        om * a.w + alpha * (s * b.w)
    });
}

/// Evaluate pose + angular-velocity similarity between frames `a` and `b` (lower = better loop seam).
inline float loop_pair_cost(const CookedClip& clip, int a, int b) noexcept {
    const int J = clip.joint_count;
    const int S = clip.stride;
    const std::size_t ba = static_cast<std::size_t>(a) * static_cast<std::size_t>(S);
    const std::size_t bb = static_cast<std::size_t>(b) * static_cast<std::size_t>(S);
    const std::size_t ba_p = static_cast<std::size_t>(std::max(a - 1, 0)) * static_cast<std::size_t>(S);
    const std::size_t ba_n = static_cast<std::size_t>(std::min(a + 1, clip.frame_count - 1)) * static_cast<std::size_t>(S);
    const std::size_t bb_p = static_cast<std::size_t>(std::max(b - 1, 0)) * static_cast<std::size_t>(S);
    const std::size_t bb_n = static_cast<std::size_t>(std::min(b + 1, clip.frame_count - 1)) * static_cast<std::size_t>(S);

    auto get_q = [&](std::size_t base, int j) -> Quat {
        const std::size_t i = base + static_cast<std::size_t>(j);
        return {clip.qx[i], clip.qy[i], clip.qz[i], clip.qw[i]};
    };

    float rot_err = 0.0f;
    float vel_err = 0.0f;
    const int start_j = (J > 1) ? 1 : 0;
    const int count_j = std::max(J - start_j, 1);

    for (int j = start_j; j < J; ++j) {
        const Quat qa = get_q(ba, j);
        const Quat qb = get_q(bb, j);
        const float d = std::fabs(qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w);
        rot_err += (1.0f - std::min(d, 1.0f));

        // Relative rotation across [f-1 -> f+1] captures swing direction (velocity)
        const Quat va = quat_mul_scalar(quat_conj_scalar(get_q(ba_p, j)), get_q(ba_n, j));
        const Quat vb = quat_mul_scalar(quat_conj_scalar(get_q(bb_p, j)), get_q(bb_n, j));
        const float dv = std::fabs(va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w);
        vel_err += (1.0f - std::min(dv, 1.0f));
    }

    const float dy = clip.ty[ba] - clip.ty[bb];
    const float hip_y_err = 0.002f * dy * dy;
    return (rot_err / static_cast<float>(count_j))
         + 0.5f * (vel_err / static_cast<float>(count_j))
         + hip_y_err;
}

/// Auto-detect whether a cooked clip contains a clean repeating cycle (Loop) or is a OneShot.
/// For Loop clips, trims to the best stride-matched [a..b] window and blends the tail seam.
inline void analyze_and_finalize_loop(CookedClip& clip, PlaybackMode requested) {
    clip.source_frame_start = 0;
    clip.source_frame_end = std::max(clip.frame_count - 1, 0);

    if (requested == PlaybackMode::OneShot || clip.frame_count < 16) {
        clip.mode = PlaybackMode::OneShot;
        clip.loop_match_cost = 1.0f;
        return;
    }

    const int min_span = std::max(12, static_cast<int>(std::round(0.55f / clip.frame_time)));
    const int max_span = std::min(clip.frame_count - 2,
                                  std::max(min_span + 1, static_cast<int>(std::round(2.40f / clip.frame_time))));

    int best_a = 0;
    int best_b = clip.frame_count - 1;
    float best_cost = 1e9f;

    if (min_span < clip.frame_count - 2) {
        // Coarse search (step 2 frames) then local refinement
        for (int a = 1; a + min_span < clip.frame_count - 1; a += 2) {
            const int b_hi = std::min(clip.frame_count - 2, a + max_span);
            for (int b = a + min_span; b <= b_hi; b += 2) {
                const float c = loop_pair_cost(clip, a, b);
                if (c < best_cost) {
                    best_cost = c;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        const int ca = best_a, cb = best_b;
        for (int a = std::max(1, ca - 2); a <= std::min(clip.frame_count - 2, ca + 2); ++a) {
            for (int b = std::max(a + min_span, cb - 2); b <= std::min(clip.frame_count - 2, cb + 2); ++b) {
                const float c = loop_pair_cost(clip, a, b);
                if (c < best_cost) {
                    best_cost = c;
                    best_a = a;
                    best_b = b;
                }
            }
        }
    } else {
        best_cost = loop_pair_cost(clip, 0, clip.frame_count - 1);
    }

    clip.loop_match_cost = best_cost;

    // Heuristic threshold: ~0.035 corresponds to small average per-joint angle + velocity mismatch
    constexpr float kLoopCostThreshold = 0.035f;
    if (requested == PlaybackMode::Auto && best_cost > kLoopCostThreshold) {
        clip.mode = PlaybackMode::OneShot;
        return;
    }

    clip.mode = PlaybackMode::Loop;
    clip.source_frame_start = best_a;
    clip.source_frame_end = best_b;

    const int new_frames = best_b - best_a + 1;
    const int S = clip.stride;
    const std::size_t new_total = static_cast<std::size_t>(new_frames) * static_cast<std::size_t>(S);

    std::vector<float> tx(new_total), ty(new_total), tz(new_total);
    std::vector<float> qx(new_total), qy(new_total), qz(new_total), qw(new_total);
    std::vector<uint64_t> pq(new_total);

    const std::size_t src_off = static_cast<std::size_t>(best_a) * static_cast<std::size_t>(S);
    std::copy_n(clip.tx.data() + src_off, new_total, tx.data());
    std::copy_n(clip.ty.data() + src_off, new_total, ty.data());
    std::copy_n(clip.tz.data() + src_off, new_total, tz.data());
    std::copy_n(clip.qx.data() + src_off, new_total, qx.data());
    std::copy_n(clip.qy.data() + src_off, new_total, qy.data());
    std::copy_n(clip.qz.data() + src_off, new_total, qz.data());
    std::copy_n(clip.qw.data() + src_off, new_total, qw.data());
    std::copy_n(clip.packed_q.data() + src_off, new_total, pq.data());

    // Seam cross-fade over the last `seam` frames into frame 0 so the wrap is C1-smooth
    const int seam = std::min(16, std::max(2, new_frames / 6));
    for (int k = 0; k < seam; ++k) {
        const int f = new_frames - seam + k;
        // Smoothstep ramp from 0 -> 1 across the seam
        const float u = static_cast<float>(k + 1) / static_cast<float>(seam);
        const float alpha = u * u * (3.0f - 2.0f * u);
        const std::size_t bf = static_cast<std::size_t>(f) * static_cast<std::size_t>(S);

        // Blend root Y height smoothly (keep root XZ moving continuously)
        ty[bf] = (1.0f - alpha) * ty[bf] + alpha * ty[0];

        for (int j = 0; j < clip.joint_count; ++j) {
            const std::size_t i = bf + static_cast<std::size_t>(j);
            const std::size_t i0 = static_cast<std::size_t>(j);
            if (j > 0) {
                tx[i] = (1.0f - alpha) * tx[i] + alpha * tx[i0];
                ty[i] = (1.0f - alpha) * ty[i] + alpha * ty[i0];
                tz[i] = (1.0f - alpha) * tz[i] + alpha * tz[i0];
            }
            const Quat qa{qx[i], qy[i], qz[i], qw[i]};
            const Quat qb{qx[i0], qy[i0], qz[i0], qw[i0]};
            const Quat qm = quat_nlerp_scalar(qa, qb, alpha);
            qx[i] = qm.x; qy[i] = qm.y; qz[i] = qm.z; qw[i] = qm.w;
            pq[i] = pack_smallest_three(qm);
        }
    }

    clip.frame_count = new_frames;
    clip.tx = std::move(tx);
    clip.ty = std::move(ty);
    clip.tz = std::move(tz);
    clip.qx = std::move(qx);
    clip.qy = std::move(qy);
    clip.qz = std::move(qz);
    clip.qw = std::move(qw);
    clip.packed_q = std::move(pq);
}

inline CookedClip cook_bvh(
    const BvhAsset& bvh,
    PlaybackMode requested_mode = PlaybackMode::Auto,
    bool trim_leading_tpose = true) {
    const int start_frame = (trim_leading_tpose && is_leading_tpose_frame(bvh)) ? 1 : 0;

    CookedClip clip;
    clip.joint_count = static_cast<int>(bvh.joints.size());
    clip.frame_count = bvh.frame_count - start_frame;
    clip.stride = ((clip.joint_count + 7) / 8) * 8;
    clip.frame_time = bvh.frame_time;
    clip.parent.resize(static_cast<std::size_t>(clip.joint_count));
    clip.names.resize(static_cast<std::size_t>(clip.joint_count));

    for (int j = 0; j < clip.joint_count; ++j) {
        clip.parent[static_cast<std::size_t>(j)] = bvh.joints[static_cast<std::size_t>(j)].parent;
        clip.names[static_cast<std::size_t>(j)] = bvh.joints[static_cast<std::size_t>(j)].name;
    }

    const std::size_t total = static_cast<std::size_t>(clip.frame_count) * static_cast<std::size_t>(clip.stride);
    clip.tx.assign(total, 0.0f);
    clip.ty.assign(total, 0.0f);
    clip.tz.assign(total, 0.0f);
    clip.qx.assign(total, 0.0f);
    clip.qy.assign(total, 0.0f);
    clip.qz.assign(total, 0.0f);
    clip.qw.assign(total, 1.0f);
    clip.packed_q.assign(total, pack_smallest_three({0.0f, 0.0f, 0.0f, 1.0f}));

    for (int f = 0; f < clip.frame_count; ++f) {
        const float* frame_data = bvh.motion.data()
            + static_cast<std::size_t>(f + start_frame) * static_cast<std::size_t>(bvh.total_channels);
        const std::size_t dst_base = static_cast<std::size_t>(f) * static_cast<std::size_t>(clip.stride);

        for (int j = 0; j < clip.joint_count; ++j) {
            const auto& joint = bvh.joints[static_cast<std::size_t>(j)];
            float px = joint.offset[0];
            float py = joint.offset[1];
            float pz = joint.offset[2];
            Quat q{0.0f, 0.0f, 0.0f, 1.0f};

            for (int c = 0; c < joint.channel_count; ++c) {
                const float v = frame_data[joint.channel_offset + c];
                const Channel ch = joint.channels[static_cast<std::size_t>(c)];
                switch (ch) {
                    case Channel::Xpos: px = joint.offset[0] + v; break;
                    case Channel::Ypos: py = joint.offset[1] + v; break;
                    case Channel::Zpos: pz = joint.offset[2] + v; break;
                    case Channel::Xrot:
                    case Channel::Yrot:
                    case Channel::Zrot:
                        // BVH applies rotations in listed channel order (R = R0 * R1 * R2)
                        q = quat_mul_scalar(q, quat_axis_deg(ch, v));
                        break;
                }
            }
            q = quat_normalize_scalar(q);
            const std::size_t idx = dst_base + static_cast<std::size_t>(j);
            clip.tx[idx] = px;
            clip.ty[idx] = py;
            clip.tz[idx] = pz;
            clip.qx[idx] = q.x;
            clip.qy[idx] = q.y;
            clip.qz[idx] = q.z;
            clip.qw[idx] = q.w;
            clip.packed_q[idx] = pack_smallest_three(q);
        }
    }

    analyze_and_finalize_loop(clip, requested_mode);
    return clip;
}

/// SoA Pose buffer for a single character (padded to multiple of 8 joints).
struct PoseSoA {
    int count = 0;
    int stride = 0;
    std::vector<float> tx, ty, tz;
    std::vector<float> qx, qy, qz, qw;

    void resize(int n) {
        count = n;
        stride = ((n + 7) / 8) * 8;
        tx.assign(static_cast<std::size_t>(stride), 0.0f);
        ty.assign(static_cast<std::size_t>(stride), 0.0f);
        tz.assign(static_cast<std::size_t>(stride), 0.0f);
        qx.assign(static_cast<std::size_t>(stride), 0.0f);
        qy.assign(static_cast<std::size_t>(stride), 0.0f);
        qz.assign(static_cast<std::size_t>(stride), 0.0f);
        qw.assign(static_cast<std::size_t>(stride), 1.0f);
    }
};

/// SoA Crowd Pose buffer for N characters sharing a skeleton:
/// Layout: [joint * char_stride + character] — contiguous across characters for 100% SIMD FK!
struct CrowdPoseSoA {
    int joint_count = 0;
    int char_count = 0;
    int char_stride = 0;
    std::vector<float> tx, ty, tz;
    std::vector<float> qx, qy, qz, qw;

    void resize(int joints, int chars) {
        joint_count = joints;
        char_count = chars;
        char_stride = ((chars + 7) / 8) * 8;
        const std::size_t total = static_cast<std::size_t>(joints) * static_cast<std::size_t>(char_stride);
        tx.assign(total, 0.0f);
        ty.assign(total, 0.0f);
        tz.assign(total, 0.0f);
        qx.assign(total, 0.0f);
        qy.assign(total, 0.0f);
        qz.assign(total, 0.0f);
        qw.assign(total, 1.0f);
    }
};

/// Compute frame bracket (f0, f1) and interpolation factor alpha in [0, 1].
/// Wraps seamlessly for PlaybackMode::Loop, or clamps to [0, duration] for PlaybackMode::OneShot.
inline void frame_bracket(const CookedClip& clip, float time_sec, int& f0, int& f1, float& alpha) noexcept {
    if (clip.frame_count <= 1) {
        f0 = f1 = 0;
        alpha = 0.0f;
        return;
    }
    const float dur = clip.duration();
    float t = time_sec;
    if (clip.mode == PlaybackMode::Loop) {
        t = std::fmod(time_sec, dur);
        if (t < 0.0f) t += dur;
    } else {
        t = std::clamp(time_sec, 0.0f, dur);
    }
    const float fpos = t / clip.frame_time;
    f0 = static_cast<int>(fpos);
    if (f0 >= clip.frame_count - 1) {
        f0 = clip.frame_count - 2;
        f1 = clip.frame_count - 1;
        alpha = 1.0f;
        return;
    }
    f1 = f0 + 1;
    alpha = fpos - static_cast<float>(f0);
}

/// Find the normalized phase offset in [0, 1) that best aligns clip_b's stride cycle
/// with clip_a (so left/right leg phases match during Walk <-> Run cross-fading).
inline float find_best_phase_offset(const CookedClip& a, const CookedClip& b) noexcept {
    if (a.frame_count < 2 || b.frame_count < 2 || a.joint_count != b.joint_count) return 0.0f;
    const int J = a.joint_count;
    const int start_j = (J > 1) ? 1 : 0;
    constexpr int kSteps = 64;
    constexpr int kSamples = 16;

    float best_offset = 0.0f;
    float best_cost = 1e9f;

    for (int s = 0; s < kSteps; ++s) {
        const float off = static_cast<float>(s) / static_cast<float>(kSteps);
        float cost = 0.0f;
        for (int k = 0; k < kSamples; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(kSamples);
            const float ub = std::fmod(u + off, 1.0f);
            const int fa = std::min(static_cast<int>(u * static_cast<float>(a.frame_count - 1)), a.frame_count - 1);
            const int fb = std::min(static_cast<int>(ub * static_cast<float>(b.frame_count - 1)), b.frame_count - 1);
            const std::size_t ba = static_cast<std::size_t>(fa) * static_cast<std::size_t>(a.stride);
            const std::size_t bb = static_cast<std::size_t>(fb) * static_cast<std::size_t>(b.stride);
            for (int j = start_j; j < J; ++j) {
                const std::size_t ia = ba + static_cast<std::size_t>(j);
                const std::size_t ib = bb + static_cast<std::size_t>(j);
                const float d = std::fabs(a.qx[ia] * b.qx[ib] + a.qy[ia] * b.qy[ib]
                                        + a.qz[ia] * b.qz[ib] + a.qw[ia] * b.qw[ib]);
                cost += (1.0f - std::min(d, 1.0f));
            }
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_offset = off;
        }
    }
    return best_offset;
}

// Reference scalar implementations for accuracy verification and benchmarking
inline void sample_pose_scalar(const CookedClip& clip, float time_sec, PoseSoA& out) noexcept {
    int f0 = 0, f1 = 0;
    float a = 0.0f;
    frame_bracket(clip, time_sec, f0, f1, a);
    const std::size_t b0 = static_cast<std::size_t>(f0) * static_cast<std::size_t>(clip.stride);
    const std::size_t b1 = static_cast<std::size_t>(f1) * static_cast<std::size_t>(clip.stride);
    const float om = 1.0f - a;

    for (int j = 0; j < clip.joint_count; ++j) {
        const std::size_t i0 = b0 + static_cast<std::size_t>(j);
        const std::size_t i1 = b1 + static_cast<std::size_t>(j);
        const std::size_t ji = static_cast<std::size_t>(j);
        out.tx[ji] = om * clip.tx[i0] + a * clip.tx[i1];
        out.ty[ji] = om * clip.ty[i0] + a * clip.ty[i1];
        out.tz[ji] = om * clip.tz[i0] + a * clip.tz[i1];

        const float dot = clip.qx[i0] * clip.qx[i1] + clip.qy[i0] * clip.qy[i1]
                        + clip.qz[i0] * clip.qz[i1] + clip.qw[i0] * clip.qw[i1];
        const float s = (dot < 0.0f) ? -1.0f : 1.0f;
        const float x = om * clip.qx[i0] + a * (s * clip.qx[i1]);
        const float y = om * clip.qy[i0] + a * (s * clip.qy[i1]);
        const float z = om * clip.qz[i0] + a * (s * clip.qz[i1]);
        const float w = om * clip.qw[i0] + a * (s * clip.qw[i1]);
        const float inv = 1.0f / std::sqrt(std::max(x * x + y * y + z * z + w * w, 1e-12f));
        out.qx[ji] = x * inv;
        out.qy[ji] = y * inv;
        out.qz[ji] = z * inv;
        out.qw[ji] = w * inv;
    }
}

inline void blend_poses_scalar(const PoseSoA& a, const PoseSoA& b, float w, PoseSoA& out) noexcept {
    const float om = 1.0f - w;
    for (int j = 0; j < a.count; ++j) {
        const std::size_t ji = static_cast<std::size_t>(j);
        out.tx[ji] = om * a.tx[ji] + w * b.tx[ji];
        out.ty[ji] = om * a.ty[ji] + w * b.ty[ji];
        out.tz[ji] = om * a.tz[ji] + w * b.tz[ji];

        const float dot = a.qx[ji] * b.qx[ji] + a.qy[ji] * b.qy[ji]
                        + a.qz[ji] * b.qz[ji] + a.qw[ji] * b.qw[ji];
        const float s = (dot < 0.0f) ? -1.0f : 1.0f;
        const float x = om * a.qx[ji] + w * (s * b.qx[ji]);
        const float y = om * a.qy[ji] + w * (s * b.qy[ji]);
        const float z = om * a.qz[ji] + w * (s * b.qz[ji]);
        const float ww = om * a.qw[ji] + w * (s * b.qw[ji]);
        const float inv = 1.0f / std::sqrt(std::max(x * x + y * y + z * z + ww * ww, 1e-12f));
        out.qx[ji] = x * inv;
        out.qy[ji] = y * inv;
        out.qz[ji] = z * inv;
        out.qw[ji] = ww * inv;
    }
}

inline void compute_fk_crowd_scalar(
    const CrowdPoseSoA& local, const std::vector<int>& parents, CrowdPoseSoA& world) noexcept {
    const int stride = local.char_stride;
    for (int j = 0; j < local.joint_count; ++j) {
        const int p = parents[static_cast<std::size_t>(j)];
        const std::size_t joff = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride);
        if (p < 0) {
            for (int c = 0; c < local.char_count; ++c) {
                const std::size_t i = joff + static_cast<std::size_t>(c);
                world.tx[i] = local.tx[i];
                world.ty[i] = local.ty[i];
                world.tz[i] = local.tz[i];
                world.qx[i] = local.qx[i];
                world.qy[i] = local.qy[i];
                world.qz[i] = local.qz[i];
                world.qw[i] = local.qw[i];
            }
        } else {
            const std::size_t poff = static_cast<std::size_t>(p) * static_cast<std::size_t>(stride);
            for (int c = 0; c < local.char_count; ++c) {
                const std::size_t ci = static_cast<std::size_t>(c);
                const std::size_t wi = joff + ci;
                const std::size_t pi = poff + ci;
                const Quat pq{world.qx[pi], world.qy[pi], world.qz[pi], world.qw[pi]};
                const Quat lq{local.qx[wi], local.qy[wi], local.qz[wi], local.qw[wi]};
                const Vec3 lv{local.tx[wi], local.ty[wi], local.tz[wi]};
                const Vec3 rv = quat_rotate_scalar(pq, lv);
                world.tx[wi] = world.tx[pi] + rv.x;
                world.ty[wi] = world.ty[pi] + rv.y;
                world.tz[wi] = world.tz[pi] + rv.z;
                const Quat wq = quat_mul_scalar(pq, lq);
                world.qx[wi] = wq.x;
                world.qy[wi] = wq.y;
                world.qz[wi] = wq.z;
                world.qw[wi] = wq.w;
            }
        }
    }
}

} // namespace anim
