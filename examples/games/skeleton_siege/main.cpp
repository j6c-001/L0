#include "anim_kernels.h"
#include "bvh.h"
#include "kernels.h"

#include <GLFW/glfw3.h>
#include <GL/gl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    if (ec || bin_dir.empty()) bin_dir = fs::weakly_canonical(argv0 ? argv0 : ".", ec).parent_path();
    const fs::path beside = bin_dir / "assets" / filename;
    if (fs::is_regular_file(beside, ec)) return beside;
#ifdef L01Q_SIEGE_SOURCE_ASSETS_DIR
    const fs::path src = fs::path(L01Q_SIEGE_SOURCE_ASSETS_DIR) / filename;
    if (fs::is_regular_file(src, ec)) return src;
#endif
    return filename;
}

struct FastRng {
    uint64_t s = 0xD1B54A32D192ED03ULL;
    uint32_t next_u32() noexcept {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float next_f() noexcept { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f; }
    float range(float lo, float hi) noexcept { return lo + (hi - lo) * next_f(); }
};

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
    float sx = -fz, sy = 0.0f, sz = fx;
    const float sl = std::sqrt(sx * sx + sz * sz);
    if (sl > 1e-6f) { sx /= sl; sz /= sl; }
    const float ux = sy * fz - sz * fy;
    const float uy = sz * fx - sx * fz;
    const float uz = sx * fy - sy * fx;
    float m[16] = {
        sx, ux, -fx, 0.0f,
        sy, uy, -fy, 0.0f,
        sz, uz, -fz, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    m[12] = -(sx * ex + sy * ey + sz * ez);
    m[13] = -(ux * ex + uy * ey + uz * ez);
    m[14] =  (fx * ex + fy * ey + fz * ez);
    glMatrixMode(GL_MODELVIEW);
    glLoadMatrixf(m);
}

void draw_box(float cx, float cy, float cz, float hx, float hy, float hz, float r, float g, float b) {
    const float x0 = cx - hx, x1 = cx + hx;
    const float y0 = cy - hy, y1 = cy + hy;
    const float z0 = cz - hz, z1 = cz + hz;
    glBegin(GL_QUADS);
    // Top (brighter)
    glColor3f(r * 1.15f, g * 1.15f, b * 1.15f);
    glVertex3f(x0, y1, z0); glVertex3f(x1, y1, z0); glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1);
    // Sides
    glColor3f(r * 0.85f, g * 0.85f, b * 0.85f);
    glVertex3f(x0, y0, z1); glVertex3f(x1, y0, z1); glVertex3f(x1, y1, z1); glVertex3f(x0, y1, z1);
    glVertex3f(x0, y0, z0); glVertex3f(x0, y1, z0); glVertex3f(x1, y1, z0); glVertex3f(x1, y0, z0);
    glColor3f(r * 0.70f, g * 0.70f, b * 0.70f);
    glVertex3f(x0, y0, z0); glVertex3f(x0, y0, z1); glVertex3f(x0, y1, z1); glVertex3f(x0, y1, z0);
    glVertex3f(x1, y0, z0); glVertex3f(x1, y1, z0); glVertex3f(x1, y1, z1); glVertex3f(x1, y0, z1);
    glEnd();
}

enum class CellKind : uint8_t { Open = 0, Wall = 1, Destructible = 2 };

struct SiegeGame {
    static constexpr int kGridN = 40;
    static constexpr int kCells = kGridN * kGridN;
    static constexpr float kCell = 6.0f;
    static constexpr float kWorldHalf = kGridN * kCell * 0.5f;
    static constexpr float kSkelScale = 0.28f; // CMU ~32 units -> ~9.0 world units tall

    static constexpr int kMaxNpcs = 512;
    static constexpr int kMaxChars = kMaxNpcs + 1; // index 0 = player, 1..active_npcs = NPCs
    static constexpr int kMaxBullets = 1024;
    static constexpr int kMaxParticles = 32768;

    bool use_l01q = true;
    bool third_person = false;
    bool show_flow = false;
    int active_npcs = 128;
    float time_sec = 0.0f;
    int kills = 0;
    int barricades_broken = 0;

    // Player state
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float pvy = 0.0f;
    float p_yaw = 0.0f;
    float p_hp = 100.0f;
    float p_phase = 0.0f;
    float p_blend = 0.0f;
    float p_move_w = 0.0f; // 0 = Idle, 1 = Walk/Run
    float p_crouch = 0.0f;
    bool  p_jumping = false;
    float p_jump_t = 0.0f;
    float p_fire_cd = 0.0f;
    float p_blast_cd = 0.0f;
    float aim_x = 0.0f, aim_y = 5.0f, aim_z = 20.0f;
    double mouse_x = 640.0, mouse_y = 380.0;
    float cam_yaw = 0.0f, cam_pitch = 0.18f;
    int last_player_cell = -1;

    // Closed-world Nav Grid + Destructibles (SoA for L01Q kNavRelax & kNavGradient!)
    std::vector<CellKind> cell_kind;
    std::vector<float> cell_hp;
    std::vector<float> nav_blocked;
    std::vector<float> nav_d0, nav_d1;
    std::vector<float> nav_dn, nav_ds, nav_de, nav_dw;
    std::vector<float> flow_x, flow_z;
    bool nav_dirty = true;

    // SoA NPCs (0..kMaxNpcs-1)
    std::vector<float> nx, nz, nvx, nvz, nyaw, nhp, nphase, nblend, nmove_w, nfx, nfz, nlos;
    std::vector<float> npref_r, nmax_spd, nseed, nfire_cd, nscale, ncrouch, nhit_flash;
    std::vector<uint8_t> narchetype; // 0=Trooper, 1=Rusher, 2=Heavy, 3=Stalker

    // SoA 2-Bone Arm IK buffers (player = 0, NPCs = 1..active_npcs)
    std::vector<float> ik_sx, ik_sy, ik_sz, ik_tx, ik_ty, ik_tz, ik_l1, ik_l2, ik_w;
    std::vector<float> ik_ex, ik_ey, ik_ez, ik_hx, ik_hy, ik_hz;

    // SoA 3D Projectiles
    std::vector<float> bx, by, bz, bvx, bvy, bvz, blife;
    std::vector<uint8_t> bowner; // 0=player, 1=npc, 2=heavy_breacher
    int bullet_cur = 0;

    // SoA 3D Explosion & Bone-Shard Particles
    std::vector<float> ptx, pty, ptz, ptvx, ptvy, ptvz, ptlife, ptr, ptg, ptb, ptsize;
    int particle_cur = 0;

    // BVH Clips & Crowd Pose Buffers
    anim::CookedClip idle_clip, walk_clip, run_clip, jump_clip, heavy_clip;
    float run_phase_off = 0.0f;
    float heavy_phase_off = 0.0f;
    int j_rarm = -1, j_rforearm = -1, j_rhand = -1;
    anim::PoseSoA tmp_idle, tmp_a, tmp_b, tmp_loco, tmp_out;
    anim::CrowdPoseSoA crowd_local, crowd_world;

    FastRng rng;

    int world_to_gx(float x) const noexcept {
        return std::clamp(static_cast<int>(std::floor((x + kWorldHalf) / kCell)), 0, kGridN - 1);
    }
    int world_to_gz(float z) const noexcept {
        return std::clamp(static_cast<int>(std::floor((z + kWorldHalf) / kCell)), 0, kGridN - 1);
    }
    float gx_to_world(int gx) const noexcept { return (static_cast<float>(gx) + 0.5f) * kCell - kWorldHalf; }
    float gz_to_world(int gz) const noexcept { return (static_cast<float>(gz) + 0.5f) * kCell - kWorldHalf; }

    bool is_blocked_cell(int gx, int gz) const noexcept {
        if (gx < 0 || gz < 0 || gx >= kGridN || gz >= kGridN) return true;
        return cell_kind[static_cast<std::size_t>(gz * kGridN + gx)] != CellKind::Open;
    }

    bool has_los_xz(float x0, float z0, float x1, float z1) const noexcept {
        const float dx = x1 - x0, dz = z1 - z0;
        const float dist = std::sqrt(dx * dx + dz * dz);
        const int steps = std::min(48, std::max(1, static_cast<int>(dist / (kCell * 0.65f))));
        for (int s = 1; s < steps; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(steps);
            if (is_blocked_cell(world_to_gx(x0 + dx * u), world_to_gz(z0 + dz * u))) return false;
        }
        return true;
    }

    void load_clips(const char* argv0) {
        idle_clip  = anim::cook_bvh(anim::load_bvh(find_asset(argv0, "cmu_80_01_idle.bvh")),  anim::PlaybackMode::Loop);
        walk_clip  = anim::cook_bvh(anim::load_bvh(find_asset(argv0, "cmu_02_01_walk.bvh")),  anim::PlaybackMode::Loop);
        run_clip   = anim::cook_bvh(anim::load_bvh(find_asset(argv0, "cmu_09_01_run.bvh")),   anim::PlaybackMode::Loop);
        jump_clip  = anim::cook_bvh(anim::load_bvh(find_asset(argv0, "cmu_16_01_jump.bvh")),  anim::PlaybackMode::OneShot);
        heavy_clip = anim::cook_bvh(anim::load_bvh(find_asset(argv0, "cmu_17_02_heavy.bvh")), anim::PlaybackMode::Loop);

        // Hybrid Idle: damp leg rotation drift 40% toward frame 0 so feet stay planted while upper body breathes naturally
        for (int f = 1; f < idle_clip.frame_count; ++f) {
            const std::size_t bf = static_cast<std::size_t>(f) * static_cast<std::size_t>(idle_clip.stride);
            for (int j = 1; j <= std::min(10, idle_clip.joint_count - 1); ++j) {
                const std::size_t i  = bf + static_cast<std::size_t>(j);
                const std::size_t i0 = static_cast<std::size_t>(j);
                const anim::Quat qf{idle_clip.qx[i], idle_clip.qy[i], idle_clip.qz[i], idle_clip.qw[i]};
                const anim::Quat q0{idle_clip.qx[i0], idle_clip.qy[i0], idle_clip.qz[i0], idle_clip.qw[i0]};
                const anim::Quat qm = anim::quat_nlerp_scalar(qf, q0, 0.40f);
                idle_clip.qx[i] = qm.x; idle_clip.qy[i] = qm.y; idle_clip.qz[i] = qm.z; idle_clip.qw[i] = qm.w;
            }
        }

        run_phase_off   = anim::find_best_phase_offset(walk_clip, run_clip);
        heavy_phase_off = anim::find_best_phase_offset(walk_clip, heavy_clip);

        for (int j = 0; j < walk_clip.joint_count; ++j) {
            if (walk_clip.names[j] == "RightArm")     j_rarm = j;
            if (walk_clip.names[j] == "RightForeArm") j_rforearm = j;
            if (walk_clip.names[j] == "RightHand")    j_rhand = j;
        }

        tmp_idle.resize(walk_clip.joint_count);
        tmp_a.resize(walk_clip.joint_count);
        tmp_b.resize(walk_clip.joint_count);
        tmp_loco.resize(walk_clip.joint_count);
        tmp_out.resize(walk_clip.joint_count);
        crowd_local.resize(walk_clip.joint_count, kMaxChars);
        crowd_world.resize(walk_clip.joint_count, kMaxChars);
    }

    void init_buffers() {
        cell_kind.assign(kCells, CellKind::Open);
        cell_hp.assign(kCells, 0.0f);
        nav_blocked.assign(kCells, 0.0f);
        nav_d0.assign(kCells, 1e5f); nav_d1.assign(kCells, 1e5f);
        nav_dn.assign(kCells, 1e5f); nav_ds.assign(kCells, 1e5f);
        nav_de.assign(kCells, 1e5f); nav_dw.assign(kCells, 1e5f);
        flow_x.assign(kCells, 0.0f); flow_z.assign(kCells, 0.0f);

        nx.assign(kMaxNpcs, 0); nz.assign(kMaxNpcs, 0);
        nvx.assign(kMaxNpcs, 0); nvz.assign(kMaxNpcs, 0);
        nyaw.assign(kMaxNpcs, 0); nhp.assign(kMaxNpcs, 0);
        nphase.assign(kMaxNpcs, 0); nblend.assign(kMaxNpcs, 0); nmove_w.assign(kMaxNpcs, 0);
        nfx.assign(kMaxNpcs, 0); nfz.assign(kMaxNpcs, 0); nlos.assign(kMaxNpcs, 0);
        npref_r.assign(kMaxNpcs, 38.0f); nmax_spd.assign(kMaxNpcs, 18.0f);
        nseed.assign(kMaxNpcs, 0); nfire_cd.assign(kMaxNpcs, 1.0f);
        nscale.assign(kMaxNpcs, 1.0f); ncrouch.assign(kMaxNpcs, 0.0f);
        nhit_flash.assign(kMaxNpcs, 0.0f);
        narchetype.assign(kMaxNpcs, 0);

        ik_sx.assign(kMaxChars, 0); ik_sy.assign(kMaxChars, 0); ik_sz.assign(kMaxChars, 0);
        ik_tx.assign(kMaxChars, 0); ik_ty.assign(kMaxChars, 0); ik_tz.assign(kMaxChars, 0);
        ik_l1.assign(kMaxChars, 2.2f); ik_l2.assign(kMaxChars, 2.0f); ik_w.assign(kMaxChars, 0);
        ik_ex.assign(kMaxChars, 0); ik_ey.assign(kMaxChars, 0); ik_ez.assign(kMaxChars, 0);
        ik_hx.assign(kMaxChars, 0); ik_hy.assign(kMaxChars, 0); ik_hz.assign(kMaxChars, 0);

        bx.assign(kMaxBullets, 0); by.assign(kMaxBullets, 0); bz.assign(kMaxBullets, 0);
        bvx.assign(kMaxBullets, 0); bvy.assign(kMaxBullets, 0); bvz.assign(kMaxBullets, 0);
        blife.assign(kMaxBullets, 0); bowner.assign(kMaxBullets, 0);

        ptx.assign(kMaxParticles, 0); pty.assign(kMaxParticles, 0); ptz.assign(kMaxParticles, 0);
        ptvx.assign(kMaxParticles, 0); ptvy.assign(kMaxParticles, 0); ptvz.assign(kMaxParticles, 0);
        ptlife.assign(kMaxParticles, 0);
        ptr.assign(kMaxParticles, 1); ptg.assign(kMaxParticles, 1); ptb.assign(kMaxParticles, 1);
        ptsize.assign(kMaxParticles, 4.0f);
    }

    void build_arena() {
        std::fill(cell_kind.begin(), cell_kind.end(), CellKind::Open);
        std::fill(cell_hp.begin(), cell_hp.end(), 0.0f);
        auto set_cell = [&](int gx, int gz, CellKind k, float hp = 0.0f) {
            if (gx < 0 || gz < 0 || gx >= kGridN || gz >= kGridN) return;
            const std::size_t idx = static_cast<std::size_t>(gz * kGridN + gx);
            cell_kind[idx] = k;
            cell_hp[idx] = hp;
        };

        // Closed outer perimeter walls
        for (int i = 0; i < kGridN; ++i) {
            set_cell(i, 0, CellKind::Wall); set_cell(i, kGridN - 1, CellKind::Wall);
            set_cell(0, i, CellKind::Wall); set_cell(kGridN - 1, i, CellKind::Wall);
        }

        // Cross-shaped interior rooms/corridors with destructible barricades blocking shortcuts!
        for (int i = 5; i < kGridN - 5; ++i) {
            if (std::abs(i - 20) <= 3) continue; // open central plaza
            if (i == 11 || i == 12 || i == 27 || i == 28) {
                // Destructible barricades sealing side choke points!
                set_cell(i, 13, CellKind::Destructible, 55.0f);
                set_cell(i, 26, CellKind::Destructible, 55.0f);
                set_cell(13, i, CellKind::Destructible, 55.0f);
                set_cell(26, i, CellKind::Destructible, 55.0f);
            } else {
                set_cell(i, 13, CellKind::Wall);
                set_cell(i, 26, CellKind::Wall);
                set_cell(13, i, CellKind::Wall);
                set_cell(26, i, CellKind::Wall);
            }
        }
        // Central cover crates (destructible!)
        for (int dx : {-3, 3}) {
            for (int dz : {-3, 3}) {
                set_cell(20 + dx, 20 + dz, CellKind::Destructible, 45.0f);
            }
        }

        for (int i = 0; i < kCells; ++i) {
            nav_blocked[i] = (cell_kind[i] != CellKind::Open) ? 1.0f : 0.0f;
        }
        nav_dirty = true;
    }

    void spawn_npc(int i) {
        // Spawn in one of the 4 outer rooms
        for (int tries = 0; tries < 32; ++tries) {
            const int gx = static_cast<int>(rng.next_u32() % (kGridN - 4)) + 2;
            const int gz = static_cast<int>(rng.next_u32() % (kGridN - 4)) + 2;
            if (is_blocked_cell(gx, gz)) continue;
            const float wx = gx_to_world(gx), wz = gz_to_world(gz);
            if ((wx - px) * (wx - px) + (wz - pz) * (wz - pz) < 42.0f * 42.0f) continue;

            nx[i] = wx; nz[i] = wz;
            nvx[i] = nvz[i] = 0.0f;
            nphase[i] = rng.range(0.0f, 1.0f);
            nseed[i] = rng.range(0.0f, 6.283f);
            nfire_cd[i] = rng.range(0.4f, 2.2f);
            nhit_flash[i] = 0.0f;

            // Assign archetype: 45% Trooper, 25% Rusher, 15% Heavy Breacher, 15% Stalker Sniper
            const uint32_t roll = rng.next_u32() % 20;
            if (roll < 9) {
                narchetype[i] = 0; nhp[i] = 35.0f; nmax_spd[i] = 17.0f; npref_r[i] = 36.0f; nscale[i] = 1.00f; ncrouch[i] = 0.0f;
            } else if (roll < 14) {
                narchetype[i] = 1; nhp[i] = 25.0f; nmax_spd[i] = 26.0f; npref_r[i] = 14.0f; nscale[i] = 0.92f; ncrouch[i] = 0.0f;
            } else if (roll < 17) {
                narchetype[i] = 2; nhp[i] = 85.0f; nmax_spd[i] = 12.5f; npref_r[i] = 44.0f; nscale[i] = 1.30f; ncrouch[i] = 0.0f;
            } else {
                narchetype[i] = 3; nhp[i] = 30.0f; nmax_spd[i] = 14.0f; npref_r[i] = 68.0f; nscale[i] = 0.96f; ncrouch[i] = 0.75f;
            }
            return;
        }
        nhp[i] = 0.0f;
    }

    void reset() {
        px = 0.0f; py = 0.0f; pz = 0.0f; pvy = 0.0f;
        p_hp = 100.0f; p_jumping = false; p_crouch = 0.0f;
        kills = 0; barricades_broken = 0;
        build_arena();
        std::fill(blife.begin(), blife.end(), 0.0f);
        std::fill(ptlife.begin(), ptlife.end(), 0.0f);
        for (int i = 0; i < kMaxNpcs; ++i) {
            if (i < active_npcs) spawn_npc(i);
            else nhp[i] = 0.0f;
        }
    }

    void emit_particles(float x, float y, float z, int count, float r, float g, float b, float spd, float size = 4.5f) {
        for (int k = 0; k < count; ++k) {
            const int idx = particle_cur++ & (kMaxParticles - 1);
            const float th = rng.range(0.0f, 6.2831853f);
            const float up = rng.range(0.25f, 1.0f);
            const float v  = rng.range(spd * 0.35f, spd);
            ptx[idx] = x; pty[idx] = std::max(0.4f, y); ptz[idx] = z;
            ptvx[idx] = std::cos(th) * v * (1.0f - up * 0.4f);
            ptvy[idx] = up * v;
            ptvz[idx] = std::sin(th) * v * (1.0f - up * 0.4f);
            ptlife[idx] = rng.range(0.45f, 1.35f);
            ptr[idx] = r; ptg[idx] = g; ptb[idx] = b;
            ptsize[idx] = size;
        }
    }

    /// Explode an NPC's 31-bone skeleton directly from its world-space FK joint positions!
    void explode_npc_skeleton(int npc_idx) {
        const int ci = npc_idx + 1;
        const int stride = crowd_world.char_stride;
        float cr = 0.3f, cg = 0.9f, cb = 1.0f;
        if (narchetype[npc_idx] == 1)      { cr = 1.0f; cg = 0.55f; cb = 0.15f; }
        else if (narchetype[npc_idx] == 2) { cr = 1.0f; cg = 0.20f; cb = 0.25f; }
        else if (narchetype[npc_idx] == 3) { cr = 0.85f; cg = 0.35f; cb = 1.0f; }

        // Spawn glowing bone shards from every joint of the exploded skeleton!
        for (int j = 0; j < walk_clip.joint_count; j += 2) {
            const std::size_t ji = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(ci);
            emit_particles(crowd_world.tx[ji], crowd_world.ty[ji], crowd_world.tz[ji], 3, cr, cg, cb, 28.0f, 5.5f);
        }
        // Bright white-gold core flash burst
        emit_particles(nx[npc_idx], 4.5f, nz[npc_idx], 28, 1.0f, 0.88f, 0.35f, 38.0f, 6.5f);
    }

    void fire_bullet(float x, float y, float z, float dx, float dy, float dz, float spd, uint8_t owner) {
        const int idx = bullet_cur++ & (kMaxBullets - 1);
        const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
        bx[idx] = x; by[idx] = y; bz[idx] = z;
        bvx[idx] = dx * inv * spd;
        bvy[idx] = dy * inv * spd;
        bvz[idx] = dz * inv * spd;
        blife[idx] = 1.6f;
        bowner[idx] = owner;
    }

    void damage_destructible(int cell_idx, float dmg) {
        if (cell_kind[cell_idx] != CellKind::Destructible) return;
        cell_hp[cell_idx] -= dmg;
        const int gx = cell_idx % kGridN;
        const int gz = cell_idx / kGridN;
        const float wx = gx_to_world(gx), wz = gz_to_world(gz);
        emit_particles(wx, 4.0f, wz, 10, 1.0f, 0.7f, 0.2f, 20.0f, 5.0f);
        if (cell_hp[cell_idx] <= 0.0f) {
            cell_kind[cell_idx] = CellKind::Open;
            nav_blocked[cell_idx] = 0.0f;
            nav_dirty = true; // Trigger instant L01Q nav-field re-routing!
            ++barricades_broken;
            emit_particles(wx, 4.5f, wz, 95, 1.0f, 0.60f, 0.15f, 38.0f, 7.0f);
            emit_particles(wx, 3.0f, wz, 40, 0.95f, 0.92f, 0.50f, 26.0f, 5.0f);
        }
    }

    void trigger_blast() {
        if (p_blast_cd > 0.0f) return;
        p_blast_cd = 1.5f;
        emit_particles(px, 3.0f, pz, 180, 0.3f, 0.95f, 1.0f, 44.0f, 6.5f);
        // Shatter nearby destructible barricades
        for (int idx = 0; idx < kCells; ++idx) {
            if (cell_kind[idx] != CellKind::Destructible) continue;
            const float wx = gx_to_world(idx % kGridN), wz = gz_to_world(idx / kGridN);
            if ((wx - px) * (wx - px) + (wz - pz) * (wz - pz) < 28.0f * 28.0f) {
                damage_destructible(idx, 100.0f);
            }
        }
        // Detonate nearby skeletons!
        for (int i = 0; i < active_npcs; ++i) {
            if (nhp[i] <= 0.0f) continue;
            const float dx = nx[i] - px, dz = nz[i] - pz;
            if (dx * dx + dz * dz < 26.0f * 26.0f) {
                ++kills;
                explode_npc_skeleton(i);
                spawn_npc(i);
            }
        }
    }

    /// Recompute distance field & flow vectors using L01Q 8-wide AVX2 kNavRelax + kNavGradient!
    void update_nav_field() {
        const int pgx = world_to_gx(px);
        const int pgz = world_to_gz(pz);
        const int pcell = pgz * kGridN + pgx;
        if (!nav_dirty && pcell == last_player_cell) return;
        last_player_cell = pcell;
        nav_dirty = false;

        std::fill(nav_d0.begin(), nav_d0.end(), 1e5f);
        nav_d0[static_cast<std::size_t>(pcell)] = 0.0f;

        // 48 parallel relaxation sweeps propagate across the entire 40x40 closed arena
        for (int iter = 0; iter < 48; ++iter) {
            const auto& src = (iter & 1) ? nav_d1 : nav_d0;
            auto& dst       = (iter & 1) ? nav_d0 : nav_d1;

            for (int gz = 0; gz < kGridN; ++gz) {
                const int row = gz * kGridN;
                const int rn  = std::max(gz - 1, 0) * kGridN;
                const int rs  = std::min(gz + 1, kGridN - 1) * kGridN;
                for (int gx = 0; gx < kGridN; ++gx) {
                    const int i = row + gx;
                    nav_dn[i] = src[rn + gx];
                    nav_ds[i] = src[rs + gx];
                    nav_dw[i] = src[row + std::max(gx - 1, 0)];
                    nav_de[i] = src[row + std::min(gx + 1, kGridN - 1)];
                }
            }

            if (use_l01q) {
                l01q::run_soa<l01q::SimdF32>(
                    siege::kNavRelax, kCells,
                    l01q::soa_fields(
                        l01q::soa_in<"d">(src.data()),
                        l01q::soa_in<"dn">(nav_dn.data()), l01q::soa_in<"ds">(nav_ds.data()),
                        l01q::soa_in<"de">(nav_de.data()), l01q::soa_in<"dw">(nav_dw.data()),
                        l01q::soa_in<"blocked">(nav_blocked.data())),
                    l01q::soa_fields(l01q::soa_out<"d">(dst.data())));
            } else {
                siege::nav_relax_scalar(
                    kCells, src.data(), nav_dn.data(), nav_ds.data(), nav_de.data(), nav_dw.data(),
                    nav_blocked.data(), dst.data());
            }
            dst[static_cast<std::size_t>(pcell)] = 0.0f;
        }

        // Compute smooth gradient vectors (flow_x, flow_z)
        const auto& df = nav_d0;
        for (int gz = 0; gz < kGridN; ++gz) {
            const int row = gz * kGridN;
            const int rn  = std::max(gz - 1, 0) * kGridN;
            const int rs  = std::min(gz + 1, kGridN - 1) * kGridN;
            for (int gx = 0; gx < kGridN; ++gx) {
                const int i = row + gx;
                nav_dn[i] = df[rn + gx];
                nav_ds[i] = df[rs + gx];
                nav_dw[i] = df[row + std::max(gx - 1, 0)];
                nav_de[i] = df[row + std::min(gx + 1, kGridN - 1)];
            }
        }
        if (use_l01q) {
            l01q::run_soa<l01q::SimdF32>(
                siege::kNavGradient, kCells,
                l01q::soa_fields(
                    l01q::soa_in<"dn">(nav_dn.data()), l01q::soa_in<"ds">(nav_ds.data()),
                    l01q::soa_in<"de">(nav_de.data()), l01q::soa_in<"dw">(nav_dw.data()),
                    l01q::soa_in<"blocked">(nav_blocked.data())),
                l01q::soa_fields(l01q::soa_out<"fx">(flow_x.data()), l01q::soa_out<"fz">(flow_z.data())));
        } else {
            siege::nav_grad_scalar(
                kCells, nav_dn.data(), nav_ds.data(), nav_de.data(), nav_dw.data(),
                nav_blocked.data(), flow_x.data(), flow_z.data());
        }
    }

    void write_char_pose(
        int char_idx, float wx, float wy, float wz, float yaw,
        float scale, float crouch, const anim::PoseSoA& pose) {
        const float half_y = yaw * 0.5f;
        const anim::Quat rq{0.0f, std::sin(half_y), 0.0f, std::cos(half_y)};
        const int stride = crowd_local.char_stride;
        const float s = kSkelScale * scale;
        const float hip_scale_y = 1.0f - crouch * 0.30f;

        for (int j = 0; j < walk_clip.joint_count; ++j) {
            const std::size_t dst = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride)
                                  + static_cast<std::size_t>(char_idx);
            if (j == 0) {
                crowd_local.tx[dst] = wx;
                crowd_local.ty[dst] = wy + pose.ty[0] * s * hip_scale_y;
                crowd_local.tz[dst] = wz;
                const anim::Quat lq{pose.qx[0], pose.qy[0], pose.qz[0], pose.qw[0]};
                const anim::Quat wq = anim::quat_mul_scalar(rq, lq);
                crowd_local.qx[dst] = wq.x; crowd_local.qy[dst] = wq.y;
                crowd_local.qz[dst] = wq.z; crowd_local.qw[dst] = wq.w;
            } else {
                crowd_local.tx[dst] = pose.tx[j] * s;
                crowd_local.ty[dst] = pose.ty[j] * s * ((j <= 10) ? hip_scale_y : 1.0f);
                crowd_local.tz[dst] = pose.tz[j] * s;
                crowd_local.qx[dst] = pose.qx[j];
                crowd_local.qy[dst] = pose.qy[j];
                crowd_local.qz[dst] = pose.qz[j];
                crowd_local.qw[dst] = pose.qw[j];
            }
        }
    }

    void draw_character(int char_idx, float r, float g, float b, bool is_sniper, bool draw_laser, float tx, float ty, float tz) {
        const int stride = crowd_world.char_stride;
        auto get_pos = [&](int j, float& x, float& y, float& z) {
            const std::size_t ji = static_cast<std::size_t>(j) * static_cast<std::size_t>(stride) + static_cast<std::size_t>(char_idx);
            x = crowd_world.tx[ji]; y = crowd_world.ty[ji]; z = crowd_world.tz[ji];
        };

        glLineWidth(char_idx == 0 ? 3.5f : 2.3f);
        glBegin(GL_LINES);
        glColor3f(r, g, b);
        for (int j = 1; j < walk_clip.joint_count; ++j) {
            const int p = walk_clip.parent[j];
            if (p < 0) continue;
            float x0, y0, z0, x1, y1, z1;
            get_pos(p, x0, y0, z0);
            get_pos(j, x1, y1, z1);
            glVertex3f(x0, y0, z0);
            glVertex3f(x1, y1, z1);
        }
        // Weapon barrel attached to IK-solved RightHand!
        if (j_rhand >= 0) {
            float hx, hy, hz;
            get_pos(j_rhand, hx, hy, hz);
            const float dx = tx - hx, dy = ty - hy, dz = tz - hz;
            const float inv = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz + 1e-6f);
            glColor3f(0.95f, 0.96f, 1.0f);
            glVertex3f(hx, hy, hz);
            glVertex3f(hx + dx * inv * 3.0f, hy + dy * inv * 3.0f, hz + dz * inv * 3.0f);

            if (is_sniper && draw_laser) {
                glColor3f(0.9f, 0.2f, 1.0f);
                glVertex3f(hx + dx * inv * 3.0f, hy + dy * inv * 3.0f, hz + dz * inv * 3.0f);
                glVertex3f(tx, ty, tz);
            }
        }
        glEnd();
    }
};

} // namespace

int main(int argc, char** argv) {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return EXIT_FAILURE;
    }

    GLFWwindow* win = glfwCreateWindow(1280, 780, "L01Q Skeleton Siege", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(0); // Uncapped FPS to showcase L01Q AVX2 vs Scalar C++ speedup!

    SiegeGame gs;
    gs.load_clips(argc > 0 ? argv[0] : nullptr);
    gs.init_buffers();
    gs.reset();
    glfwSetWindowUserPointer(win, &gs);

    glfwSetKeyCallback(win, [](GLFWwindow* w, int key, int, int action, int) {
        auto* g = static_cast<SiegeGame*>(glfwGetWindowUserPointer(w));
        if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
        switch (key) {
            case GLFW_KEY_ESCAPE:
            case GLFW_KEY_Q:
                glfwSetWindowShouldClose(w, GLFW_TRUE);
                break;
            case GLFW_KEY_B:
                if (action == GLFW_PRESS) g->use_l01q = !g->use_l01q;
                break;
            case GLFW_KEY_V:
                if (action == GLFW_PRESS) {
                    g->third_person = !g->third_person;
                    glfwSetInputMode(w, GLFW_CURSOR, g->third_person ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
                }
                break;
            case GLFW_KEY_F:
                if (action == GLFW_PRESS) g->show_flow = !g->show_flow;
                break;
            case GLFW_KEY_E:
                if (action == GLFW_PRESS) g->trigger_blast();
                break;
            case GLFW_KEY_SPACE:
                if (action == GLFW_PRESS && !g->p_jumping) {
                    g->p_jumping = true;
                    g->pvy = 22.0f;
                    g->p_jump_t = 0.0f;
                }
                break;
            case GLFW_KEY_EQUAL:
            case GLFW_KEY_KP_ADD:
                g->active_npcs = std::min(SiegeGame::kMaxNpcs, g->active_npcs + 64);
                for (int i = 0; i < g->active_npcs; ++i)
                    if (g->nhp[i] <= 0.0f) g->spawn_npc(i);
                break;
            case GLFW_KEY_MINUS:
            case GLFW_KEY_KP_SUBTRACT:
                g->active_npcs = std::max(32, g->active_npcs - 64);
                break;
            case GLFW_KEY_R:
                if (action == GLFW_PRESS) g->reset();
                break;
            default:
                break;
        }
    });

    glfwSetMouseButtonCallback(win, [](GLFWwindow* w, int button, int action, int) {
        auto* g = static_cast<SiegeGame*>(glfwGetWindowUserPointer(w));
        if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS) g->trigger_blast();
    });

    glfwSetCursorPosCallback(win, [](GLFWwindow* w, double mx, double my) {
        auto* g = static_cast<SiegeGame*>(glfwGetWindowUserPointer(w));
        if (g->third_person) {
            const float dx = static_cast<float>(mx - g->mouse_x);
            const float dy = static_cast<float>(my - g->mouse_y);
            g->cam_yaw   -= dx * 0.0045f;
            g->cam_pitch  = std::clamp(g->cam_pitch + dy * 0.0035f, -0.35f, 0.75f);
        }
        g->mouse_x = mx;
        g->mouse_y = my;
    });

    std::cout << "=== L01Q Skeleton Siege (Full L01Q Sim: NavRelax + AI + BVH + 2-Bone Arm IK + FK + 3D Particles) ===\n"
              << "  WASD / Shift / C / Space : Move / Sprint / Crouch / Jump\n"
              << "  Left-Click               : Shoot plasma rifle (with live 2-bone Arm IK)\n"
              << "  Right-Click / E          : Explosive blast (shatters barricades & explodes skeletons)\n"
              << "  V                        : Toggle Camera (Top-Down Twin-Stick <-> 3rd-Person Over-the-Shoulder)\n"
              << "  F                        : Toggle live L01Q Pathfinding Flow-Field arrows\n"
              << "  B                        : Toggle L01Q AVX2 SimdF32 vs Scalar C++ live!\n"
              << "  + / -                    : Scale animated armed skeletons (32 .. 512)\n"
              << "  R : Reset   |   Q / Esc : Quit\n";

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LINE_SMOOTH);

    double prev_t = glfwGetTime();
    double fps_accum = 0.0;
    int fps_frames = 0;
    double display_fps = 0.0;
    double smooth_sim_ms = 0.0;
    char title_buf[256];

    while (!glfwWindowShouldClose(win)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - prev_t, 0.05));
        prev_t = now;
        gs.time_sec += dt;

        // 1. Player movement, jump, crouch, aim
        const bool sprint = (glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS);
        const bool crouch = (glfwGetKey(win, GLFW_KEY_C) == GLFW_PRESS || glfwGetKey(win, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS);
        gs.p_crouch += ((crouch ? 1.0f : 0.0f) - gs.p_crouch) * std::min(1.0f, dt * 12.0f);

        float fw = 0.0f, rt = 0.0f;
        if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) fw += 1.0f;
        if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) fw -= 1.0f;
        if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) rt += 1.0f;
        if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) rt -= 1.0f;

        float mvx = 0.0f, mvz = 0.0f;
        if (gs.third_person) {
            const float fx = std::sin(gs.cam_yaw), fz = std::cos(gs.cam_yaw);
            const float rx = -fz, rz = fx;
            mvx = fx * fw + rx * rt;
            mvz = fz * fw + rz * rt;
        } else {
            mvx = rt;
            mvz = -fw;
        }
        const float ml = std::sqrt(mvx * mvx + mvz * mvz);
        const float p_spd = crouch ? 12.0f : (sprint ? 28.0f : 19.0f);
        if (ml > 0.0f) {
            const float nx_p = gs.px + (mvx / ml) * p_spd * dt;
            const float nz_p = gs.pz + (mvz / ml) * p_spd * dt;
            if (!gs.is_blocked_cell(gs.world_to_gx(nx_p), gs.world_to_gz(gs.pz))) gs.px = nx_p;
            if (!gs.is_blocked_cell(gs.world_to_gx(gs.px), gs.world_to_gz(nz_p))) gs.pz = nz_p;
        }

        if (gs.p_jumping) {
            gs.pvy -= 48.0f * dt;
            gs.py += gs.pvy * dt;
            gs.p_jump_t += dt;
            if (gs.py <= 0.0f) { gs.py = 0.0f; gs.pvy = 0.0f; gs.p_jumping = false; }
        }

        const float cur_p_spd = (ml > 0.0f) ? p_spd : 0.0f;
        const float target_move_w = (ml > 0.0f) ? 1.0f : 0.0f;
        gs.p_move_w += (target_move_w - gs.p_move_w) * std::min(1.0f, dt * 10.0f);
        gs.p_blend   = std::clamp((cur_p_spd - 10.0f) / 16.0f, 0.0f, 1.0f);
        if (cur_p_spd > 0.5f) gs.p_phase += dt * (0.85f + gs.p_blend * 0.65f);

        int win_w = 1, win_h = 1;
        glfwGetWindowSize(win, &win_w, &win_h);
        if (gs.third_person) {
            gs.p_yaw = gs.cam_yaw;
            gs.aim_x = gs.px + std::sin(gs.cam_yaw) * 45.0f;
            gs.aim_y = gs.py + 4.8f - std::sin(gs.cam_pitch) * 28.0f;
            gs.aim_z = gs.pz + std::cos(gs.cam_yaw) * 45.0f;
        } else {
            const float nx_m = static_cast<float>((gs.mouse_x / std::max(win_w, 1)) * 2.0 - 1.0);
            const float ny_m = static_cast<float>((gs.mouse_y / std::max(win_h, 1)) * 2.0 - 1.0);
            gs.aim_x = gs.px + nx_m * 68.0f;
            gs.aim_y = 4.5f;
            gs.aim_z = gs.pz + ny_m * 48.0f;
            gs.p_yaw = std::atan2(gs.aim_x - gs.px, gs.aim_z - gs.pz);
        }

        gs.p_fire_cd  = std::max(0.0f, gs.p_fire_cd - dt);
        gs.p_blast_cd = std::max(0.0f, gs.p_blast_cd - dt);

        // =====================================================================
        // 2. TIMED FULL L01Q SIMULATION PIPELINE (B toggles L01Q AVX2 vs Scalar C++)
        // =====================================================================
        const double sim_t0 = glfwGetTime();

        // 2a. L01Q Parallel Nav Relaxation & Flow Gradient (re-routes on barricade break!)
        gs.update_nav_field();

        // Sample flow field & LOS per NPC
        for (int i = 0; i < gs.active_npcs; ++i) {
            if (gs.nhp[i] <= 0.0f) continue;
            const int cell = gs.world_to_gz(gs.nz[i]) * SiegeGame::kGridN + gs.world_to_gx(gs.nx[i]);
            gs.nfx[i] = gs.flow_x[cell];
            gs.nfz[i] = gs.flow_z[cell];
            gs.nlos[i] = gs.has_los_xz(gs.nx[i], gs.nz[i], gs.px, gs.pz) ? 1.0f : 0.0f;
            gs.nhit_flash[i] = std::max(0.0f, gs.nhit_flash[i] - dt * 5.0f);
        }

        // 2b. L01Q NPC AI Steering + Animation Phase/Blend
        if (gs.use_l01q) {
            l01q::run_soa<l01q::SimdF32>(
                siege::kNpcSteer, gs.active_npcs,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.nx.data()), l01q::soa_in<"z">(gs.nz.data()),
                    l01q::soa_in<"vx">(gs.nvx.data()), l01q::soa_in<"vz">(gs.nvz.data()),
                    l01q::soa_in<"yaw">(gs.nyaw.data()), l01q::soa_in<"hp">(gs.nhp.data()),
                    l01q::soa_in<"phase">(gs.nphase.data()),
                    l01q::soa_in<"fx">(gs.nfx.data()), l01q::soa_in<"fz">(gs.nfz.data()),
                    l01q::soa_in<"los">(gs.nlos.data()), l01q::soa_in<"pref_r">(gs.npref_r.data()),
                    l01q::soa_in<"max_spd">(gs.nmax_spd.data()), l01q::soa_in<"seed">(gs.nseed.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.nx.data()), l01q::soa_out<"z">(gs.nz.data()),
                    l01q::soa_out<"vx">(gs.nvx.data()), l01q::soa_out<"vz">(gs.nvz.data()),
                    l01q::soa_out<"yaw">(gs.nyaw.data()), l01q::soa_out<"blend">(gs.nblend.data()),
                    l01q::soa_out<"phase">(gs.nphase.data()), l01q::soa_out<"move_w">(gs.nmove_w.data())),
                gs.px, gs.pz, dt, gs.time_sec);
        } else {
            siege::npc_steer_scalar(
                gs.active_npcs,
                gs.nx.data(), gs.nz.data(), gs.nvx.data(), gs.nvz.data(),
                gs.nyaw.data(), gs.nblend.data(), gs.nphase.data(), gs.nmove_w.data(),
                gs.nhp.data(), gs.nfx.data(), gs.nfz.data(), gs.nlos.data(),
                gs.npref_r.data(), gs.nmax_spd.data(), gs.nseed.data(),
                gs.px, gs.pz, dt, gs.time_sec);
        }

        // Keep NPCs out of walls/barricades
        for (int i = 0; i < gs.active_npcs; ++i) {
            if (gs.nhp[i] <= 0.0f) continue;
            if (gs.is_blocked_cell(gs.world_to_gx(gs.nx[i]), gs.world_to_gz(gs.nz[i]))) {
                gs.nx[i] -= gs.nvx[i] * dt * 1.2f;
                gs.nz[i] -= gs.nvz[i] * dt * 1.2f;
            }
        }

        // 2c. Pose Player + all NPCs (Hybrid Idle <-> Walk <-> Run + Crouch + Jump + Heavy)
        const int total_chars = gs.active_npcs + 1;
        {
            if (gs.use_l01q) anim::sample_pose_l01q(gs.idle_clip, gs.time_sec, gs.tmp_idle);
            else           anim::sample_pose_scalar(gs.idle_clip, gs.time_sec, gs.tmp_idle);

            if (gs.p_jumping) {
                if (gs.use_l01q) anim::sample_pose_l01q(gs.jump_clip, gs.p_jump_t * 1.8f, gs.tmp_out);
                else           anim::sample_pose_scalar(gs.jump_clip, gs.p_jump_t * 1.8f, gs.tmp_out);
            } else {
                const float pw = (gs.p_phase - std::floor(gs.p_phase)) * gs.walk_clip.duration();
                const float pr = (gs.p_phase + gs.run_phase_off - std::floor(gs.p_phase + gs.run_phase_off)) * gs.run_clip.duration();
                if (gs.use_l01q) {
                    anim::sample_pose_l01q(gs.walk_clip, pw, gs.tmp_a);
                    anim::sample_pose_l01q(gs.run_clip,  pr, gs.tmp_b);
                    anim::blend_poses_l01q(gs.tmp_a, gs.tmp_b, gs.p_blend, gs.tmp_loco);
                    anim::blend_poses_l01q(gs.tmp_idle, gs.tmp_loco, gs.p_move_w, gs.tmp_out);
                } else {
                    anim::sample_pose_scalar(gs.walk_clip, pw, gs.tmp_a);
                    anim::sample_pose_scalar(gs.run_clip,  pr, gs.tmp_b);
                    anim::blend_poses_scalar(gs.tmp_a, gs.tmp_b, gs.p_blend, gs.tmp_loco);
                    anim::blend_poses_scalar(gs.tmp_idle, gs.tmp_loco, gs.p_move_w, gs.tmp_out);
                }
            }
            gs.write_char_pose(0, gs.px, gs.py, gs.pz, gs.p_yaw, 1.05f, gs.p_crouch, gs.tmp_out);

            for (int i = 0; i < gs.active_npcs; ++i) {
                const float ph = gs.nphase[i];
                const float p_frac = ph - std::floor(ph);
                const float mw = gs.nmove_w[i];
                if (gs.narchetype[i] == 2) {
                    // Heavy Breacher uses Subject 17 heavy gait blended with Idle
                    const float th = (p_frac + gs.heavy_phase_off - std::floor(p_frac + gs.heavy_phase_off)) * gs.heavy_clip.duration();
                    if (gs.use_l01q) {
                        anim::sample_pose_l01q(gs.heavy_clip, th, gs.tmp_loco);
                        anim::blend_poses_l01q(gs.tmp_idle, gs.tmp_loco, mw, gs.tmp_out);
                    } else {
                        anim::sample_pose_scalar(gs.heavy_clip, th, gs.tmp_loco);
                        anim::blend_poses_scalar(gs.tmp_idle, gs.tmp_loco, mw, gs.tmp_out);
                    }
                } else {
                    const float tw = p_frac * gs.walk_clip.duration();
                    const float tr = (p_frac + gs.run_phase_off - std::floor(p_frac + gs.run_phase_off)) * gs.run_clip.duration();
                    if (gs.use_l01q) {
                        anim::sample_pose_l01q(gs.walk_clip, tw, gs.tmp_a);
                        anim::sample_pose_l01q(gs.run_clip,  tr, gs.tmp_b);
                        anim::blend_poses_l01q(gs.tmp_a, gs.tmp_b, gs.nblend[i], gs.tmp_loco);
                        anim::blend_poses_l01q(gs.tmp_idle, gs.tmp_loco, mw, gs.tmp_out);
                    } else {
                        anim::sample_pose_scalar(gs.walk_clip, tw, gs.tmp_a);
                        anim::sample_pose_scalar(gs.run_clip,  tr, gs.tmp_b);
                        anim::blend_poses_scalar(gs.tmp_a, gs.tmp_b, gs.nblend[i], gs.tmp_loco);
                        anim::blend_poses_scalar(gs.tmp_idle, gs.tmp_loco, mw, gs.tmp_out);
                    }
                }
                gs.write_char_pose(i + 1, gs.nx[i], 0.0f, gs.nz[i], gs.nyaw[i], gs.nscale[i], gs.ncrouch[i], gs.tmp_out);
            }
        }

        // 2d. Crowd Forward Kinematics (31 joints x all active characters!)
        if (gs.use_l01q) anim::compute_fk_crowd_l01q(gs.crowd_local, gs.walk_clip.parent, gs.crowd_world);
        else           anim::compute_fk_crowd_scalar(gs.crowd_local, gs.walk_clip.parent, gs.crowd_world);

        // 2e. L01Q Analytical 2-Bone Arm IK (aims RightArm -> RightForeArm -> RightHand at target!)
        if (gs.j_rarm >= 0 && gs.j_rforearm >= 0 && gs.j_rhand >= 0) {
            const int stride = gs.crowd_world.char_stride;
            const std::size_t off_s = static_cast<std::size_t>(gs.j_rarm)     * static_cast<std::size_t>(stride);
            const std::size_t off_e = static_cast<std::size_t>(gs.j_rforearm) * static_cast<std::size_t>(stride);
            const std::size_t off_h = static_cast<std::size_t>(gs.j_rhand)    * static_cast<std::size_t>(stride);

            for (int c = 0; c < total_chars; ++c) {
                gs.ik_sx[c] = gs.crowd_world.tx[off_s + c];
                gs.ik_sy[c] = gs.crowd_world.ty[off_s + c];
                gs.ik_sz[c] = gs.crowd_world.tz[off_s + c];
                gs.ik_ex[c] = gs.crowd_world.tx[off_e + c];
                gs.ik_ey[c] = gs.crowd_world.ty[off_e + c];
                gs.ik_ez[c] = gs.crowd_world.tz[off_e + c];
                gs.ik_hx[c] = gs.crowd_world.tx[off_h + c];
                gs.ik_hy[c] = gs.crowd_world.ty[off_h + c];
                gs.ik_hz[c] = gs.crowd_world.tz[off_h + c];
                const float sc = (c == 0) ? 1.05f : gs.nscale[c - 1];
                gs.ik_l1[c] = 1.9f * sc;
                gs.ik_l2[c] = 1.8f * sc;
                if (c == 0) {
                    gs.ik_tx[c] = gs.aim_x; gs.ik_ty[c] = gs.aim_y; gs.ik_tz[c] = gs.aim_z;
                    gs.ik_w[c] = 1.0f;
                } else {
                    gs.ik_tx[c] = gs.px; gs.ik_ty[c] = gs.py + 4.5f; gs.ik_tz[c] = gs.pz;
                    gs.ik_w[c] = (gs.nlos[c - 1] > 0.5f) ? 1.0f : 0.25f;
                }
            }

            if (gs.use_l01q) {
                l01q::run_soa<l01q::SimdF32>(
                    siege::kArmIK2Bone, total_chars,
                    l01q::soa_fields(
                        l01q::soa_in<"sx">(gs.ik_sx.data()), l01q::soa_in<"sy">(gs.ik_sy.data()), l01q::soa_in<"sz">(gs.ik_sz.data()),
                        l01q::soa_in<"tx">(gs.ik_tx.data()), l01q::soa_in<"ty">(gs.ik_ty.data()), l01q::soa_in<"tz">(gs.ik_tz.data()),
                        l01q::soa_in<"l1">(gs.ik_l1.data()), l01q::soa_in<"l2">(gs.ik_l2.data()), l01q::soa_in<"w">(gs.ik_w.data()),
                        l01q::soa_in<"orig_ex">(gs.ik_ex.data()), l01q::soa_in<"orig_ey">(gs.ik_ey.data()), l01q::soa_in<"orig_ez">(gs.ik_ez.data()),
                        l01q::soa_in<"orig_hx">(gs.ik_hx.data()), l01q::soa_in<"orig_hy">(gs.ik_hy.data()), l01q::soa_in<"orig_hz">(gs.ik_hz.data())),
                    l01q::soa_fields(
                        l01q::soa_out<"ex">(gs.ik_ex.data()), l01q::soa_out<"ey">(gs.ik_ey.data()), l01q::soa_out<"ez">(gs.ik_ez.data()),
                        l01q::soa_out<"hx">(gs.ik_hx.data()), l01q::soa_out<"hy">(gs.ik_hy.data()), l01q::soa_out<"hz">(gs.ik_hz.data())));
            } else {
                siege::arm_ik_2bone_scalar(
                    total_chars,
                    gs.ik_sx.data(), gs.ik_sy.data(), gs.ik_sz.data(),
                    gs.ik_tx.data(), gs.ik_ty.data(), gs.ik_tz.data(),
                    gs.ik_l1.data(), gs.ik_l2.data(), gs.ik_w.data(),
                    gs.ik_ex.data(), gs.ik_ey.data(), gs.ik_ez.data(),
                    gs.ik_hx.data(), gs.ik_hy.data(), gs.ik_hz.data());
            }

            for (int c = 0; c < total_chars; ++c) {
                gs.crowd_world.tx[off_e + c] = gs.ik_ex[c];
                gs.crowd_world.ty[off_e + c] = gs.ik_ey[c];
                gs.crowd_world.tz[off_e + c] = gs.ik_ez[c];
                gs.crowd_world.tx[off_h + c] = gs.ik_hx[c];
                gs.crowd_world.ty[off_h + c] = gs.ik_hy[c];
                gs.crowd_world.tz[off_h + c] = gs.ik_hz[c];
            }
        }

        // 2f. L01Q 3D Bullets & 3D Explosion/Bone-Shard Particles
        if (gs.use_l01q) {
            l01q::run_soa<l01q::SimdF32>(
                siege::kBullet3DStep, SiegeGame::kMaxBullets,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.bx.data()), l01q::soa_in<"y">(gs.by.data()), l01q::soa_in<"z">(gs.bz.data()),
                    l01q::soa_in<"vx">(gs.bvx.data()), l01q::soa_in<"vy">(gs.bvy.data()), l01q::soa_in<"vz">(gs.bvz.data()),
                    l01q::soa_in<"life">(gs.blife.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.bx.data()), l01q::soa_out<"y">(gs.by.data()), l01q::soa_out<"z">(gs.bz.data()),
                    l01q::soa_out<"life">(gs.blife.data())),
                dt);

            l01q::run_soa<l01q::SimdF32>(
                siege::kParticle3DStep, SiegeGame::kMaxParticles,
                l01q::soa_fields(
                    l01q::soa_in<"x">(gs.ptx.data()), l01q::soa_in<"y">(gs.pty.data()), l01q::soa_in<"z">(gs.ptz.data()),
                    l01q::soa_in<"vx">(gs.ptvx.data()), l01q::soa_in<"vy">(gs.ptvy.data()), l01q::soa_in<"vz">(gs.ptvz.data()),
                    l01q::soa_in<"life">(gs.ptlife.data())),
                l01q::soa_fields(
                    l01q::soa_out<"x">(gs.ptx.data()), l01q::soa_out<"y">(gs.pty.data()), l01q::soa_out<"z">(gs.ptz.data()),
                    l01q::soa_out<"vx">(gs.ptvx.data()), l01q::soa_out<"vy">(gs.ptvy.data()), l01q::soa_out<"vz">(gs.ptvz.data()),
                    l01q::soa_out<"life">(gs.ptlife.data())),
                dt);
        } else {
            siege::bullet3d_step_scalar(
                SiegeGame::kMaxBullets, gs.bx.data(), gs.by.data(), gs.bz.data(),
                gs.bvx.data(), gs.bvy.data(), gs.bvz.data(), gs.blife.data(), dt);
            siege::particle3d_step_scalar(
                SiegeGame::kMaxParticles, gs.ptx.data(), gs.pty.data(), gs.ptz.data(),
                gs.ptvx.data(), gs.ptvy.data(), gs.ptvz.data(), gs.ptlife.data(), dt);
        }

        const double sim_ms = (glfwGetTime() - sim_t0) * 1000.0;
        smooth_sim_ms = (smooth_sim_ms == 0.0) ? sim_ms : (0.90 * smooth_sim_ms + 0.10 * sim_ms);

        // 3. Firing & Hit Resolution (Player + Armed NPCs + Destructible Barricades!)
        if (glfwGetMouseButton(win, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS && gs.p_fire_cd <= 0.0f) {
            gs.p_fire_cd = 0.075f;
            const float hx = gs.ik_hx[0], hy = gs.ik_hy[0], hz = gs.ik_hz[0];
            gs.fire_bullet(hx, hy, hz, gs.aim_x - hx, gs.aim_y - hy, gs.aim_z - hz, 125.0f, 0);
            gs.emit_particles(hx, hy, hz, 4, 0.35f, 0.95f, 1.0f, 14.0f, 3.5f);
        }

        for (int i = 0; i < gs.active_npcs; ++i) {
            if (gs.nhp[i] <= 0.0f) continue;
            gs.nfire_cd[i] -= dt;
            if (gs.nfire_cd[i] <= 0.0f) {
                const float dx = gs.px - gs.nx[i], dz = gs.pz - gs.nz[i];
                const float d2 = dx * dx + dz * dz;
                const bool is_heavy = (gs.narchetype[i] == 2);
                if ((gs.nlos[i] > 0.5f && d2 < gs.npref_r[i] * gs.npref_r[i] * 1.4f) || (is_heavy && d2 < 75.0f * 75.0f)) {
                    gs.nfire_cd[i] = is_heavy ? gs.rng.range(1.2f, 2.0f) : gs.rng.range(0.9f, 2.2f);
                    const int ci = i + 1;
                    const float hx = gs.ik_hx[ci], hy = gs.ik_hy[ci], hz = gs.ik_hz[ci];
                    const float spread = is_heavy ? 3.5f : 2.2f;
                    gs.fire_bullet(
                        hx, hy, hz,
                        (gs.px - hx) + gs.rng.range(-spread, spread),
                        (gs.py + 4.2f - hy) + gs.rng.range(-0.6f, 0.6f),
                        (gs.pz - hz) + gs.rng.range(-spread, spread),
                        is_heavy ? 70.0f : 85.0f,
                        is_heavy ? 2 : 1);
                }
            }
        }

        for (int b = 0; b < SiegeGame::kMaxBullets; ++b) {
            if (gs.blife[b] <= 0.0f) continue;
            const int gx = gs.world_to_gx(gs.bx[b]);
            const int gz = gs.world_to_gz(gs.bz[b]);
            const int cell = gz * SiegeGame::kGridN + gx;
            if (gs.cell_kind[cell] == CellKind::Wall) {
                gs.emit_particles(gs.bx[b], gs.by[b], gs.bz[b], 5, 0.9f, 0.9f, 1.0f, 16.0f, 3.5f);
                gs.blife[b] = 0.0f;
                continue;
            }
            if (gs.cell_kind[cell] == CellKind::Destructible) {
                gs.damage_destructible(cell, (gs.bowner[b] == 0 || gs.bowner[b] == 2) ? 22.0f : 6.0f);
                gs.blife[b] = 0.0f;
                continue;
            }
            if (gs.bowner[b] == 0) {
                // Player bolt hits NPCs -> explode on kill!
                for (int i = 0; i < gs.active_npcs; ++i) {
                    if (gs.nhp[i] <= 0.0f) continue;
                    const float dx = gs.nx[i] - gs.bx[b];
                    const float dz = gs.nz[i] - gs.bz[b];
                    const float rad = 3.2f * gs.nscale[i];
                    if (dx * dx + dz * dz < rad * rad) {
                        gs.blife[b] = 0.0f;
                        gs.nhp[i] -= 35.0f;
                        gs.nhit_flash[i] = 1.0f;
                        if (gs.nhp[i] <= 0.0f) {
                            ++gs.kills;
                            gs.explode_npc_skeleton(i);
                            gs.spawn_npc(i);
                        } else {
                            gs.emit_particles(gs.bx[b], gs.by[b], gs.bz[b], 12, 1.0f, 0.7f, 0.25f, 22.0f, 4.5f);
                        }
                        break;
                    }
                }
            } else {
                // NPC bolt hits player
                const float dx = gs.px - gs.bx[b], dz = gs.pz - gs.bz[b];
                if (dx * dx + dz * dz < 2.6f * 2.6f && std::fabs(gs.by[b] - (gs.py + 4.5f)) < 5.0f) {
                    gs.blife[b] = 0.0f;
                    gs.p_hp = std::max(0.0f, gs.p_hp - 4.0f);
                    gs.emit_particles(gs.bx[b], gs.by[b], gs.bz[b], 10, 1.0f, 0.25f, 0.3f, 20.0f, 4.5f);
                }
            }
        }
        if (gs.p_hp <= 0.0f) gs.reset();

        // 4. 3D OpenGL Render
        int fb_w = 1, fb_h = 1;
        glfwGetFramebufferSize(win, &fb_w, &fb_h);
        glViewport(0, 0, fb_w, fb_h);
        glClearColor(0.06f, 0.07f, 0.10f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        set_perspective(50.0f, static_cast<float>(fb_w) / static_cast<float>(fb_h), 0.5f, 600.0f);
        if (gs.third_person) {
            const float ex = gs.px - std::sin(gs.cam_yaw) * 18.0f + std::cos(gs.cam_yaw) * 3.5f;
            const float ey = gs.py + 10.5f + std::sin(gs.cam_pitch) * 10.0f;
            const float ez = gs.pz - std::cos(gs.cam_yaw) * 18.0f - std::sin(gs.cam_yaw) * 3.5f;
            set_look_at(ex, ey, ez, gs.aim_x, gs.aim_y, gs.aim_z);
        } else {
            set_look_at(gs.px, 72.0f, gs.pz + 56.0f, gs.px, 3.0f, gs.pz);
        }

        // Floor grid
        glLineWidth(1.0f);
        glColor3f(0.14f, 0.16f, 0.21f);
        glBegin(GL_LINES);
        for (int i = 0; i <= SiegeGame::kGridN; i += 2) {
            const float v = static_cast<float>(i) * SiegeGame::kCell - SiegeGame::kWorldHalf;
            glVertex3f(v, 0.0f, -SiegeGame::kWorldHalf); glVertex3f(v, 0.0f, SiegeGame::kWorldHalf);
            glVertex3f(-SiegeGame::kWorldHalf, 0.0f, v); glVertex3f(SiegeGame::kWorldHalf, 0.0f, v);
        }
        glEnd();

        // Walls & Destructible Barricades
        for (int gz = 0; gz < SiegeGame::kGridN; ++gz) {
            for (int gx = 0; gx < SiegeGame::kGridN; ++gx) {
                const int idx = gz * SiegeGame::kGridN + gx;
                if (gs.cell_kind[idx] == CellKind::Open) continue;
                const float wx = gs.gx_to_world(gx), wz = gs.gz_to_world(gz);
                if (gs.cell_kind[idx] == CellKind::Wall) {
                    draw_box(wx, 5.0f, wz, 2.95f, 5.0f, 2.95f, 0.22f, 0.26f, 0.34f);
                } else {
                    const float h01 = std::clamp(gs.cell_hp[idx] / 55.0f, 0.0f, 1.0f);
                    draw_box(wx, 3.4f, wz, 2.75f, 3.4f, 2.75f, 0.95f, 0.20f + 0.55f * h01, 0.12f);
                }
            }
        }

        // Optional live L01Q Flow-Field visualization (F key)
        if (gs.show_flow) {
            glLineWidth(1.5f);
            glBegin(GL_LINES);
            glColor3f(0.20f, 0.92f, 0.45f);
            for (int gz = 1; gz < SiegeGame::kGridN - 1; ++gz) {
                for (int gx = 1; gx < SiegeGame::kGridN - 1; ++gx) {
                    const int idx = gz * SiegeGame::kGridN + gx;
                    if (gs.nav_blocked[idx] > 0.5f) continue;
                    const float wx = gs.gx_to_world(gx), wz = gs.gz_to_world(gz);
                    glVertex3f(wx, 0.3f, wz);
                    glVertex3f(wx + gs.flow_x[idx] * 2.4f, 0.3f, wz + gs.flow_z[idx] * 2.4f);
                }
            }
            glEnd();
        }

        // Player skeleton (bright glowing emerald-cyan)
        gs.draw_character(0, 0.20f, 1.0f, 0.85f, false, false, gs.aim_x, gs.aim_y, gs.aim_z);

        // Aim ground reticle in top-down mode
        if (!gs.third_person) {
            glLineWidth(2.0f);
            glBegin(GL_LINE_LOOP);
            glColor3f(0.30f, 1.0f, 0.90f);
            for (int k = 0; k < 16; ++k) {
                const float a = static_cast<float>(k) * (6.2831853f / 16.0f);
                glVertex3f(gs.aim_x + std::cos(a) * 2.2f, 0.35f, gs.aim_z + std::sin(a) * 2.2f);
            }
            glEnd();
        }

        // All animated armed NPC skeletons (color-coded by archetype + hit flash!)
        for (int i = 0; i < gs.active_npcs; ++i) {
            if (gs.nhp[i] <= 0.0f) continue;
            float r = 0.30f, g = 0.82f, b = 0.98f; // Trooper
            if (gs.narchetype[i] == 1)      { r = 1.0f; g = 0.58f; b = 0.20f; } // Rusher
            else if (gs.narchetype[i] == 2) { r = 1.0f; g = 0.22f; b = 0.28f; } // Heavy Breacher
            else if (gs.narchetype[i] == 3) { r = 0.82f; g = 0.38f; b = 1.0f; } // Stalker Sniper
            const float f = gs.nhit_flash[i];
            r = r + (1.0f - r) * f; g = g + (1.0f - g) * f; b = b + (1.0f - b) * f;
            gs.draw_character(i + 1, r, g, b, gs.narchetype[i] == 3, gs.nlos[i] > 0.5f, gs.px, gs.py + 4.5f, gs.pz);
        }

        // 3D Bolts + Additive Explosion/Bone-Shard Particles
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);

        glLineWidth(3.0f);
        glBegin(GL_LINES);
        for (int b = 0; b < SiegeGame::kMaxBullets; ++b) {
            if (gs.blife[b] <= 0.0f) continue;
            if (gs.bowner[b] == 0)      glColor4f(0.35f, 1.0f, 1.0f, 1.0f);
            else if (gs.bowner[b] == 2) glColor4f(1.0f, 0.35f, 0.15f, 1.0f);
            else                        glColor4f(1.0f, 0.85f, 0.25f, 1.0f);
            glVertex3f(gs.bx[b], gs.by[b], gs.bz[b]);
            glVertex3f(gs.bx[b] - gs.bvx[b] * 0.035f, gs.by[b] - gs.bvy[b] * 0.035f, gs.bz[b] - gs.bvz[b] * 0.035f);
        }
        glEnd();

        glPointSize(4.8f);
        glBegin(GL_POINTS);
        for (int p = 0; p < SiegeGame::kMaxParticles; ++p) {
            if (gs.ptlife[p] <= 0.0f) continue;
            const float a = std::min(gs.ptlife[p] * 1.4f, 1.0f);
            glColor4f(gs.ptr[p], gs.ptg[p], gs.ptb[p], a);
            glVertex3f(gs.ptx[p], gs.pty[p], gs.ptz[p]);
        }
        glEnd();
        glDisable(GL_BLEND);

        fps_accum += dt;
        ++fps_frames;
        if (fps_accum >= 0.25) {
            display_fps = static_cast<double>(fps_frames) / fps_accum;
            fps_accum = 0.0;
            fps_frames = 0;
            std::snprintf(title_buf, sizeof(title_buf),
                          "L01Q Skeleton Siege | [%s] | sim=%.2f ms | %.0f FPS | NPCs=%d | kills=%d | breaches=%d | HP=%.0f | [V]cam [F]flow [B]sim",
                          gs.use_l01q ? "L01Q AVX2 f32" : "SCALAR C++",
                          smooth_sim_ms, display_fps, gs.active_npcs, gs.kills, gs.barricades_broken, gs.p_hp);
            glfwSetWindowTitle(win, title_buf);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    return EXIT_SUCCESS;
}
