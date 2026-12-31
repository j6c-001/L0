#pragma once
// L01Q High-Throughput Bit-Parallel (64-cells/call SWAR) Game of Life Core
// Evaluates 64 cells simultaneously using branchless bitwise full-adder trees
// compiled at consteval time by L01Q (0 branches, 0 integer divides).

#include <l01q/l01q.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace life {

// =============================================================================
// L01Q Consteval 64-Cell SWAR Bitboard Kernels (0 branches, 0 idivs)
// Inputs:  c (current 64 cells), n0..n7 (8 neighbor 64-cell bitmasks)
// Output:  next 64 cells packed into one u64
// =============================================================================

/// Conway's Game of Life (B3/S23): 64 cells per call, ~36 bitwise ops, 0 branches.
inline constexpr auto kConway64 = l01q::compile<R"(
    fn conway64(
        c: u64,
        n0: u64, n1: u64, n2: u64, n3: u64,
        n4: u64, n5: u64, n6: u64, n7: u64
    ) -> u64 {
        // Full-adder 1: (n0, n1, n2) -> (s0, c0)
        let x0 = n0 ^ n1;
        let s0 = x0 ^ n2;
        let c0 = (n0 & n1) | (x0 & n2);

        // Full-adder 2: (n3, n4, n5) -> (s1, c1)
        let x1 = n3 ^ n4;
        let s1 = x1 ^ n5;
        let c1 = (n3 & n4) | (x1 & n5);

        // Half-adder 3: (n6, n7) -> (s2, c2)
        let s2 = n6 ^ n7;
        let c2 = n6 & n7;

        // Full-adder 4 (bit 0, weight 1): (s0, s1, s2) -> (b0, c3)
        let x2 = s0 ^ s1;
        let b0 = x2 ^ s2;
        let c3 = (s0 & s1) | (x2 & s2);

        // Full-adder 5 (weight 2): (c0, c1, c2) -> (t1, d0)
        let x3 = c0 ^ c1;
        let t1 = x3 ^ c2;
        let d0 = (c0 & c1) | (x3 & c2);

        // Half-adder 6 (bit 1, weight 2): (t1, c3) -> (b1, d1)
        let b1 = t1 ^ c3;
        let d1 = t1 & c3;

        // Weight 4 & 8 bits:
        let b2 = d0 ^ d1;
        let b3 = d0 & d1;

        // Alive next iff (count == 3) or (c && count == 2)
        // <=> (~b3 & ~b2 & b1) & (b0 | c)
        return (~b3) & (~b2) & b1 & (b0 | c);
    }
)">();
static_assert(l01q::audit(kConway64).branches == 0 && l01q::audit(kConway64).idivs == 0);

/// HighLife (B36/S23): adds replicator birth at 6 neighbors (b2 & b1 & ~b0 & ~b3).
inline constexpr auto kHighLife64 = l01q::compile<R"(
    fn highlife64(
        c: u64,
        n0: u64, n1: u64, n2: u64, n3: u64,
        n4: u64, n5: u64, n6: u64, n7: u64
    ) -> u64 {
        let x0 = n0 ^ n1; let s0 = x0 ^ n2; let c0 = (n0 & n1) | (x0 & n2);
        let x1 = n3 ^ n4; let s1 = x1 ^ n5; let c1 = (n3 & n4) | (x1 & n5);
        let s2 = n6 ^ n7; let c2 = n6 & n7;
        let x2 = s0 ^ s1; let b0 = x2 ^ s2; let c3 = (s0 & s1) | (x2 & s2);
        let x3 = c0 ^ c1; let t1 = x3 ^ c2; let d0 = (c0 & c1) | (x3 & c2);
        let b1 = t1 ^ c3; let d1 = t1 & c3;
        let b2 = d0 ^ d1; let b3 = d0 & d1;

        let b3_s23 = (~b3) & (~b2) & b1 & (b0 | c);
        let birth6 = (~b3) & b2 & b1 & (~b0) & (~c);
        return b3_s23 | birth6;
    }
)">();
static_assert(l01q::audit(kHighLife64).branches == 0 && l01q::audit(kHighLife64).idivs == 0);

/// Seeds (B2/S): explosive chaotic crystal patterns (birth on exactly 2, no survival).
inline constexpr auto kSeeds64 = l01q::compile<R"(
    fn seeds64(
        c: u64,
        n0: u64, n1: u64, n2: u64, n3: u64,
        n4: u64, n5: u64, n6: u64, n7: u64
    ) -> u64 {
        let x0 = n0 ^ n1; let s0 = x0 ^ n2; let c0 = (n0 & n1) | (x0 & n2);
        let x1 = n3 ^ n4; let s1 = x1 ^ n5; let c1 = (n3 & n4) | (x1 & n5);
        let s2 = n6 ^ n7; let c2 = n6 & n7;
        let x2 = s0 ^ s1; let b0 = x2 ^ s2; let c3 = (s0 & s1) | (x2 & s2);
        let x3 = c0 ^ c1; let t1 = x3 ^ c2; let d0 = (c0 & c1) | (x3 & c2);
        let b1 = t1 ^ c3; let d1 = t1 & c3;
        let b2 = d0 ^ d1; let b3 = d0 & d1;

        return (~b3) & (~b2) & b1 & (~b0) & (~c);
    }
)">();
static_assert(l01q::audit(kSeeds64).branches == 0 && l01q::audit(kSeeds64).idivs == 0);

/// Starter live-editable .l01q rule for custom cellular automata (compiled at runtime into a 18-entry LUT!).
inline constexpr char kDefaultCustomRuleSrc[] = R"(
// Custom Cellular Automaton Rule (compiled live by L01Q into a 18-entry LUT!)
// Inputs:  alive (0.0 or 1.0), neighbors (0.0 .. 8.0)
// Returns: next_alive (1.0 = alive, 0.0 = dead)
//   TRY: Day & Night: (n==3 || n==6 || n==7 || n==8) || (alive && n==4)
//   TRY: Maze:        (n==3) || (alive && n>=1 && n<=5)
fn cell_rule(alive: f64, n: f64) -> f64 {
    // Default: Coral (B3 / S45678)
    let born = if n > 2.5 { if n < 3.5 { 1.0 } else { 0.0 } } else { 0.0 };
    let surv = if alive > 0.5 { if n > 3.5 { 1.0 } else { 0.0 } } else { 0.0 };
    return max(born, surv);
}
)";

// =============================================================================
// Bit-Packed 512 x 256 Toroidal Bitboard (8 x 256 = 2,048 u64 words = 16 KB!)
// Fits 100% inside L1 data cache (32 KB) for multi-billion cells/sec throughput.
// =============================================================================

template <std::size_t W = 512, std::size_t H = 256>
struct BitGrid {
    static_assert(W % 64 == 0, "Width must be a multiple of 64");
    static constexpr std::size_t kWidth = W;
    static constexpr std::size_t kHeight = H;
    static constexpr std::size_t kWordsPerRow = W / 64;
    static constexpr std::size_t kTotalWords = kWordsPerRow * H;
    static constexpr std::size_t kTotalCells = W * H;

    alignas(64) std::array<uint64_t, kTotalWords> cur{};
    alignas(64) std::array<uint64_t, kTotalWords> nxt{};
    uint64_t generation = 0;

    void clear() noexcept {
        cur.fill(0);
        nxt.fill(0);
        generation = 0;
    }

    [[gnu::always_inline]] void set_cell(int x, int y, bool on = true) noexcept {
        const std::size_t ux = static_cast<std::size_t>((x % static_cast<int>(W) + static_cast<int>(W)) % static_cast<int>(W));
        const std::size_t uy = static_cast<std::size_t>((y % static_cast<int>(H) + static_cast<int>(H)) % static_cast<int>(H));
        const uint64_t mask = 1ULL << (ux & 63U);
        uint64_t& word = cur[uy * kWordsPerRow + (ux >> 6U)];
        if (on) word |= mask;
        else    word &= ~mask;
    }

    [[gnu::always_inline]] bool get_cell(std::size_t x, std::size_t y) const noexcept {
        return ((cur[y * kWordsPerRow + (x >> 6U)] >> (x & 63U)) & 1ULL) != 0;
    }

    uint64_t popcount() const noexcept {
        uint64_t cnt = 0;
        for (uint64_t w : cur) cnt += static_cast<uint64_t>(__builtin_popcountll(w));
        return cnt;
    }

    void randomize(uint64_t seed, int density_pct = 28) noexcept {
        clear();
        uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
        auto next_u64 = [&]() noexcept {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            return rng;
        };
        const uint64_t thresh = static_cast<uint64_t>(density_pct) * (UINT64_MAX / 100ULL);
        for (std::size_t y = 0; y < H; ++y) {
            for (std::size_t wx = 0; wx < kWordsPerRow; ++wx) {
                uint64_t w = 0;
                for (unsigned b = 0; b < 64; ++b) {
                    if (next_u64() < thresh) w |= (1ULL << b);
                }
                cur[y * kWordsPerRow + wx] = w;
            }
        }
    }

    void stamp_glider(int cx, int cy) noexcept {
        static constexpr int pts[][2] = {{1,0},{2,1},{0,2},{1,2},{2,2}};
        for (const auto& p : pts) set_cell(cx + p[0], cy + p[1], true);
    }

    void stamp_r_pentomino(int cx, int cy) noexcept {
        static constexpr int pts[][2] = {{1,0},{2,0},{0,1},{1,1},{1,2}};
        for (const auto& p : pts) set_cell(cx + p[0], cy + p[1], true);
    }

    void stamp_acorn(int cx, int cy) noexcept {
        static constexpr int pts[][2] = {{1,0},{3,1},{0,2},{1,2},{4,2},{5,2},{6,2}};
        for (const auto& p : pts) set_cell(cx + p[0], cy + p[1], true);
    }

    void stamp_gosper_gun(int cx, int cy) noexcept {
        static constexpr int pts[][2] = {
            {24,0},{22,1},{24,1},{12,2},{13,2},{20,2},{21,2},{34,2},{35,2},
            {11,3},{15,3},{20,3},{21,3},{34,3},{35,3},{0,4},{1,4},{10,4},
            {16,4},{20,4},{21,4},{0,5},{1,5},{10,5},{14,5},{16,5},{17,5},
            {22,5},{24,5},{10,6},{16,6},{24,6},{11,7},{15,7},{12,8},{13,8}
        };
        for (const auto& p : pts) set_cell(cx + p[0], cy + p[1], true);
    }

    void stamp_pulsar(int cx, int cy) noexcept {
        static constexpr int q[][2] = {
            {2,0},{3,0},{4,0},{0,2},{5,2},{0,3},{5,3},{0,4},{5,4},{2,5},{3,5},{4,5}
        };
        for (const auto& p : q) {
            set_cell(cx + p[0], cy + p[1], true);
            set_cell(cx - p[0] - 1, cy + p[1], true);
            set_cell(cx + p[0], cy - p[1] - 1, true);
            set_cell(cx - p[0] - 1, cy - p[1] - 1, true);
        }
    }

    /// Run one full generation using any L01Q consteval 64-cell SWAR kernel (0 branches, 0 idivs).
    template <auto Kernel>
    [[gnu::always_inline]] void step_l0_swar() noexcept {
        const uint64_t* __restrict src = cur.data();
        uint64_t* __restrict dst = nxt.data();

        for (std::size_t y = 0; y < H; ++y) {
            const std::size_t y_up = (y == 0) ? (H - 1) : (y - 1);
            const std::size_t y_dn = (y + 1 == H) ? 0 : (y + 1);
            const uint64_t* r_up = src + y_up * kWordsPerRow;
            const uint64_t* r_md = src + y * kWordsPerRow;
            const uint64_t* r_dn = src + y_dn * kWordsPerRow;
            uint64_t* out = dst + y * kWordsPerRow;

            for (std::size_t wx = 0; wx < kWordsPerRow; ++wx) {
                const std::size_t w_l = (wx == 0) ? (kWordsPerRow - 1) : (wx - 1);
                const std::size_t w_r = (wx + 1 == kWordsPerRow) ? 0 : (wx + 1);

                const uint64_t u = r_up[wx], m = r_md[wx], d = r_dn[wx];
                const uint64_t ul = (u << 1) | (r_up[w_l] >> 63);
                const uint64_t ur = (u >> 1) | (r_up[w_r] << 63);
                const uint64_t ml = (m << 1) | (r_md[w_l] >> 63);
                const uint64_t mr = (m >> 1) | (r_md[w_r] << 63);
                const uint64_t dl = (d << 1) | (r_dn[w_l] >> 63);
                const uint64_t dr = (d >> 1) | (r_dn[w_r] << 63);

                out[wx] = Kernel(m, ul, u, ur, ml, mr, dl, d, dr);
            }
        }
        std::swap(cur, nxt);
        ++generation;
    }

    /// Run one full generation using an 18-bit B/S rule mask baked from a live-edited .l01q kernel!
    /// bits 0..8 = birth for n=0..8; bits 9..17 = survival for n=0..8.
    /// Still runs 64 cells at a time using the exact same bit-parallel full-adder tree!
    void step_rule_mask(uint32_t rule_mask) noexcept {
        const uint64_t* __restrict src = cur.data();
        uint64_t* __restrict dst = nxt.data();

        for (std::size_t y = 0; y < H; ++y) {
            const std::size_t y_up = (y == 0) ? (H - 1) : (y - 1);
            const std::size_t y_dn = (y + 1 == H) ? 0 : (y + 1);
            const uint64_t* r_up = src + y_up * kWordsPerRow;
            const uint64_t* r_md = src + y * kWordsPerRow;
            const uint64_t* r_dn = src + y_dn * kWordsPerRow;
            uint64_t* out = dst + y * kWordsPerRow;

            for (std::size_t wx = 0; wx < kWordsPerRow; ++wx) {
                const std::size_t w_l = (wx == 0) ? (kWordsPerRow - 1) : (wx - 1);
                const std::size_t w_r = (wx + 1 == kWordsPerRow) ? 0 : (wx + 1);

                const uint64_t u = r_up[wx], m = r_md[wx], d = r_dn[wx];
                const uint64_t n0 = (u << 1) | (r_up[w_l] >> 63);
                const uint64_t n1 = u;
                const uint64_t n2 = (u >> 1) | (r_up[w_r] << 63);
                const uint64_t n3 = (m << 1) | (r_md[w_l] >> 63);
                const uint64_t n4 = (m >> 1) | (r_md[w_r] << 63);
                const uint64_t n5 = (d << 1) | (r_dn[w_l] >> 63);
                const uint64_t n6 = d;
                const uint64_t n7 = (d >> 1) | (r_dn[w_r] << 63);

                const uint64_t x0 = n0 ^ n1, s0 = x0 ^ n2, c0 = (n0 & n1) | (x0 & n2);
                const uint64_t x1 = n3 ^ n4, s1 = x1 ^ n5, c1 = (n3 & n4) | (x1 & n5);
                const uint64_t s2 = n6 ^ n7, c2 = n6 & n7;
                const uint64_t x2 = s0 ^ s1, b0 = x2 ^ s2, c3 = (s0 & s1) | (x2 & s2);
                const uint64_t x3 = c0 ^ c1, t1 = x3 ^ c2, d0 = (c0 & c1) | (x3 & c2);
                const uint64_t b1 = t1 ^ c3, d1 = t1 & c3;
                const uint64_t b2 = d0 ^ d1, b3 = d0 & d1;

                uint64_t res = 0;
                for (unsigned k = 0; k <= 8; ++k) {
                    const uint64_t born_k = (rule_mask >> k) & 1U;
                    const uint64_t surv_k = (rule_mask >> (9U + k)) & 1U;
                    if (!born_k && !surv_k) continue;
                    const uint64_t eq = ((k & 1U) ? b0 : ~b0) &
                                        ((k & 2U) ? b1 : ~b1) &
                                        ((k & 4U) ? b2 : ~b2) &
                                        ((k & 8U) ? b3 : ~b3);
                    if (born_k && surv_k)      res |= eq;
                    else if (born_k)           res |= eq & ~m;
                    else                       res |= eq & m;
                }
                out[wx] = res;
            }
        }
        std::swap(cur, nxt);
        ++generation;
    }
};

} // namespace life
