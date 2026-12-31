#pragma once
// =============================================================================
// L01Q Formal Throughput Benchmark Suite (Shared Native AVX2 + WebAssembly SIMD128)
// =============================================================================
// Covers 14 workloads across 4 categories:
//   - Pure Math (7): isqrt_u64, powmod_const, mat4_vec4, collatz_sweep,
//                    binary_gcd, sieve_3tier, pascal_rodata
//   - Finance & Quant (3): fee_risk_u64, black_scholes, lut2d_bicubic
//   - SIMD & DSP (2): sdf_raymarch, audio_waveshaper
//   - Systems (2): wire_risk_map, spsc_ring_burst (native multi-core only)
// =============================================================================

#include "baseline_fastmath.h"

#include <l01q/l01q.h>
#include <l01q/batch.h>
#include <l01q/bench.h>
#include <l01q/map.h>
#include <l01q/ring.h>
#include <l01q/thread.h>

#if defined(L01Q_BENCH_HAS_RIGTORP)
#include <rigtorp/SPSCQueue.h>
#endif
#if defined(L01Q_BENCH_HAS_ANKERL)
#include <ankerl/unordered_dense.h>
#endif
#if defined(L01Q_BENCH_HAS_GLM)
#include <glm/glm.hpp>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace l01qbench {

struct BenchMeta {
    std::string_view id;
    std::string_view name;
    std::string_view category;   // "math", "finance", "simd", "systems"
    std::string_view cat_label;  // "Pure Math", "Finance & Quant", "SIMD & DSP", "Systems"
    std::string_view unit;       // e.g. "M ops/s"
    std::string_view baseline_label;
    std::string_view l01q_label;
    std::string_view description;
    std::string_view l01q_source;
    std::string_view cpp_source;
    l01q::AuditReport audit{};
    bool wasm_supported = true;
};

struct BenchOutcome {
    std::string id;
    bool ran = false;
    bool verified = false;
    double baseline_mops = 0.0;
    double l01q_mops = 0.0;
    double baseline_ns = 0.0;
    double l01q_ns = 0.0;
    double baseline_cyc = 0.0;
    double l01q_cyc = 0.0;
    double speedup = 1.0;
    uint64_t total_ops = 0;
    std::string accuracy_note;
    // Optional 3rd Known Standard baseline (e.g. libmvec/-ffast-math, rigtorp::SPSCQueue, ankerl::unordered_dense, GLM)
    bool has_std = false;
    std::string std_label;
    double std_mops = 0.0;
    double std_ns = 0.0;
    double speedup_vs_std = 1.0;
    // Hardware roofline / standard leaderboard note (e.g. % of STREAM GB/s, GFLOP/s, Dave's Garage passes/5s)
    std::string roofline_note;
    // Optional Linux PMU metrics (native only, --pmu)
    bool has_pmu = false;
    double baseline_ipc = 0.0;
    double l01q_ipc = 0.0;
    uint64_t baseline_branch_misses = 0;
    uint64_t l01q_branch_misses = 0;
};

// =============================================================================
// Interleaved Timing Helper (AB / BA to cancel turbo & thermal drift)
// =============================================================================
template <typename FnBase, typename FnL0>
inline void measure_interleaved(
    int rounds, uint64_t ops_per_round, bool enable_pmu,
    FnBase&& fn_base, FnL0&& fn_l01q, BenchOutcome& out) noexcept {
    // Warm up
    fn_base();
    fn_l01q();

    double base_ns = 0.0, l01q_ns = 0.0;
    uint64_t base_cyc = 0, l01q_cyc = 0;

    for (int r = 0; r < rounds; ++r) {
        auto run_b = [&] {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t c0 = l01q::rdtsc_start();
            fn_base();
            const uint64_t c1 = l01q::rdtsc_end();
            const auto t1 = std::chrono::steady_clock::now();
            base_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
            base_cyc += (c1 - c0);
        };
        auto run_l = [&] {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t c0 = l01q::rdtsc_start();
            fn_l01q();
            const uint64_t c1 = l01q::rdtsc_end();
            const auto t1 = std::chrono::steady_clock::now();
            l01q_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
            l01q_cyc += (c1 - c0);
        };
        if ((r & 1) == 0) { run_b(); run_l(); }
        else              { run_l(); run_b(); }
    }

    const double total_ops = static_cast<double>(rounds) * static_cast<double>(ops_per_round);
    out.total_ops = static_cast<uint64_t>(total_ops);
    out.baseline_ns = base_ns / total_ops;
    out.l01q_ns = l01q_ns / total_ops;
    out.baseline_mops = (out.baseline_ns > 0.0) ? (1000.0 / out.baseline_ns) : 0.0;
    out.l01q_mops = (out.l01q_ns > 0.0) ? (1000.0 / out.l01q_ns) : 0.0;
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__)
    out.baseline_cyc = static_cast<double>(base_cyc) / total_ops;
    out.l01q_cyc = static_cast<double>(l01q_cyc) / total_ops;
#else
    (void)base_cyc;
    (void)l01q_cyc;
    out.baseline_cyc = 0.0;
    out.l01q_cyc = 0.0;
#endif
    out.speedup = (out.l01q_ns > 0.0) ? (out.baseline_ns / out.l01q_ns) : 1.0;

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    if (enable_pmu) {
        l01q::PmuCounters pmu;
        if (pmu.available()) {
            auto sb = pmu.measure([&] { fn_base(); });
            auto sl = pmu.measure([&] { fn_l01q(); });
            if (sb.available && sl.available) {
                out.has_pmu = true;
                out.baseline_ipc = sb.ipc();
                out.l01q_ipc = sl.ipc();
                out.baseline_branch_misses = sb.branch_misses;
                out.l01q_branch_misses = sl.branch_misses;
            }
        }
    }
#else
    (void)enable_pmu;
#endif
    out.ran = true;
}

// =============================================================================
// Deterministic PRNG for reproducible test datasets
// =============================================================================
inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// =============================================================================
// 1. PURE MATH: Branchless 32-step Integer Square Root (u64)
// =============================================================================
inline constexpr l01q::FixedString kSrcIsqrt = R"(fn isqrt_u64(n: u64) -> u64 {
    let mut rem: u64 = n;
    let mut res: u64 = 0;
    unroll for i in 0..32 {
        let bit = 1 << (62 - i * 2);
        let trial = res + bit;
        let ge = rem >= trial;
        rem = if ge { rem - trial } else { rem };
        res = (res >> 1) + if ge { bit } else { 0 };
    }
    return res;
})";
inline constexpr auto kIsqrt = l01q::compile<kSrcIsqrt>();
static_assert(l01q::audit(kIsqrt).branches == 0 && l01q::audit(kIsqrt).idivs == 0);
static_assert(kIsqrt(0ULL) == 0ULL && kIsqrt(15ULL) == 3ULL && kIsqrt(16ULL) == 4ULL);
static_assert(kIsqrt(1000000000000ULL) == 1000000ULL);

[[gnu::noinline]] inline uint64_t cpp_isqrt_newton(uint64_t n) noexcept {
    if (n < 2) return n;
    uint64_t x = 1ULL << ((64 - std::countl_zero(n) + 1) >> 1);
    while (true) {
        uint64_t y = (x + n / x) >> 1;
        if (y >= x) return x;
        x = y;
    }
}

// =============================================================================
// 2. PURE MATH: Fixed-Modulus Fast Exponentiation (powmod mod 10^9+7)
// =============================================================================
inline constexpr l01q::FixedString kSrcPowmod = R"(fn powmod_1e9p7(base: u64, exp: u64) -> u64 {
    let mut b: u64 = base % 1000000007;
    let mut acc: u64 = 1;
    unroll for i in 0..30 {
        let bit = (exp >> i) & 1;
        let prod = (acc * b) % 1000000007;
        acc = if bit != 0 { prod } else { acc };
        b = (b * b) % 1000000007;
    }
    return acc;
})";
inline constexpr auto kPowmod = l01q::compile<kSrcPowmod>();
static_assert(l01q::audit(kPowmod).branches == 0 && l01q::audit(kPowmod).idivs == 0);
static_assert(kPowmod(2ULL, 10ULL) == 1024ULL);

[[gnu::noinline]] inline uint64_t cpp_powmod_naive(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t acc = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) acc = (acc * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return acc;
}

// =============================================================================
// 3. PURE MATH: Fixed-Size 4x4 Matrix-Vector Multiply (SimdF32 SoA)
// =============================================================================
inline constexpr l01q::FixedString kSrcMat4Vec4 = R"(fn mat4_vec4(
    v: in_rec,
    out: out_rec
) -> u64 {
    // Fixed orthonormal + projection 4x4 transform (16 FMA ops, 0 branches)
    let x = v.x; let y = v.y; let z = v.z; let w = v.w;
    out.ox = 0.8660254 * x - 0.5000000 * y + 0.1250000 * z + 1.5000000 * w;
    out.oy = 0.5000000 * x + 0.8660254 * y - 0.2500000 * z - 0.7500000 * w;
    out.oz = -0.1250000 * x + 0.2500000 * y + 0.9600000 * z + 0.2500000 * w;
    out.ow = 0.0500000 * x - 0.0250000 * y + 0.1000000 * z + 1.0000000 * w;
    return 1;
})";
inline constexpr auto kMat4Vec4 = l01q::compile<kSrcMat4Vec4>();
static_assert(l01q::audit(kMat4Vec4).branches == 0 && l01q::audit(kMat4Vec4).idivs == 0);

[[gnu::noinline]] inline void cpp_mat4_vec4_scalar(
    int n, const float* x, const float* y, const float* z, const float* w,
    float* ox, float* oy, float* oz, float* ow) noexcept {
    for (int i = 0; i < n; ++i) {
        const float vx = x[i], vy = y[i], vz = z[i], vw = w[i];
        ox[i] =  0.8660254f * vx - 0.5000000f * vy + 0.1250000f * vz + 1.5000000f * vw;
        oy[i] =  0.5000000f * vx + 0.8660254f * vy - 0.2500000f * vz - 0.7500000f * vw;
        oz[i] = -0.1250000f * vx + 0.2500000f * vy + 0.9600000f * vz + 0.2500000f * vw;
        ow[i] =  0.0500000f * vx - 0.0250000f * vy + 0.1000000f * vz + 1.0000000f * vw;
    }
}

// =============================================================================
// 4. PURE MATH: Collatz Stopping Time (Branchless 16-step Unrolled Chunk)
// =============================================================================
inline constexpr l01q::FixedString kSrcCollatz = R"(fn collatz_16(n_in: u64) -> (u64, u64) {
    let mut n: u64 = n_in;
    let mut steps: u64 = 0;
    unroll for i in 0..16 {
        let active = n > 1;
        let is_odd = (n & 1) != 0;
        let nxt = if is_odd { n * 3 + 1 } else { n >> 1 };
        n = if active { nxt } else { n };
        steps = steps + if active { 1 } else { 0 };
    }
    return (n, steps);
})";
inline constexpr auto kCollatz16 = l01q::compile<kSrcCollatz>();
static_assert(l01q::audit(kCollatz16).branches == 0 && l01q::audit(kCollatz16).idivs == 0);

[[gnu::noinline]] inline uint64_t cpp_collatz_branching(uint64_t n) noexcept {
    uint64_t steps = 0;
    while (n > 1) {
        if (n & 1ULL) n = 3 * n + 1;
        else          n >>= 1;
        ++steps;
    }
    return steps;
}

inline uint64_t l01q_collatz_steps(uint64_t n) noexcept {
    uint64_t total = 0;
    while (n > 1) {
        auto [rn, rs] = kCollatz16(n);
        n = std::bit_cast<uint64_t>(rn);
        total += std::bit_cast<uint64_t>(rs);
    }
    return total;
}

// =============================================================================
// 5. PURE MATH: Binary GCD (Branchless 16-step Stein's Kernel)
// =============================================================================
inline constexpr l01q::FixedString kSrcBinaryGcd = R"(fn bgcd_step16(a_in: u64, b_in: u64) -> (u64, u64) {
    let mut a: u64 = a_in;
    let mut b: u64 = b_in;
    unroll for i in 0..16 {
        let done = b == 0;
        let b_even = (b & 1) == 0;
        let b_shift = b >> 1;
        // When b is odd, ensure a <= b via cmov swap, then b = (b - a) >> 1
        let swap = a > b;
        let lo = if swap { b } else { a };
        let hi = if swap { a } else { b };
        let diff_shift = (hi - lo) >> 1;
        a = if done { a } else { if b_even { a } else { lo } };
        b = if done { 0 } else { if b_even { b_shift } else { diff_shift } };
    }
    return (a, b);
})";
inline constexpr auto kBinaryGcd16 = l01q::compile<kSrcBinaryGcd>();
static_assert(l01q::audit(kBinaryGcd16).branches == 0 && l01q::audit(kBinaryGcd16).idivs == 0);

[[gnu::noinline]] inline uint64_t cpp_euclid_gcd(uint64_t a, uint64_t b) noexcept {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t l01q_binary_gcd(uint64_t a, uint64_t b) noexcept {
    if (a == 0) return b;
    if (b == 0) return a;
    const unsigned shift = static_cast<unsigned>(std::countr_zero(a | b));
    a >>= std::countr_zero(a);
    b >>= std::countr_zero(b);
    while (b != 0) {
        auto [ra, rb] = kBinaryGcd16(a, b);
        a = std::bit_cast<uint64_t>(ra);
        b = std::bit_cast<uint64_t>(rb);
    }
    return a << shift;
}

// =============================================================================
// 6. PURE MATH: 3-Tier Sieve of Eratosthenes (L01Q Mod-30 8-Spoke Wheel, 33.3 KB L1d)
// =============================================================================
inline constexpr l01q::FixedString kSrcSieveBit = R"(fn mod30_pos(n: u64) -> (u64, u64) {
    // 128-bit Granlund-Montgomery magic div/mod 30 (0 branches, 0 idivs)
    // Evaluated at consteval time to emit 8x8 .rodata mod-30 wheel tables!
    let q = n / 30;
    let r = n % 30;
    let b = if r == 1  { 0 }
       else { if r == 7  { 1 }
       else { if r == 11 { 2 }
       else { if r == 13 { 3 }
       else { if r == 17 { 4 }
       else { if r == 19 { 5 }
       else { if r == 23 { 6 }
       else { 7 } } } } } } };
    return (q, 1 << b);
})";
inline constexpr auto kSieveMod30Pos = l01q::compile<kSrcSieveBit>();
static_assert(l01q::audit(kSieveMod30Pos).branches == 0 && l01q::audit(kSieveMod30Pos).idivs == 0);

inline constexpr auto kSieveOddBit = l01q::compile<R"(fn sieve_odd_bit(odd_val: u64) -> (u64, u64) {
    let idx = odd_val >> 1;
    let word = idx >> 6;
    let mask = 1 << (idx & 63);
    return (word, mask);
})">();
static_assert(l01q::audit(kSieveOddBit).branches == 0 && l01q::audit(kSieveOddBit).idivs == 0);

inline constexpr auto kSieveTailMask = l01q::compile<R"(fn wheel_tail_mask(limit: u64) -> (u64, u64) {
    let full = limit / 30;
    let rem  = limit % 30;
    let m0 = if 1  <= rem { 1   } else { 0 };
    let m1 = if 7  <= rem { 2   } else { 0 };
    let m2 = if 11 <= rem { 4   } else { 0 };
    let m3 = if 13 <= rem { 8   } else { 0 };
    let m4 = if 17 <= rem { 16  } else { 0 };
    let m5 = if 19 <= rem { 32  } else { 0 };
    let m6 = if 23 <= rem { 64  } else { 0 };
    let m7 = if 29 <= rem { 128 } else { 0 };
    return (full, m0 | m1 | m2 | m3 | m4 | m5 | m6 | m7);
})">();
static_assert(l01q::audit(kSieveTailMask).branches == 0 && l01q::audit(kSieveTailMask).idivs == 0);

struct SieveWheelTables {
    std::array<uint32_t, 8> res{1, 7, 11, 13, 17, 19, 23, 29};
    std::array<std::array<uint8_t, 8>, 8> carry{};
    std::array<std::array<uint8_t, 8>, 8> mask{};
};

consteval SieveWheelTables build_sieve_wheel_tables() noexcept {
    SieveWheelTables t{};
    for (unsigned a = 0; a < 8; ++a) {
        for (unsigned b = 0; b < 8; ++b) {
            auto [rq, rm] = kSieveMod30Pos(static_cast<uint64_t>(t.res[a]) * t.res[b]);
            t.carry[a][b] = static_cast<uint8_t>(std::bit_cast<uint64_t>(rq));
            t.mask[a][b]  = static_cast<uint8_t>(std::bit_cast<uint64_t>(rm));
        }
    }
    return t;
}

inline constexpr SieveWheelTables kSieveWheel = build_sieve_wheel_tables();

// Tier 1: Naive byte array
[[gnu::noinline]] inline uint64_t sieve_tier1_naive(uint32_t limit) {
    std::vector<uint8_t> is_comp(limit + 1, 0);
    if (limit < 2) return 0;
    for (uint32_t p = 2; static_cast<uint64_t>(p) * p <= limit; ++p) {
        if (!is_comp[p]) {
            for (uint32_t m = p * p; m <= limit; m += p) is_comp[m] = 1;
        }
    }
    uint64_t cnt = 0;
    for (uint32_t i = 2; i <= limit; ++i) cnt += (is_comp[i] == 0);
    return cnt;
}

// Tier 2: Odds-only bit-packed uint64_t using L01Q shift/mask kernel
[[gnu::noinline]] inline uint64_t sieve_tier2_bitpacked(uint32_t limit) {
    if (limit < 2) return 0;
    const uint32_t odd_count = (limit - 1) / 2 + 1;
    const uint32_t words = (odd_count + 63) / 64;
    std::vector<uint64_t> bits(words, 0ULL);
    for (uint32_t p = 3; static_cast<uint64_t>(p) * p <= limit; p += 2) {
        auto [rw0, rm0] = kSieveOddBit(p);
        const uint64_t w0 = std::bit_cast<uint64_t>(rw0);
        const uint64_t m0 = std::bit_cast<uint64_t>(rm0);
        if ((bits[w0] & m0) == 0) {
            const uint32_t step = p << 1;
            for (uint32_t m = p * p; m <= limit; m += step) {
                auto [rw, rmask] = kSieveOddBit(m);
                bits[std::bit_cast<uint64_t>(rw)] |= std::bit_cast<uint64_t>(rmask);
            }
        }
    }
    uint64_t cnt = 1; // prime 2
    for (uint32_t n = 3; n <= limit; n += 2) {
        auto [rw, rmask] = kSieveOddBit(n);
        cnt += ((bits[std::bit_cast<uint64_t>(rw)] & std::bit_cast<uint64_t>(rmask)) == 0);
    }
    return cnt;
}

// Tier 3: L1d-resident (33.3 KB) Mod-30 8-spoke wheel using L01Q consteval-generated tables
[[gnu::noinline]] inline uint64_t sieve_tier3_segmented_wheel(uint32_t limit) {
    if (limit < 2) return 0;
    if (limit < 3) return 1;
    if (limit < 5) return 2;
    if (limit < 7) return 3;

    const uint64_t nbytes = static_cast<uint64_t>(limit) / 30ULL + 1ULL;
    std::vector<uint8_t> bits(nbytes + 8ULL, 0);
    uint8_t* __restrict b = bits.data();
    b[0] |= 1U; // 30*0 + 1 = 1 is not prime

    const uint64_t q_lim = kIsqrt(limit);
    const uint64_t max_blk = q_lim / 30ULL;

    for (uint64_t blk = 0; blk <= max_blk; ++blk) {
        const uint8_t byte = b[blk];
        if (byte == 0xFFU) continue;

        for (unsigned spoke = 0; spoke < 8; ++spoke) {
            if ((byte & (1U << spoke)) != 0) continue;
            const uint64_t p = blk * 30ULL + kSieveWheel.res[spoke];
            if (p > q_lim) break;

            const uint64_t p_blk  = p * blk;
            const uint64_t p_blk1 = p_blk + p;
            const auto& carry = kSieveWheel.carry[spoke];
            const auto& masks = kSieveWheel.mask[spoke];

            uint64_t j0 = (0 < spoke ? p_blk1 : p_blk) + blk * 1ULL  + carry[0];
            uint64_t j1 = (1 < spoke ? p_blk1 : p_blk) + blk * 7ULL  + carry[1];
            uint64_t j2 = (2 < spoke ? p_blk1 : p_blk) + blk * 11ULL + carry[2];
            uint64_t j3 = (3 < spoke ? p_blk1 : p_blk) + blk * 13ULL + carry[3];
            uint64_t j4 = (4 < spoke ? p_blk1 : p_blk) + blk * 17ULL + carry[4];
            uint64_t j5 = (5 < spoke ? p_blk1 : p_blk) + blk * 19ULL + carry[5];
            uint64_t j6 = (6 < spoke ? p_blk1 : p_blk) + blk * 23ULL + carry[6];
            uint64_t j7 = (7 < spoke ? p_blk1 : p_blk) + blk * 29ULL + carry[7];
            const uint8_t m0 = masks[0], m1 = masks[1], m2 = masks[2], m3 = masks[3];
            const uint8_t m4 = masks[4], m5 = masks[5], m6 = masks[6], m7 = masks[7];

            uint64_t j_max = std::max({j0, j1, j2, j3, j4, j5, j6, j7});
            while (j_max < nbytes) {
                b[j0] |= m0; j0 += p;
                b[j1] |= m1; j1 += p;
                b[j2] |= m2; j2 += p;
                b[j3] |= m3; j3 += p;
                b[j4] |= m4; j4 += p;
                b[j5] |= m5; j5 += p;
                b[j6] |= m6; j6 += p;
                b[j7] |= m7; j7 += p;
                j_max += p;
            }
            if (j0 < nbytes) b[j0] |= m0;
            if (j1 < nbytes) b[j1] |= m1;
            if (j2 < nbytes) b[j2] |= m2;
            if (j3 < nbytes) b[j3] |= m3;
            if (j4 < nbytes) b[j4] |= m4;
            if (j5 < nbytes) b[j5] |= m5;
            if (j6 < nbytes) b[j6] |= m6;
            if (j7 < nbytes) b[j7] |= m7;
        }
    }

    uint64_t cnt = 3; // primes 2, 3, 5
    auto [rfull, rmask] = kSieveTailMask(limit);
    const uint64_t full_bytes = std::bit_cast<uint64_t>(rfull);
    const uint8_t tail_mask = static_cast<uint8_t>(std::bit_cast<uint64_t>(rmask));
    const uint64_t full_words = full_bytes >> 3;
    for (uint64_t w = 0; w < full_words; ++w) {
        uint64_t v = 0;
        std::memcpy(&v, b + (w << 3), 8);
        cnt += static_cast<uint64_t>(std::popcount(~v));
    }
    for (uint64_t i = full_words << 3; i < full_bytes; ++i) {
        cnt += static_cast<uint64_t>(std::popcount(static_cast<uint8_t>(~b[i])));
    }
    cnt += static_cast<uint64_t>(std::popcount(static_cast<uint8_t>((~b[full_bytes]) & tail_mask)));
    return cnt;
}

// =============================================================================
// 7. PURE MATH: Pascal's Triangle / Binomial Coefficients (consteval .rodata)
// =============================================================================
inline constexpr l01q::FixedString kSrcPascalAdd = R"(fn pascal_add(a: u64, b: u64) -> u64 {
    let s = a + b;
    return if s >= 1000000007 { s - 1000000007 } else { s };
})";
inline constexpr auto kPascalAdd = l01q::compile<kSrcPascalAdd>();
static_assert(l01q::audit(kPascalAdd).branches == 0 && l01q::audit(kPascalAdd).idivs == 0);

consteval std::array<std::array<uint64_t, 65>, 65> build_pascal_rodata() noexcept {
    std::array<std::array<uint64_t, 65>, 65> tbl{};
    for (std::size_t n = 0; n <= 64; ++n) {
        tbl[n][0] = 1;
        tbl[n][n] = 1;
        for (std::size_t k = 1; k < n; ++k) {
            tbl[n][k] = kPascalAdd(tbl[n - 1][k - 1], tbl[n - 1][k]);
        }
    }
    return tbl;
}

inline constexpr auto kPascalTable = build_pascal_rodata();
static_assert(kPascalTable[10][5] == 252ULL);
static_assert(kPascalTable[20][10] == 184756ULL);
static_assert(kPascalTable[30][15] == 155117520ULL);

[[gnu::noinline]] inline uint64_t cpp_binom_runtime(uint32_t n, uint32_t k) noexcept {
    if (k > n) return 0;
    if (k > n - k) k = n - k;
    constexpr uint64_t kMod = 1000000007ULL;
    uint64_t num = 1, den = 1;
    for (uint32_t i = 1; i <= k; ++i) {
        num = (num * (n - k + i)) % kMod;
        den = (den * i) % kMod;
    }
    return (num * cpp_powmod_naive(den, kMod - 2, kMod)) % kMod;
}

// =============================================================================
// 8. FINANCE & QUANT: Branchless Tiered Fee + Pre-Trade Risk (u64)
// =============================================================================
inline constexpr l01q::FixedString kSrcFeeRisk = R"(fn calc_fee(notional: u64, is_vip: u64, tier: u64) -> u64 {
    let base_bps = if tier == 0 { 25 } else { if tier == 1 { 15 } else { 9 } };
    let bps = if is_vip != 0 { base_bps - 4 } else { base_bps };
    let prod = notional * bps;
    let q = prod / 10000;
    let r = prod % 10000;
    let rounded = q + if r >= 5000 { 1 } else { 0 };
    return clamp(rounded, 1, 50000);
})";
inline constexpr auto kFeeRisk = l01q::compile<kSrcFeeRisk>();
static_assert(l01q::audit(kFeeRisk).branches == 0 && l01q::audit(kFeeRisk).idivs == 0);

[[gnu::noinline]] inline uint64_t cpp_fee_naive(uint64_t notional, uint64_t is_vip, uint64_t tier, uint64_t denom) noexcept {
    uint64_t bps = 25;
    if (tier == 1) bps = 15;
    else if (tier >= 2) bps = 9;
    if (is_vip != 0) bps -= 4;
    uint64_t prod = notional * bps;
    uint64_t q = prod / denom;
    uint64_t r = prod % denom;
    if (r >= denom / 2) q += 1;
    if (q < 1) return 1;
    if (q > 50000) return 50000;
    return q;
}

// =============================================================================
// 9. FINANCE & QUANT: Batch Black-Scholes Call Option Pricing (SimdF32 SoA)
// =============================================================================
inline constexpr l01q::FixedString kSrcBlackScholes = R"(fn bs_call(
    opt: in_rec,
    out: out_rec
) -> u64 {
    let s = opt.s;
    let k = opt.k;
    let r = opt.r;
    let v = opt.v;
    let t = opt.t;
    let sqrt_t = fast_sqrt(t);
    let vol_t = v * sqrt_t;
    let d1 = (fast_log(s / k) + (r + 0.5 * v * v) * t) / vol_t;
    let d2 = d1 - vol_t;
    let nd1 = fast_norm_cdf(d1);
    let nd2 = fast_norm_cdf(d2);
    let disc = fast_exp(0.0 - r * t);
    out.price = s * nd1 - k * disc * nd2;
    return 1;
})";
inline constexpr auto kBlackScholes = l01q::compile<kSrcBlackScholes>();
static_assert(l01q::audit(kBlackScholes).branches == 0 && l01q::audit(kBlackScholes).idivs == 0);

[[gnu::noinline]] inline void cpp_black_scholes_scalar(
    int n, const float* s, const float* k, const float* r, const float* v, const float* t,
    float* out_price) noexcept {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (int i = 0; i < n; ++i) {
        const double si = s[i], ki = k[i], ri = r[i], vi = v[i], ti = t[i];
        const double vt = vi * std::sqrt(ti);
        const double d1 = (std::log(si / ki) + (ri + 0.5 * vi * vi) * ti) / vt;
        const double d2 = d1 - vt;
        const double nd1 = 0.5 * std::erfc(-d1 * kInvSqrt2);
        const double nd2 = 0.5 * std::erfc(-d2 * kInvSqrt2);
        out_price[i] = static_cast<float>(si * nd1 - ki * std::exp(-ri * ti) * nd2);
    }
}

// =============================================================================
// 10. FINANCE & QUANT: 2D Bicubic Surface Evaluation (SimdF32 SoA vs Scalar)
// =============================================================================
// Evaluates a 2D bicubic Chebyshev surface polynomial (16-term Horner/Estrin)
// representing an implied-vol smile surface over (moneyness u, tenor v).
inline constexpr l01q::FixedString kSrcBicubic2D = R"(fn bicubic_vol_surface(
    q: in_rec,
    out: out_rec
) -> u64 {
    let x = q.u;
    let y = q.v;
    // 4x4 bicubic polynomial in (x, y) via nested Horner (15 FMAs, 0 branches)
    let r0 = 0.2200 + x * (-0.0850 + x * (0.0420 + x * (-0.0080)));
    let r1 = -0.0310 + x * ( 0.0190 + x * (-0.0070 + x * ( 0.0015)));
    let r2 =  0.0140 + x * (-0.0060 + x * ( 0.0025 + x * (-0.0004)));
    let r3 = -0.0030 + x * ( 0.0012 + x * (-0.0005 + x * ( 0.0001)));
    out.vol = r0 + y * (r1 + y * (r2 + y * r3));
    return 1;
})";
inline constexpr auto kBicubic2D = l01q::compile<kSrcBicubic2D>();
static_assert(l01q::audit(kBicubic2D).branches == 0 && l01q::audit(kBicubic2D).idivs == 0);

[[gnu::noinline]] inline void cpp_bicubic_scalar(
    int n, const float* u, const float* v, float* out_vol) noexcept {
    for (int i = 0; i < n; ++i) {
        const double x = u[i], y = v[i];
        const double r0 = 0.2200 + x * (-0.0850 + x * (0.0420 + x * (-0.0080)));
        const double r1 = -0.0310 + x * ( 0.0190 + x * (-0.0070 + x * ( 0.0015)));
        const double r2 =  0.0140 + x * (-0.0060 + x * ( 0.0025 + x * (-0.0004)));
        const double r3 = -0.0030 + x * ( 0.0012 + x * (-0.0005 + x * ( 0.0001)));
        out_vol[i] = static_cast<float>(r0 + y * (r1 + y * (r2 + y * r3)));
    }
}

// =============================================================================
// 11. SIMD & DSP: 12-Step Unrolled 3D SDF Raymarcher (SimdF32 SoA)
// =============================================================================
inline constexpr l01q::FixedString kSrcSdfRaymarch = R"(fn sdf_raymarch12(
    ray: in_rec,
    out: out_rec
) -> u64 {
    let mut t: f64 = 0.25;
    unroll for step in 0..12 {
        let px = ray.dx * t;
        let py = ray.dy * t;
        let pz = ray.dz * t - 4.0;
        let d_sphere = fast_sqrt(px * px + py * py + pz * pz) - 1.35;
        let d_floor  = py + 1.8 + 0.15 * fast_sin(px * 1.5) * fast_cos(pz * 1.5);
        let d = min(d_sphere, d_floor);
        t = t + clamp(d, 0.0, 2.5);
    }
    out.dist = t;
    return 1;
})";
inline constexpr auto kSdfRaymarch = l01q::compile<kSrcSdfRaymarch>();
static_assert(l01q::audit(kSdfRaymarch).branches == 0 && l01q::audit(kSdfRaymarch).idivs == 0);

[[gnu::noinline]] inline void cpp_sdf_raymarch_scalar(
    int n, const float* dx, const float* dy, const float* dz, float* out_dist) noexcept {
    for (int i = 0; i < n; ++i) {
        float t = 0.25f;
        const float rdx = dx[i], rdy = dy[i], rdz = dz[i];
        for (int s = 0; s < 12; ++s) {
            const float px = rdx * t;
            const float py = rdy * t;
            const float pz = rdz * t - 4.0f;
            const float d_sphere = std::sqrt(px * px + py * py + pz * pz) - 1.35f;
            const float d_floor  = py + 1.8f + 0.15f * std::sin(px * 1.5f) * std::cos(pz * 1.5f);
            const float d = std::min(d_sphere, d_floor);
            t += std::clamp(d, 0.0f, 2.5f);
        }
        out_dist[i] = t;
    }
}

// =============================================================================
// 12. SIMD & DSP: Nonlinear Audio Waveshaper + Soft Clipper (SimdF32 SoA)
// =============================================================================
inline constexpr l01q::FixedString kSrcWaveshaper = R"(fn waveshaper(
    in_s: in_rec,
    out: out_rec
) -> u64 {
    let x = clamp(in_s.sample * 2.4, -4.0, 4.0);
    // Smooth tanh-style saturation via fast_exp + subtle 2nd harmonic warmth
    let e2x = fast_exp(2.0 * x);
    let sat = (e2x - 1.0) / (e2x + 1.0);
    let harm = 0.08 * fast_sin(x * 3.14159265);
    out.y = clamp(sat + harm, -1.0, 1.0);
    return 1;
})";
inline constexpr auto kWaveshaper = l01q::compile<kSrcWaveshaper>();
static_assert(l01q::audit(kWaveshaper).branches == 0 && l01q::audit(kWaveshaper).idivs == 0);

[[gnu::noinline]] inline void cpp_waveshaper_scalar(
    int n, const float* in_s, float* out_y) noexcept {
    for (int i = 0; i < n; ++i) {
        const float x = std::clamp(in_s[i] * 2.4f, -4.0f, 4.0f);
        const float e2x = std::exp(2.0f * x);
        const float sat = (e2x - 1.0f) / (e2x + 1.0f);
        const float harm = 0.08f * std::sin(x * 3.14159265f);
        out_y[i] = std::clamp(sat + harm, -1.0f, 1.0f);
    }
}

// =============================================================================
// 13. SYSTEMS: Wire Decode + CRC32 l01q::map::Map + Branchless Risk Check
// =============================================================================
inline constexpr l01q::FixedString kSrcPretradeRisk = R"(fn pretrade_risk(
    qty: u64, px_ticks: u64, max_notional: u64, pos_limit: u64
) -> u64 {
    let notional = qty * px_ticks;
    let ok_notional = notional <= max_notional;
    let ok_qty = qty <= pos_limit;
    return if ok_notional & ok_qty { 1 } else { 0 };
})";
inline constexpr auto kPretradeRisk = l01q::compile<kSrcPretradeRisk>();
static_assert(l01q::audit(kPretradeRisk).branches == 0 && l01q::audit(kPretradeRisk).idivs == 0);

struct RiskLimitRec {
    uint64_t max_notional = 0;
    uint64_t pos_limit = 0;
};

struct alignas(32) WireOrderMsg {
    l01q::map::FixedBytes<8> sym{};
    uint64_t qty = 0;
    uint64_t px_ticks = 0;
    uint64_t pad = 0;
};

// =============================================================================
// 14. SYSTEMS: 2-Core Pinned SPSC Ring Burst Throughput (Native Multi-Core Only)
// =============================================================================
struct alignas(32) RingTickMsg {
    uint64_t seq = 0;
    uint64_t ts = 0;
    uint64_t px = 0;
    uint64_t qty = 0;
};

// =============================================================================
// Metadata Registry
// =============================================================================
inline const std::vector<BenchMeta>& registry() {
    static const std::vector<BenchMeta> kReg = {
        {
            "isqrt_u64", "Integer Square Root (u64)", "math", "Pure Math",
            "M ops/s", "C++23 clz + Newton", "L01Q Branchless 32-step",
            "Bit-by-bit 32-iteration unrolled branchless integer sqrt vs. C++23 std::countl_zero + Newton loop.",
            kSrcIsqrt.view(),
            "uint64_t cpp_isqrt_newton(uint64_t n) {\n"
            "    if (n < 2) return n;\n"
            "    uint64_t x = 1ULL << ((64 - std::countl_zero(n) + 1) >> 1);\n"
            "    while (true) {\n"
            "        uint64_t y = (x + n / x) >> 1;\n"
            "        if (y >= x) return x;\n"
            "        x = y;\n"
            "    }\n"
            "}",
            l01q::audit(kIsqrt), true
        },
        {
            "powmod_const", "Modular Exponentiation (mod 10^9+7)", "math", "Pure Math",
            "M ops/s", "C++ while + % idiv", "L01Q Unrolled Magic-Div",
            "30-bit square-and-multiply mod 10^9+7: L01Q lowers % MOD to 128-bit Granlund-Montgomery magic multiply with 0 branches.",
            kSrcPowmod.view(),
            "uint64_t cpp_powmod_naive(uint64_t base, uint64_t exp, uint64_t mod) {\n"
            "    uint64_t acc = 1;\n"
            "    base %= mod;\n"
            "    while (exp > 0) {\n"
            "        if (exp & 1ULL) acc = (acc * base) % mod;\n"
            "        base = (base * base) % mod;\n"
            "        exp >>= 1;\n"
            "    }\n"
            "    return acc;\n"
            "}",
            l01q::audit(kPowmod), true
        },
        {
            "mat4_vec4", "4x4 Matrix-Vector Batch (SoA)", "math", "Pure Math",
            "M vecs/s", "C++ Scalar 4x4", "L01Q SimdF32 SoA",
            "Contiguous SoA 4x4 matrix-vector transform saturating FMA/SIMD lanes (8-wide AVX2 / 4-wide WASM SIMD128).",
            kSrcMat4Vec4.view(),
            "for (int i = 0; i < n; ++i) {\n"
            "    ox[i] =  0.8660254f*x[i] - 0.5f*y[i] + 0.125f*z[i] + 1.5f*w[i];\n"
            "    oy[i] =  0.5f*x[i] + 0.8660254f*y[i] - 0.25f*z[i] - 0.75f*w[i];\n"
            "    oz[i] = -0.125f*x[i] + 0.25f*y[i] + 0.96f*z[i] + 0.25f*w[i];\n"
            "    ow[i] =  0.05f*x[i] - 0.025f*y[i] + 0.1f*z[i] + 1.0f*w[i];\n"
            "}",
            l01q::audit(kMat4Vec4), true
        },
        {
            "collatz_sweep", "Collatz Stopping Time Sweep", "math", "Pure Math",
            "M nums/s", "C++ Branching while", "L01Q Branchless 16-step",
            "Unpredictable odd/even parity trashes CPU branch predictors; L01Q unrolls 16 branchless cmov steps per chunk.",
            kSrcCollatz.view(),
            "uint64_t cpp_collatz_branching(uint64_t n) {\n"
            "    uint64_t steps = 0;\n"
            "    while (n > 1) {\n"
            "        if (n & 1ULL) n = 3 * n + 1;\n"
            "        else          n >>= 1;\n"
            "        ++steps;\n"
            "    }\n"
            "    return steps;\n"
            "}",
            l01q::audit(kCollatz16), true
        },
        {
            "binary_gcd", "Binary GCD (Stein's Algorithm)", "math", "Pure Math",
            "M pairs/s", "C++ Euclid (a % b)", "L01Q Branchless Stein-16",
            "Replaces expensive hardware integer modulo (a % b) with branchless shift/subtract/cmov-swap steps.",
            kSrcBinaryGcd.view(),
            "uint64_t cpp_euclid_gcd(uint64_t a, uint64_t b) {\n"
            "    while (b != 0) {\n"
            "        uint64_t t = a % b;\n"
            "        a = b;\n"
            "        b = t;\n"
            "    }\n"
            "    return a;\n"
            "}",
            l01q::audit(kBinaryGcd16), true
        },
        {
            "sieve_3tier", "Sieve of Eratosthenes (3-Tier, N=1M)", "math", "Pure Math",
            "M ints/s", "Tier 1: Naive Byte Array", "Tier 3: L1d Mod-30 Wheel + L01Q",
            "3-tier progression: Naive byte array -> Odds-only bit-packed -> 33.3 KB L1d-resident mod-30 8-spoke wheel with L01Q consteval .rodata tables (same algorithm as Dave's Garage PrimeCPP/solution_6).",
            kSrcSieveBit.view(),
            "// Tier 1: Naive uint8_t byte array\n"
            "for (uint32_t p = 2; (uint64_t)p * p <= limit; ++p)\n"
            "    if (!is_comp[p])\n"
            "        for (uint32_t m = p * p; m <= limit; m += p)\n"
            "            is_comp[m] = 1;",
            l01q::audit(kSieveMod30Pos), true
        },
        {
            "pascal_rodata", "Pascal's Triangle / Binomial (.rodata)", "math", "Pure Math",
            "M lookups/s", "C++ Runtime Multiplicative", "L01Q consteval .rodata LUT",
            "Evaluates L01Q pascal_add at consteval time to emit a zero-init .rodata table of C(n,k) mod 10^9+7.",
            kSrcPascalAdd.view(),
            "// Runtime multiplicative C(n, k) mod 10^9+7\n"
            "for (uint32_t i = 1; i <= k; ++i) {\n"
            "    num = (num * (n - k + i)) % kMod;\n"
            "    den = (den * i) % kMod;\n"
            "}\n"
            "return (num * powmod(den, kMod - 2, kMod)) % kMod;",
            l01q::audit(kPascalAdd), true
        },
        {
            "fee_risk_u64", "Branchless Tiered Fee + Clamp (u64)", "finance", "Finance & Quant",
            "M orders/s", "C++ Branching + idiv", "L01Q Branchless Magic-Div",
            "Unpredictable tier/VIP branches + /10000 & %10000 rounding lowered to zero branches and zero hardware divides.",
            kSrcFeeRisk.view(),
            "uint64_t bps = (tier == 1) ? 15 : ((tier >= 2) ? 9 : 25);\n"
            "if (is_vip != 0) bps -= 4;\n"
            "uint64_t prod = notional * bps;\n"
            "uint64_t q = prod / denom, r = prod % denom;\n"
            "if (r >= denom / 2) q += 1;\n"
            "return std::clamp<uint64_t>(q, 1, 50000);",
            l01q::audit(kFeeRisk), true
        },
        {
            "black_scholes", "Black-Scholes Option Pricing (SoA)", "finance", "Finance & Quant",
            "M opts/s", "C++ std::log/exp/erfc", "L01Q SimdF32 Quant Math",
            "Batch European Call pricing using L01Q branchless polynomial fast_log, fast_exp, fast_norm_cdf across SIMD lanes.",
            kSrcBlackScholes.view(),
            "const double vt = vi * std::sqrt(ti);\n"
            "const double d1 = (std::log(si / ki) + (ri + 0.5*vi*vi)*ti) / vt;\n"
            "const double d2 = d1 - vt;\n"
            "const double nd1 = 0.5 * std::erfc(-d1 * kInvSqrt2);\n"
            "const double nd2 = 0.5 * std::erfc(-d2 * kInvSqrt2);\n"
            "out[i] = si * nd1 - ki * std::exp(-ri * ti) * nd2;",
            l01q::audit(kBlackScholes), true
        },
        {
            "lut2d_bicubic", "2D Bicubic Vol Surface Eval (SoA)", "finance", "Finance & Quant",
            "M evals/s", "C++ Scalar Bicubic", "L01Q SimdF32 Bicubic",
            "16-term 2D bicubic Chebyshev surface polynomial (nested Horner FMAs) across contiguous SoA batches (default Streams=1 matches -ffast-math 1.0x).",
            kSrcBicubic2D.view(),
            "double r0 = 0.2200 + x*(-0.085 + x*(0.042 - 0.008*x));\n"
            "double r1 = -0.031 + x*( 0.019 + x*(-0.007 + 0.0015*x));\n"
            "double r2 =  0.014 + x*(-0.006 + x*( 0.0025 - 0.0004*x));\n"
            "double r3 = -0.003 + x*( 0.0012 + x*(-0.0005 + 0.0001*x));\n"
            "out[i] = r0 + y*(r1 + y*(r2 + y*r3));",
            l01q::audit(kBicubic2D), true
        },
        {
            "sdf_raymarch", "3D SDF Raymarcher (12-step Unrolled)", "simd", "SIMD & DSP",
            "M rays/s", "C++ Scalar Raymarch", "L01Q SimdF32 Unrolled",
            "12-step unrolled sphere+sinusoidal-floor SDF raymarcher running 8 rays/inst (AVX2) or 4 rays/inst (WASM SIMD128).",
            kSrcSdfRaymarch.view(),
            "for (int s = 0; s < 12; ++s) {\n"
            "    float px = rdx*t, py = rdy*t, pz = rdz*t - 4.0f;\n"
            "    float d_sph = std::sqrt(px*px + py*py + pz*pz) - 1.35f;\n"
            "    float d_flr = py + 1.8f + 0.15f*std::sin(px*1.5f)*std::cos(pz*1.5f);\n"
            "    t += std::clamp(std::min(d_sph, d_flr), 0.0f, 2.5f);\n"
            "}",
            l01q::audit(kSdfRaymarch), true
        },
        {
            "audio_waveshaper", "Audio Waveshaper + Soft Clipper", "simd", "SIMD & DSP",
            "M smpl/s", "C++ std::exp/sin", "L01Q SimdF32 DSP",
            "Real-time nonlinear tanh-style audio saturation + 2nd-harmonic warmth across 48 kHz audio buffers.",
            kSrcWaveshaper.view(),
            "float x = std::clamp(in_s[i] * 2.4f, -4.0f, 4.0f);\n"
            "float e2x = std::exp(2.0f * x);\n"
            "float sat = (e2x - 1.0f) / (e2x + 1.0f);\n"
            "float harm = 0.08f * std::sin(x * 3.14159265f);\n"
            "out_y[i] = std::clamp(sat + harm, -1.0f, 1.0f);",
            l01q::audit(kWaveshaper), true
        },
        {
            "wire_risk_map", "CRC32 RiskMap + Pre-Trade Risk", "systems", "Systems",
            "M msgs/s", "std::unordered_map + C++", "l01q::map::Map + L01Q Risk",
            "64B-aligned CRC32 open-addressed RiskMap::find + branchless L01Q pre-trade risk check vs. std::unordered_map.",
            kSrcPretradeRisk.view(),
            "auto it = umap.find(msg.sym_u64);\n"
            "if (it != umap.end()) {\n"
            "    uint64_t notional = msg.qty * msg.px_ticks;\n"
            "    ok += (notional <= it->second.max_notional && msg.qty <= it->second.pos_limit);\n"
            "}",
            l01q::audit(kPretradeRisk), true
        },
        {
            "spsc_ring_burst", "2-Core Pinned SPSC Ring Burst (32B)", "systems", "Systems",
            "M msgs/s", "std::mutex + std::deque", "l01q::Ring (single-item)",
            "Sustained 2-core burst: apples-to-apples single-item try_push/try_pop vs rigtorp::SPSCQueue, plus l01q::Ring bulk claim_batch/peek_batch throughput reported in notes.",
            "// Single-item apples-to-apples vs rigtorp::SPSCQueue:\n"
            "l01q::Ring<RingTickMsg, l01q::RingPreset::Balanced(4096, l01q::OverflowPolicy::SpinWait)> ring;\n"
            "// Plus zero-copy bulk span API (claim_batch/publish, peek_batch/consume):\n"
            "l01q::Ring<RingTickMsg, l01q::RingPreset::MaxThroughput(4096, l01q::OverflowPolicy::SpinWait)> bulk_ring;",
            "// Baseline: mutex-guarded std::deque\n"
            "std::lock_guard<std::mutex> lk(mtx);\n"
            "q.push_back(msg);",
            l01q::AuditReport{}, false
        },
        {
            "spsc_ping_pong", "2-Core SPSC 1-Way Ping-Pong (32B)", "systems", "Systems",
            "M hops/s", "std::mutex + std::deque", "l01q::Ring (UltraLowLatency)",
            "2-core pinned 1-way RTT latency test: shows why l01q::Ring's 1-cache-line inline_seq preset trades burst bandwidth for lower 1-way handoff latency vs head/tail queues.",
            "// 1-cache-line {seq, T} handoff (no separate head/tail cache-line bounce):\n"
            "l01q::Ring<RingTickMsg, l01q::RingPreset::UltraLowLatency(1024, l01q::OverflowPolicy::SpinWait)> r01, r10;",
            "// Known Std (when -DL0_BENCH_EXTERNAL=ON): rigtorp::SPSCQueue\n"
            "// Baseline: std::mutex + std::deque ping-pong across cores 0 <-> 1",
            l01q::AuditReport{}, false
        }
    };
    return kReg;
}

// Helper to measure a 3rd Known Standard baseline cleanly
template <typename FnStd>
inline void measure_standard(
    std::string_view label, int rounds, uint64_t ops_per_round,
    FnStd&& fn_std, BenchOutcome& out) noexcept {
    fn_std(); // warmup
    double ns = 0.0;
    for (int r = 0; r < rounds; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        fn_std();
        const auto t1 = std::chrono::steady_clock::now();
        ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
    }
    const double total_ops = static_cast<double>(rounds) * static_cast<double>(ops_per_round);
    out.has_std = true;
    out.std_label = std::string(label);
    out.std_ns = ns / total_ops;
    out.std_mops = (out.std_ns > 0.0) ? (1000.0 / out.std_ns) : 0.0;
    out.speedup_vs_std = (out.l01q_ns > 0.0) ? (out.std_ns / out.l01q_ns) : 1.0;
}

// =============================================================================
// Benchmark Execution Dispatcher
// =============================================================================
inline BenchOutcome run_benchmark(
    std::string_view id, double scale = 1.0, bool enable_pmu = false,
    const RooflineMetrics* roof = nullptr) {
    BenchOutcome out{};
    out.id = std::string(id);
    const double sc = std::clamp(scale, 0.1, 4.0);
    constexpr int kRounds = 8;

    // 1. isqrt_u64
    if (id == "isqrt_u64") {
        const std::size_t N = static_cast<std::size_t>(262144 * sc);
        std::vector<uint64_t> data(N);
        uint64_t rng = 0x123456789abcdef0ULL;
        for (auto& v : data) v = splitmix64(rng);

        uint64_t chk_b = 0, chk_l = 0;
        for (std::size_t i = 0; i < std::min<std::size_t>(N, 4096); ++i) {
            uint64_t rb = cpp_isqrt_newton(data[i]);
            uint64_t rl = kIsqrt(data[i]);
            if (rb != rl) { out.verified = false; out.accuracy_note = "mismatch!"; return out; }
            chk_b += rb; chk_l += rl;
        }
        out.verified = (chk_b == chk_l);
        out.accuracy_note = "exact u64 match";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (uint64_t v : data) acc += cpp_isqrt_newton(v);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (uint64_t v : data) acc += kIsqrt(v);
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 2. powmod_const
    if (id == "powmod_const") {
        const std::size_t N = static_cast<std::size_t>(65536 * sc);
        std::vector<uint64_t> bases(N), exps(N);
        uint64_t rng = 0xdeadbeefcafebabeULL;
        for (std::size_t i = 0; i < N; ++i) {
            bases[i] = splitmix64(rng) % 1000000007ULL;
            exps[i]  = splitmix64(rng) & ((1ULL << 30) - 1ULL);
        }
        volatile uint64_t vmod = 1000000007ULL;
        const uint64_t mod = vmod;

        out.verified = true;
        for (std::size_t i = 0; i < std::min<std::size_t>(N, 2048); ++i) {
            if (cpp_powmod_naive(bases[i], exps[i], mod) != kPowmod(bases[i], exps[i])) {
                out.verified = false; break;
            }
        }
        out.accuracy_note = out.verified ? "exact mod 10^9+7 match" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc ^= cpp_powmod_naive(bases[i], exps[i], mod);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc ^= kPowmod(bases[i], exps[i]);
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 3. mat4_vec4
    if (id == "mat4_vec4") {
        const int N = static_cast<int>(524288 * sc) & ~15;
        std::vector<float> x(N), y(N), z(N), w(N);
        std::vector<float> ox_b(N), oy_b(N), oz_b(N), ow_b(N);
        std::vector<float> ox_l(N), oy_l(N), oz_l(N), ow_l(N);
        uint64_t rng = 0xfeedface11223344ULL;
        for (int i = 0; i < N; ++i) {
            x[i] = static_cast<float>(static_cast<int64_t>(splitmix64(rng) & 0xFFFF) - 32768) * 1e-3f;
            y[i] = static_cast<float>(static_cast<int64_t>(splitmix64(rng) & 0xFFFF) - 32768) * 1e-3f;
            z[i] = static_cast<float>(static_cast<int64_t>(splitmix64(rng) & 0xFFFF) - 32768) * 1e-3f;
            w[i] = 1.0f;
        }
        cpp_mat4_vec4_scalar(N, x.data(), y.data(), z.data(), w.data(),
                             ox_b.data(), oy_b.data(), oz_b.data(), ow_b.data());
        l01q::run_soa<l01q::SimdF32>(kMat4Vec4, N,
            l01q::soa_fields(l01q::soa_in<"x">(x.data()), l01q::soa_in<"y">(y.data()),
                           l01q::soa_in<"z">(z.data()), l01q::soa_in<"w">(w.data())),
            l01q::soa_fields(l01q::soa_out<"ox">(ox_l.data()), l01q::soa_out<"oy">(oy_l.data()),
                           l01q::soa_out<"oz">(oz_l.data()), l01q::soa_out<"ow">(ow_l.data())));

        float max_err = 0.0f;
        for (int i = 0; i < std::min(N, 4096); ++i) {
            max_err = std::max(max_err, std::abs(ox_b[i] - ox_l[i]));
            max_err = std::max(max_err, std::abs(oy_b[i] - oy_l[i]));
            max_err = std::max(max_err, std::abs(oz_b[i] - oz_l[i]));
            max_err = std::max(max_err, std::abs(ow_b[i] - ow_l[i]));
        }
        out.verified = (max_err < 1e-4f);
        std::ostringstream ss;
        ss << "max abs err " << std::scientific << std::setprecision(1) << max_err;
        out.accuracy_note = ss.str();

        measure_interleaved(kRounds, static_cast<uint64_t>(N), enable_pmu,
            [&] {
                cpp_mat4_vec4_scalar(N, x.data(), y.data(), z.data(), w.data(),
                                     ox_b.data(), oy_b.data(), oz_b.data(), ow_b.data());
                l01q::do_not_optimize(ox_b[0]);
            },
            [&] {
                l01q::run_soa<l01q::SimdF32>(kMat4Vec4, N,
                    l01q::soa_fields(l01q::soa_in<"x">(x.data()), l01q::soa_in<"y">(y.data()),
                                   l01q::soa_in<"z">(z.data()), l01q::soa_in<"w">(w.data())),
                    l01q::soa_fields(l01q::soa_out<"ox">(ox_l.data()), l01q::soa_out<"oy">(oy_l.data()),
                                   l01q::soa_out<"oz">(oz_l.data()), l01q::soa_out<"ow">(ow_l.data())));
                l01q::do_not_optimize(ox_l[0]);
            }, out);

#if defined(L01Q_BENCH_HAS_GLM)
        {
            const glm::mat4 M(
                glm::vec4( 0.8660254f,  0.5000000f, -0.1250000f,  0.0500000f),
                glm::vec4(-0.5000000f,  0.8660254f,  0.2500000f, -0.0250000f),
                glm::vec4( 0.1250000f, -0.2500000f,  0.9600000f,  0.1000000f),
                glm::vec4( 1.5000000f, -0.7500000f,  0.2500000f,  1.0000000f)
            );
            std::vector<glm::vec4> vin(N), vout(N);
            for (int i = 0; i < N; ++i) vin[i] = glm::vec4(x[i], y[i], z[i], w[i]);
            measure_standard("GLM mat4*vec4 (AoS)", kRounds, static_cast<uint64_t>(N), [&] {
                for (int i = 0; i < N; ++i) vout[i] = M * vin[i];
                l01q::do_not_optimize(vout[0].x);
            }, out);
        }
#else
        measure_standard("C++ -ffast-math + omp simd", kRounds, static_cast<uint64_t>(N), [&] {
            fastmath_mat4_vec4(N, x.data(), y.data(), z.data(), w.data(),
                               ox_b.data(), oy_b.data(), oz_b.data(), ow_b.data());
            l01q::do_not_optimize(ox_b[0]);
        }, out);
#endif
        {
            const double gbs = out.l01q_mops * 32.0 / 1000.0; // 4 in + 4 out floats = 32B/vec
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gbs << " GB/s";
            if (roof && roof->stream_triad_gbs > 0.0) {
                rs << " (" << std::setprecision(0) << (gbs / roof->stream_triad_gbs * 100.0) << "% STREAM)";
            }
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 4. collatz_sweep
    if (id == "collatz_sweep") {
        const std::size_t N = static_cast<std::size_t>(65536 * sc);
        uint64_t sum_b = 0, sum_l = 0;
        for (std::size_t i = 1; i <= std::min<std::size_t>(N, 2048); ++i) {
            sum_b += cpp_collatz_branching(i);
            sum_l += l01q_collatz_steps(i);
        }
        out.verified = (sum_b == sum_l);
        out.accuracy_note = out.verified ? "exact step-count match" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 1; i <= N; ++i) acc += cpp_collatz_branching(i);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 1; i <= N; ++i) acc += l01q_collatz_steps(i);
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 5. binary_gcd
    if (id == "binary_gcd") {
        const std::size_t N = static_cast<std::size_t>(131072 * sc);
        std::vector<uint64_t> a(N), b(N);
        uint64_t rng = 0xabcdef0123456789ULL;
        for (std::size_t i = 0; i < N; ++i) {
            a[i] = (splitmix64(rng) & 0xFFFFFFFFULL) + 1ULL;
            b[i] = (splitmix64(rng) & 0xFFFFFFFFULL) + 1ULL;
        }
        out.verified = true;
        for (std::size_t i = 0; i < std::min<std::size_t>(N, 2048); ++i) {
            if (cpp_euclid_gcd(a[i], b[i]) != l01q_binary_gcd(a[i], b[i])) {
                out.verified = false; break;
            }
        }
        out.accuracy_note = out.verified ? "exact gcd match" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc += cpp_euclid_gcd(a[i], b[i]);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc += l01q_binary_gcd(a[i], b[i]);
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 6. sieve_3tier
    if (id == "sieve_3tier") {
        const uint32_t limit = static_cast<uint32_t>(1000000 * sc);
        const uint64_t c1 = sieve_tier1_naive(limit);
        const auto t2_0 = std::chrono::steady_clock::now();
        const uint64_t c2 = sieve_tier2_bitpacked(limit);
        const auto t2_1 = std::chrono::steady_clock::now();
        const uint64_t c3 = sieve_tier3_segmented_wheel(limit);

        out.verified = (c1 == c2 && c2 == c3);
        const double t2_ms = std::chrono::duration<double, std::milli>(t2_1 - t2_0).count();
        const double t2_mints = (t2_ms > 0.0) ? (static_cast<double>(limit) / (t2_ms * 1000.0)) : 0.0;
        std::ostringstream ss;
        ss << c3 << " primes (Tier2 bitpack: " << std::fixed << std::setprecision(1) << t2_mints << " M/s)";
        out.accuracy_note = ss.str();

        measure_interleaved(kRounds, limit, enable_pmu,
            [&] {
                uint64_t r = sieve_tier1_naive(limit);
                l01q::do_not_optimize(r);
            },
            [&] {
                uint64_t r = sieve_tier3_segmented_wheel(limit);
                l01q::do_not_optimize(r);
            }, out);

        measure_standard("Tier 2: Odds-Only Bitpack", kRounds, limit, [&] {
            uint64_t r = sieve_tier2_bitpacked(limit);
            l01q::do_not_optimize(r);
        }, out);

        // Dave's Garage Primes standard metric: passes per 5 seconds at N=1,000,000
        const double pass_ms = (out.l01q_ns * static_cast<double>(limit)) / 1e6;
        if (pass_ms > 0.0) {
            const double passes_5s = 5000.0 / pass_ms;
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(0) << passes_5s
               << " passes/5s (Dave's Garage @ N=" << limit << ")";
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 7. pascal_rodata
    if (id == "pascal_rodata") {
        const std::size_t N = static_cast<std::size_t>(65536 * sc);
        std::vector<uint32_t> ns(N), ks(N);
        uint64_t rng = 0x55aa55aa11223344ULL;
        for (std::size_t i = 0; i < N; ++i) {
            uint32_t n = static_cast<uint32_t>(splitmix64(rng) % 65);
            uint32_t k = static_cast<uint32_t>(splitmix64(rng) % (n + 1));
            ns[i] = n; ks[i] = k;
        }
        out.verified = true;
        for (std::size_t i = 0; i < std::min<std::size_t>(N, 1024); ++i) {
            if (cpp_binom_runtime(ns[i], ks[i]) != kPascalTable[ns[i]][ks[i]]) {
                out.verified = false; break;
            }
        }
        out.accuracy_note = out.verified ? "exact .rodata match (0B init)" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc ^= cpp_binom_runtime(ns[i], ks[i]);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc ^= kPascalTable[ns[i]][ks[i]];
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 8. fee_risk_u64
    if (id == "fee_risk_u64") {
        const std::size_t N = static_cast<std::size_t>(524288 * sc);
        std::vector<uint64_t> notional(N), vip(N), tier(N);
        uint64_t rng = 0x9988776655443322ULL;
        for (std::size_t i = 0; i < N; ++i) {
            notional[i] = (splitmix64(rng) % 50000000ULL) + 100ULL;
            vip[i] = splitmix64(rng) & 1ULL;
            tier[i] = splitmix64(rng) % 3ULL;
        }
        volatile uint64_t vdenom = 10000ULL;
        const uint64_t denom = vdenom;

        out.verified = true;
        for (std::size_t i = 0; i < std::min<std::size_t>(N, 4096); ++i) {
            if (cpp_fee_naive(notional[i], vip[i], tier[i], denom) != kFeeRisk(notional[i], vip[i], tier[i])) {
                out.verified = false; break;
            }
        }
        out.accuracy_note = out.verified ? "exact u64 match" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc += cpp_fee_naive(notional[i], vip[i], tier[i], denom);
                l01q::do_not_optimize(acc);
            },
            [&] {
                uint64_t acc = 0;
                for (std::size_t i = 0; i < N; ++i) acc += kFeeRisk(notional[i], vip[i], tier[i]);
                l01q::do_not_optimize(acc);
            }, out);
        return out;
    }

    // 9. black_scholes
    if (id == "black_scholes") {
        const int N = static_cast<int>(262144 * sc) & ~15;
        std::vector<float> s(N), k(N), r(N), v(N), t(N), out_b(N), out_l(N);
        uint64_t rng = 0x3141592653589793ULL;
        for (int i = 0; i < N; ++i) {
            auto uf = [&]() { return static_cast<float>(splitmix64(rng) & 0xFFFFFF) / 16777216.0f; };
            s[i] = 80.0f + 40.0f * uf();
            k[i] = 80.0f + 40.0f * uf();
            r[i] = 0.01f + 0.06f * uf();
            v[i] = 0.12f + 0.38f * uf();
            t[i] = 0.10f + 1.90f * uf();
        }
        cpp_black_scholes_scalar(N, s.data(), k.data(), r.data(), v.data(), t.data(), out_b.data());
        l01q::run_soa<l01q::SimdF32>(kBlackScholes, N,
            l01q::soa_fields(l01q::soa_in<"s">(s.data()), l01q::soa_in<"k">(k.data()),
                           l01q::soa_in<"r">(r.data()), l01q::soa_in<"v">(v.data()),
                           l01q::soa_in<"t">(t.data())),
            l01q::soa_fields(l01q::soa_out<"price">(out_l.data())));

        float max_rel = 0.0f;
        for (int i = 0; i < std::min(N, 4096); ++i) {
            float denom = std::max(1.0f, std::abs(out_b[i]));
            max_rel = std::max(max_rel, std::abs(out_b[i] - out_l[i]) / denom);
        }
        out.verified = (max_rel < 5e-4f);
        std::ostringstream ss;
        ss << "max rel err " << std::scientific << std::setprecision(1) << max_rel;
        out.accuracy_note = ss.str();

        measure_interleaved(kRounds, static_cast<uint64_t>(N), enable_pmu,
            [&] {
                cpp_black_scholes_scalar(N, s.data(), k.data(), r.data(), v.data(), t.data(), out_b.data());
                l01q::do_not_optimize(out_b[0]);
            },
            [&] {
                l01q::run_soa<l01q::SimdF32>(kBlackScholes, N,
                    l01q::soa_fields(l01q::soa_in<"s">(s.data()), l01q::soa_in<"k">(k.data()),
                                   l01q::soa_in<"r">(r.data()), l01q::soa_in<"v">(v.data()),
                                   l01q::soa_in<"t">(t.data())),
                    l01q::soa_fields(l01q::soa_out<"price">(out_l.data())));
                l01q::do_not_optimize(out_l[0]);
            }, out);

        measure_standard("C++ -ffast-math + libmvec", kRounds, static_cast<uint64_t>(N), [&] {
            fastmath_black_scholes(N, s.data(), k.data(), r.data(), v.data(), t.data(), out_b.data());
            l01q::do_not_optimize(out_b[0]);
        }, out);
        {
            const double gflops = out.l01q_mops * 45.0 / 1000.0;
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gflops << " GFLOP/s";
            if (roof && roof->peak_fma_gflops > 0.0) {
                rs << " (" << std::setprecision(0) << (gflops / roof->peak_fma_gflops * 100.0) << "% FMA peak)";
            }
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 10. lut2d_bicubic
    if (id == "lut2d_bicubic") {
        const int N = static_cast<int>(524288 * sc) & ~15;
        std::vector<float> u(N), v(N), out_b(N), out_l(N);
        uint64_t rng = 0x2718281828459045ULL;
        for (int i = 0; i < N; ++i) {
            u[i] = (static_cast<float>(splitmix64(rng) & 0xFFFF) / 32768.0f) - 1.0f;
            v[i] = (static_cast<float>(splitmix64(rng) & 0xFFFF) / 32768.0f) - 1.0f;
        }
        cpp_bicubic_scalar(N, u.data(), v.data(), out_b.data());
        l01q::run_soa<l01q::SimdF32>(kBicubic2D, N,
            l01q::soa_fields(l01q::soa_in<"u">(u.data()), l01q::soa_in<"v">(v.data())),
            l01q::soa_fields(l01q::soa_out<"vol">(out_l.data())));

        float max_err = 0.0f;
        for (int i = 0; i < std::min(N, 4096); ++i) max_err = std::max(max_err, std::abs(out_b[i] - out_l[i]));
        out.verified = (max_err < 1e-5f);
        std::ostringstream ss;
        ss << "max abs err " << std::scientific << std::setprecision(1) << max_err;
        out.accuracy_note = ss.str();

        measure_interleaved(kRounds, static_cast<uint64_t>(N), enable_pmu,
            [&] {
                cpp_bicubic_scalar(N, u.data(), v.data(), out_b.data());
                l01q::do_not_optimize(out_b[0]);
            },
            [&] {
                l01q::run_soa<l01q::SimdF32>(kBicubic2D, N,
                    l01q::soa_fields(l01q::soa_in<"u">(u.data()), l01q::soa_in<"v">(v.data())),
                    l01q::soa_fields(l01q::soa_out<"vol">(out_l.data())));
                l01q::do_not_optimize(out_l[0]);
            }, out);

        measure_standard("C++ -ffast-math + omp simd", kRounds, static_cast<uint64_t>(N), [&] {
            fastmath_bicubic(N, u.data(), v.data(), out_b.data());
            l01q::do_not_optimize(out_b[0]);
        }, out);
        {
            const double gbs = out.l01q_mops * 12.0 / 1000.0; // 2 in + 1 out float = 12B/eval
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gbs << " GB/s";
            if (roof && roof->stream_triad_gbs > 0.0) {
                rs << " (" << std::setprecision(0) << (gbs / roof->stream_triad_gbs * 100.0) << "% STREAM)";
            }
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 11. sdf_raymarch
    if (id == "sdf_raymarch") {
        const int N = static_cast<int>(131072 * sc) & ~15;
        std::vector<float> dx(N), dy(N), dz(N), out_b(N), out_l(N);
        uint64_t rng = 0x1111222233334444ULL;
        for (int i = 0; i < N; ++i) {
            float x = (static_cast<float>(splitmix64(rng) & 0xFFFF) / 32768.0f) - 1.0f;
            float y = (static_cast<float>(splitmix64(rng) & 0xFFFF) / 32768.0f) - 1.0f;
            float z = 1.5f;
            float inv = 1.0f / std::sqrt(x * x + y * y + z * z);
            dx[i] = x * inv; dy[i] = y * inv; dz[i] = z * inv;
        }
        cpp_sdf_raymarch_scalar(N, dx.data(), dy.data(), dz.data(), out_b.data());
        l01q::run_soa<l01q::SimdF32>(kSdfRaymarch, N,
            l01q::soa_fields(l01q::soa_in<"dx">(dx.data()), l01q::soa_in<"dy">(dy.data()), l01q::soa_in<"dz">(dz.data())),
            l01q::soa_fields(l01q::soa_out<"dist">(out_l.data())));

        float max_err = 0.0f;
        for (int i = 0; i < std::min(N, 4096); ++i) max_err = std::max(max_err, std::abs(out_b[i] - out_l[i]));
        out.verified = (max_err < 1e-2f);
        std::ostringstream ss;
        ss << "max abs err " << std::scientific << std::setprecision(1) << max_err;
        out.accuracy_note = ss.str();

        measure_interleaved(kRounds, static_cast<uint64_t>(N), enable_pmu,
            [&] {
                cpp_sdf_raymarch_scalar(N, dx.data(), dy.data(), dz.data(), out_b.data());
                l01q::do_not_optimize(out_b[0]);
            },
            [&] {
                l01q::run_soa<l01q::SimdF32>(kSdfRaymarch, N,
                    l01q::soa_fields(l01q::soa_in<"dx">(dx.data()), l01q::soa_in<"dy">(dy.data()), l01q::soa_in<"dz">(dz.data())),
                    l01q::soa_fields(l01q::soa_out<"dist">(out_l.data())));
                l01q::do_not_optimize(out_l[0]);
            }, out);

        measure_standard("C++ -ffast-math + libmvec", kRounds, static_cast<uint64_t>(N), [&] {
            fastmath_sdf_raymarch(N, dx.data(), dy.data(), dz.data(), out_b.data());
            l01q::do_not_optimize(out_b[0]);
        }, out);
        {
            const double gflops = out.l01q_mops * 336.0 / 1000.0;
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gflops << " GFLOP/s";
            if (roof && roof->peak_fma_gflops > 0.0) {
                rs << " (" << std::setprecision(0) << (gflops / roof->peak_fma_gflops * 100.0) << "% FMA peak)";
            }
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 12. audio_waveshaper
    if (id == "audio_waveshaper") {
        const int N = static_cast<int>(524288 * sc) & ~15;
        std::vector<float> in_s(N), out_b(N), out_l(N);
        for (int i = 0; i < N; ++i) {
            in_s[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.9f +
                      std::cos(static_cast<float>(i) * 0.007f) * 0.35f;
        }
        cpp_waveshaper_scalar(N, in_s.data(), out_b.data());
        l01q::run_soa<l01q::SimdF32>(kWaveshaper, N,
            l01q::soa_fields(l01q::soa_in<"sample">(in_s.data())),
            l01q::soa_fields(l01q::soa_out<"y">(out_l.data())));

        float max_err = 0.0f;
        for (int i = 0; i < std::min(N, 4096); ++i) max_err = std::max(max_err, std::abs(out_b[i] - out_l[i]));
        out.verified = (max_err < 1e-3f);

        measure_interleaved(kRounds, static_cast<uint64_t>(N), enable_pmu,
            [&] {
                cpp_waveshaper_scalar(N, in_s.data(), out_b.data());
                l01q::do_not_optimize(out_b[0]);
            },
            [&] {
                l01q::run_soa<l01q::SimdF32>(kWaveshaper, N,
                    l01q::soa_fields(l01q::soa_in<"sample">(in_s.data())),
                    l01q::soa_fields(l01q::soa_out<"y">(out_l.data())));
                l01q::do_not_optimize(out_l[0]);
            }, out);

        const double x_rt = (out.l01q_mops * 1e6) / 48000.0;
        std::ostringstream ss;
        ss << "max err " << std::scientific << std::setprecision(1) << max_err
           << " (" << std::fixed << std::setprecision(0) << x_rt << "x RT @ 48kHz)";
        out.accuracy_note = ss.str();

        measure_standard("C++ -ffast-math + libmvec", kRounds, static_cast<uint64_t>(N), [&] {
            fastmath_waveshaper(N, in_s.data(), out_b.data());
            l01q::do_not_optimize(out_b[0]);
        }, out);
        {
            const double gflops = out.l01q_mops * 24.0 / 1000.0;
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gflops << " GFLOP/s";
            if (roof && roof->peak_fma_gflops > 0.0) {
                rs << " (" << std::setprecision(0) << (gflops / roof->peak_fma_gflops * 100.0) << "% FMA peak)";
            }
            out.roofline_note = rs.str();
        }
        return out;
    }

    // 13. wire_risk_map
    if (id == "wire_risk_map") {
        const std::size_t N = static_cast<std::size_t>(262144 * sc);
        static constexpr std::array<l01q::map::FixedBytes<8>, 16> kSyms = {
            "AAPL    ", "MSFT    ", "NVDA    ", "AMZN    ",
            "GOOG    ", "META    ", "TSLA    ", "AMD     ",
            "INTC    ", "JPM     ", "GS      ", "SPY     ",
            "QQQ     ", "IWM     ", "ESZ6    ", "NQZ6    "
        };
        l01q::map::Map<l01q::map::FixedBytes<8>, RiskLimitRec, 64> l01q_map;
        std::unordered_map<uint64_t, RiskLimitRec> std_map;
        std_map.reserve(64);
        for (std::size_t i = 0; i < kSyms.size(); ++i) {
            RiskLimitRec rec{50000000ULL + i * 10000000ULL, 5000ULL + i * 500ULL};
            l01q_map.insert(kSyms[i], rec);
            uint64_t key_u64 = 0;
            std::memcpy(&key_u64, kSyms[i].bytes.data(), 8);
            std_map.emplace(key_u64, rec);
        }

        std::vector<WireOrderMsg> msgs(N);
        uint64_t rng = 0x7766554433221100ULL;
        for (std::size_t i = 0; i < N; ++i) {
            msgs[i].sym = kSyms[splitmix64(rng) & 15ULL];
            msgs[i].qty = (splitmix64(rng) % 10000ULL) + 1ULL;
            msgs[i].px_ticks = (splitmix64(rng) % 20000ULL) + 100ULL;
        }

        auto run_std = [&]() -> uint64_t {
            uint64_t passed = 0;
            for (const auto& m : msgs) {
                uint64_t key_u64 = 0;
                std::memcpy(&key_u64, m.sym.bytes.data(), 8);
                auto it = std_map.find(key_u64);
                if (it != std_map.end()) {
                    const uint64_t notional = m.qty * m.px_ticks;
                    if (notional <= it->second.max_notional && m.qty <= it->second.pos_limit) {
                        ++passed;
                    }
                }
            }
            return passed;
        };
        auto run_l01q = [&]() -> uint64_t {
            uint64_t passed = 0;
            for (const auto& m : msgs) {
                auto [ok, rec] = l01q_map.find(m.sym);
                passed += ok & kPretradeRisk(m.qty, m.px_ticks, rec.max_notional, rec.pos_limit);
            }
            return passed;
        };

        const uint64_t p_std = run_std();
        const uint64_t p_l01q  = run_l01q();
        out.verified = (p_std == p_l01q);
        out.accuracy_note = out.verified ? "exact pass-count match" : "mismatch!";

        measure_interleaved(kRounds, N, enable_pmu,
            [&] { uint64_t r = run_std(); l01q::do_not_optimize(r); },
            [&] { uint64_t r = run_l01q();  l01q::do_not_optimize(r); }, out);

#if defined(L01Q_BENCH_HAS_ANKERL)
        {
            ankerl::unordered_dense::map<uint64_t, RiskLimitRec> dense_map;
            dense_map.reserve(64);
            for (std::size_t i = 0; i < kSyms.size(); ++i) {
                RiskLimitRec rec{50000000ULL + i * 10000000ULL, 5000ULL + i * 500ULL};
                uint64_t key_u64 = 0;
                std::memcpy(&key_u64, kSyms[i].bytes.data(), 8);
                dense_map.emplace(key_u64, rec);
            }
            measure_standard("ankerl::unordered_dense", kRounds, N, [&] {
                uint64_t passed = 0;
                for (const auto& m : msgs) {
                    uint64_t key_u64 = 0;
                    std::memcpy(&key_u64, m.sym.bytes.data(), 8);
                    auto it = dense_map.find(key_u64);
                    if (it != dense_map.end()) {
                        const uint64_t notional = m.qty * m.px_ticks;
                        if (notional <= it->second.max_notional && m.qty <= it->second.pos_limit) {
                            ++passed;
                        }
                    }
                }
                l01q::do_not_optimize(passed);
            }, out);
        }
#endif
        return out;
    }

    // 14. spsc_ring_burst (Native multi-core only)
    if (id == "spsc_ring_burst") {
#if !defined(__EMSCRIPTEN__)
        const uint64_t N = static_cast<uint64_t>(2000000 * sc);
        auto run_mutex_deque = [&]() -> uint64_t {
            std::mutex mtx;
            std::deque<RingTickMsg> q;
            uint64_t rx_sum = 0;
            std::thread cons([&] {
                l01q::thread::pin_current_thread(1);
                uint64_t got = 0;
                while (got < N) {
                    RingTickMsg m{};
                    bool has = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (!q.empty()) { m = q.front(); q.pop_front(); has = true; }
                    }
                    if (has) { rx_sum += m.seq; ++got; }
                }
            });
            std::thread prod([&] {
                l01q::thread::pin_current_thread(0);
                for (uint64_t i = 0; i < N; ++i) {
                    std::lock_guard<std::mutex> lk(mtx);
                    q.push_back(RingTickMsg{i, i * 3, 1000 + (i & 63), 100});
                }
            });
            prod.join();
            cons.join();
            return rx_sum;
        };

        auto run_l0_ring_default = [&]() -> uint64_t {
            using RingT = l01q::Ring<RingTickMsg, l01q::RingConfig{
                .capacity = 4096,
                .pad_bytes = 128,
                .overflow = l01q::OverflowPolicy::SpinWait
            }>;
            auto ring = std::make_unique<RingT>();
            uint64_t rx_sum = 0;
            std::thread cons([&] {
                l01q::thread::pin_current_thread(1);
                RingTickMsg m{};
                for (uint64_t i = 0; i < N; ++i) {
                    while (!ring->try_pop(m)) l01q::cpu_pause();
                    rx_sum += m.seq;
                }
            });
            std::thread prod([&] {
                l01q::thread::pin_current_thread(0);
                for (uint64_t i = 0; i < N; ++i) {
                    ring->try_push(RingTickMsg{i, i * 3, 1000 + (i & 63), 100});
                }
            });
            prod.join();
            cons.join();
            return rx_sum;
        };

        // Zero-copy bulk span API (claim_batch/publish + peek_batch/consume)
        auto run_l0_ring_bulk = [&]() -> uint64_t {
            using RingT = l01q::Ring<RingTickMsg, l01q::RingPreset::MaxThroughput(4096, l01q::OverflowPolicy::SpinWait)>;
            auto ring = std::make_unique<RingT>();
            uint64_t rx_sum = 0;
            std::thread cons([&] {
                l01q::thread::pin_current_thread(1);
                uint64_t got = 0;
                while (got < N) {
                    auto sp = ring->peek_batch(64);
                    if (sp.empty()) { l01q::cpu_pause(); continue; }
                    for (const auto& m : sp) rx_sum += m.seq;
                    got += sp.size();
                    ring->consume(sp.size());
                }
            });
            std::thread prod([&] {
                l01q::thread::pin_current_thread(0);
                uint64_t sent = 0;
                while (sent < N) {
                    const std::size_t want = static_cast<std::size_t>(std::min<uint64_t>(64, N - sent));
                    auto sp = ring->claim_batch(want);
                    if (sp.empty()) { l01q::cpu_pause(); continue; }
                    for (std::size_t k = 0; k < sp.size(); ++k) {
                        const uint64_t id_seq = sent + k;
                        sp[k] = RingTickMsg{id_seq, id_seq * 3, 1000 + (id_seq & 63), 100};
                    }
                    sent += sp.size();
                    ring->publish(sp.size());
                }
            });
            prod.join();
            cons.join();
            return rx_sum;
        };

        const uint64_t expected = (N * (N - 1)) / 2;
        const auto tb0 = std::chrono::steady_clock::now();
        const uint64_t sb = run_mutex_deque();
        const auto tb1 = std::chrono::steady_clock::now();
        const auto td0 = std::chrono::steady_clock::now();
        const uint64_t sd = run_l0_ring_default();
        const auto td1 = std::chrono::steady_clock::now();
        const auto tl0 = std::chrono::steady_clock::now();
        const uint64_t sl = run_l0_ring_bulk();
        const auto tl1 = std::chrono::steady_clock::now();

        out.verified = (sb == expected && sd == expected && sl == expected);
        const double b_ns = std::chrono::duration<double, std::nano>(tb1 - tb0).count() / static_cast<double>(N);
        const double d_ns = std::chrono::duration<double, std::nano>(td1 - td0).count() / static_cast<double>(N);
        const double bulk_ns = std::chrono::duration<double, std::nano>(tl1 - tl0).count() / static_cast<double>(N);
        const double bulk_mops = 1000.0 / bulk_ns;
        // Report honest single-item l01q::Ring as primary (apples-to-apples with rigtorp::SPSCQueue),
        // and include zero-copy bulk span throughput in accuracy_note.
        out.baseline_ns = b_ns;
        out.l01q_ns = d_ns;
        out.baseline_mops = 1000.0 / b_ns;
        out.l01q_mops = 1000.0 / d_ns;
        out.speedup = b_ns / d_ns;
        out.total_ops = N;
        out.ran = true;
        std::ostringstream ss;
        const double gbs = out.l01q_mops * 32.0 / 1000.0;
        ss << "exact checksum (" << std::fixed << std::setprecision(1) << gbs
           << " GB/s; bulk claim/peek: " << bulk_mops << " M/s)";
        out.accuracy_note = ss.str();

#if defined(L01Q_BENCH_HAS_RIGTORP)
        {
            auto run_rigtorp = [&]() -> uint64_t {
                rigtorp::SPSCQueue<RingTickMsg> q(4096);
                uint64_t rx_sum = 0;
                std::thread cons([&] {
                    l01q::thread::pin_current_thread(1);
                    for (uint64_t i = 0; i < N; ++i) {
                        while (!q.front()) l01q::cpu_pause();
                        rx_sum += q.front()->seq;
                        q.pop();
                    }
                });
                std::thread prod([&] {
                    l01q::thread::pin_current_thread(0);
                    for (uint64_t i = 0; i < N; ++i) {
                        q.emplace(RingTickMsg{i, i * 3, 1000 + (i & 63), 100});
                    }
                });
                prod.join();
                cons.join();
                return rx_sum;
            };
            const auto tr0 = std::chrono::steady_clock::now();
            const uint64_t sr = run_rigtorp();
            const auto tr1 = std::chrono::steady_clock::now();
            out.verified = out.verified && (sr == expected);
            out.has_std = true;
            out.std_label = "rigtorp::SPSCQueue";
            out.std_ns = std::chrono::duration<double, std::nano>(tr1 - tr0).count() / static_cast<double>(N);
            out.std_mops = 1000.0 / out.std_ns;
            out.speedup_vs_std = out.std_ns / out.l01q_ns;
        }
#endif
        if (roof && roof->stream_triad_gbs > 0.0) {
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << gbs << " GB/s ("
               << std::setprecision(0) << (gbs / roof->stream_triad_gbs * 100.0) << "% STREAM)";
            out.roofline_note = rs.str();
        }
#else
        out.ran = false;
        out.verified = true;
        out.accuracy_note = "Native multi-core only (see AVX2 reference)";
#endif
        return out;
    }

    // 15. spsc_ping_pong (2-Core SPSC 1-Way Latency / Ping-Pong RTT, Native Multi-Core Only)
    if (id == "spsc_ping_pong") {
#if !defined(__EMSCRIPTEN__)
        const uint64_t kRTTs = static_cast<uint64_t>(100000 * sc);
        const uint64_t kHops = kRTTs * 2ULL; // 2 one-way hops per RTT

        auto run_mutex_pp = [&]() -> uint64_t {
            std::mutex m01, m10;
            std::deque<RingTickMsg> q01, q10;
            uint64_t sum = 0;
            std::thread t1([&] {
                l01q::thread::pin_current_thread(1);
                for (uint64_t i = 0; i < kRTTs; ++i) {
                    RingTickMsg msg{};
                    while (true) {
                        std::lock_guard<std::mutex> lk(m01);
                        if (!q01.empty()) { msg = q01.front(); q01.pop_front(); break; }
                    }
                    msg.seq += 1;
                    {
                        std::lock_guard<std::mutex> lk(m10);
                        q10.push_back(msg);
                    }
                }
            });
            std::thread t0([&] {
                l01q::thread::pin_current_thread(0);
                for (uint64_t i = 0; i < kRTTs; ++i) {
                    {
                        std::lock_guard<std::mutex> lk(m01);
                        q01.push_back(RingTickMsg{i, 0, 0, 0});
                    }
                    RingTickMsg reply{};
                    while (true) {
                        std::lock_guard<std::mutex> lk(m10);
                        if (!q10.empty()) { reply = q10.front(); q10.pop_front(); break; }
                    }
                    sum += reply.seq;
                }
            });
            t0.join();
            t1.join();
            return sum;
        };

        auto run_l0_pp = [&]() -> uint64_t {
            using RingT = l01q::Ring<RingTickMsg, l01q::RingPreset::UltraLowLatency(1024, l01q::OverflowPolicy::SpinWait)>;
            auto r01 = std::make_unique<RingT>();
            auto r10 = std::make_unique<RingT>();
            uint64_t sum = 0;
            std::thread t1([&] {
                l01q::thread::pin_current_thread(1);
                RingTickMsg msg{};
                for (uint64_t i = 0; i < kRTTs; ++i) {
                    while (!r01->try_pop(msg)) l01q::cpu_pause();
                    msg.seq += 1;
                    r10->try_push(msg);
                }
            });
            std::thread t0([&] {
                l01q::thread::pin_current_thread(0);
                RingTickMsg reply{};
                for (uint64_t i = 0; i < kRTTs; ++i) {
                    r01->try_push(RingTickMsg{i, 0, 0, 0});
                    while (!r10->try_pop(reply)) l01q::cpu_pause();
                    sum += reply.seq;
                }
            });
            t0.join();
            t1.join();
            return sum;
        };

        const uint64_t expected = (kRTTs * (kRTTs + 1)) / 2;
        const auto tb0 = std::chrono::steady_clock::now();
        const uint64_t sb = run_mutex_pp();
        const auto tb1 = std::chrono::steady_clock::now();
        const auto tl0 = std::chrono::steady_clock::now();
        const uint64_t sl = run_l0_pp();
        const auto tl1 = std::chrono::steady_clock::now();

        out.verified = (sb == expected && sl == expected);
        const double b_ns = std::chrono::duration<double, std::nano>(tb1 - tb0).count() / static_cast<double>(kHops);
        const double l_ns = std::chrono::duration<double, std::nano>(tl1 - tl0).count() / static_cast<double>(kHops);
        out.baseline_ns = b_ns;
        out.l01q_ns = l_ns;
        out.baseline_mops = 1000.0 / b_ns;
        out.l01q_mops = 1000.0 / l_ns;
        out.speedup = b_ns / l_ns;
        out.total_ops = kHops;
        out.ran = true;

        std::ostringstream ss;
        ss << "exact RTT sum (" << std::fixed << std::setprecision(1) << l_ns << " ns 1-way)";
        out.accuracy_note = ss.str();

#if defined(L01Q_BENCH_HAS_RIGTORP)
        {
            auto run_rigtorp_pp = [&]() -> uint64_t {
                rigtorp::SPSCQueue<RingTickMsg> q01(1024), q10(1024);
                uint64_t sum = 0;
                std::thread t1([&] {
                    l01q::thread::pin_current_thread(1);
                    for (uint64_t i = 0; i < kRTTs; ++i) {
                        while (!q01.front()) l01q::cpu_pause();
                        RingTickMsg msg = *q01.front();
                        q01.pop();
                        msg.seq += 1;
                        q10.emplace(msg);
                    }
                });
                std::thread t0([&] {
                    l01q::thread::pin_current_thread(0);
                    for (uint64_t i = 0; i < kRTTs; ++i) {
                        q01.emplace(RingTickMsg{i, 0, 0, 0});
                        while (!q10.front()) l01q::cpu_pause();
                        sum += q10.front()->seq;
                        q10.pop();
                    }
                });
                t0.join();
                t1.join();
                return sum;
            };
            const auto tr0 = std::chrono::steady_clock::now();
            const uint64_t sr = run_rigtorp_pp();
            const auto tr1 = std::chrono::steady_clock::now();
            out.verified = out.verified && (sr == expected);
            out.has_std = true;
            out.std_label = "rigtorp::SPSCQueue";
            out.std_ns = std::chrono::duration<double, std::nano>(tr1 - tr0).count() / static_cast<double>(kHops);
            out.std_mops = 1000.0 / out.std_ns;
            out.speedup_vs_std = out.std_ns / out.l01q_ns;
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << "1-way: L01Q " << l_ns << " ns vs rigtorp " << out.std_ns << " ns";
            out.roofline_note = rs.str();
        }
#else
        {
            std::ostringstream rs;
            rs << std::fixed << std::setprecision(1) << "1-way handoff: " << l_ns << " ns";
            out.roofline_note = rs.str();
        }
#endif
#else
        out.ran = false;
        out.verified = true;
        out.accuracy_note = "Native multi-core only (see AVX2 reference)";
#endif
        return out;
    }

    return out;
}

} // namespace l01qbench
