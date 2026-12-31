#include <l01q/l01q.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string_view>
#include <thread>

#define L01Q_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "L01Q_CHECK failed at line " << __LINE__ << ": " #cond "\n"; \
            std::abort();                                                           \
        }                                                                           \
    } while (false)

// -----------------------------------------------------------------------------
// 1. Consteval-compiled L01Q programs
// -----------------------------------------------------------------------------

// Example A: Branchless order fee + tiering with magic-number division & clamp
constexpr auto fee_calc = l01q::compile<R"(
    fn calc_fee(notional: u64, is_vip: u64) -> u64 {
        // Branchless tier selection: VIP = 7 bps, standard = 25 bps
        let bps = if is_vip != 0 { 7 } else { 25 };
        // Magic-number division by 10_000 (no hardware div!)
        let raw_fee = (notional * bps) / 10_000;
        let rem = (notional * bps) % 10_000;
        // Round up branchlessly if remainder >= 5000
        let rounded = raw_fee + if rem >= 5_000 { 1 } else { 0 };
        return clamp(rounded, 1, 50_000);
    }
)">();

// Example B: Bounded unroll-for straight-line mixer (zero loops, zero branches)
constexpr auto mix4 = l01q::compile<R"(
    fn mix4(seed: u64) -> u64 {
        let mut h = seed ^ 0x9e3779b97f4a7c15;
        unroll for i in 0..4 {
            let k = i + 3;
            h = (h ^ (h >> 13)) * (0xbf58476d1ce4e5b9 + k);
            h = h + (h / (k * 2 + 1));
        }
        return h ^ (h >> 31);
    }
)">();

// Compile-time static audits on compiled L01Q kernels
static_assert(l01q::audit(fee_calc).branches == 0, "fee_calc must be 100% branchless");
static_assert(l01q::audit(fee_calc).idivs == 0, "fee_calc must emit zero hardware divisions");
static_assert(l01q::audit(fee_calc).magic_divs == 2, "fee_calc must lower both / and % to magic div");
static_assert(l01q::audit(mix4).branches == 0, "mix4 must be 100% branchless");
static_assert(l01q::audit(mix4).unrolled_iters == 4, "mix4 must unroll all 4 iterations");

// FixedString `+` composition for reusable L01Q libraries
constexpr l01q::FixedString kComposedHeader = "fn add_div3(a: u64, b: u64) -> u64 { ";
constexpr l01q::FixedString kComposedBody   = "let s = a + b; return s / 3; }";
constexpr auto composed_prog = l01q::compile<kComposedHeader + kComposedBody>();
static_assert(l01q::audit(composed_prog).branches == 0);
static_assert(composed_prog(10, 20) == 10);

// Example Host Object with zero-overhead l01q_fields() binding hook
struct YieldCurve {
    static constexpr std::size_t MAX_PILLARS = 64;
    alignas(64) std::array<double, MAX_PILLARS> times{};
    alignas(64) std::array<double, MAX_PILLARS> log_dfs{};
    alignas(64) std::array<double, MAX_PILLARS> slopes{};
    uint64_t n = 0;

    void build(std::span<const double> pillar_t, std::span<const double> dfs) {
        n = pillar_t.size();
        for (std::size_t i = 0; i < n; ++i) {
            times[i]   = pillar_t[i];
            log_dfs[i] = std::log(dfs[i]);
        }
        for (std::size_t i = 0; i + 1 < n; ++i) {
            slopes[i] = (log_dfs[i + 1] - log_dfs[i]) / (times[i + 1] - times[i]);
        }
        if (n > 0) slopes[n - 1] = 0.0;
    }

    [[gnu::always_inline]] auto l01q_fields() const noexcept {
        return std::tuple{times.data(), log_dfs.data(), slopes.data(), n};
    }
};

// Exported noinline wrapper so we can inspect the exact straight-line x86-64 asm
extern "C" [[gnu::noinline]] uint64_t l01q_exported_calc_fee(uint64_t notional, uint64_t is_vip) noexcept {
    return fee_calc(notional, is_vip);
}

// Exported auto-SIMD batch wrapper to inspect emitted AVX2/AVX-512 instructions
extern "C" [[gnu::noinline]] void l01q_exported_mix4_batch(
    uint64_t* out, const uint64_t* in, std::size_t n) noexcept {
    mix4.run_batch(std::span<uint64_t>(out, n), std::span<const uint64_t>(in, n));
}

// Exported Quant next_norm wrapper to verify zero-libm vectorized FMA codegen
extern "C" [[gnu::noinline]] l01q::quant::SimdVec<> l01q_exported_next_norm(l01q::quant::simd_rng<>& rng) noexcept {
    return rng.next_norm();
}

// Reference C++ version with runtime divisor & explicit branches (for benchmarking)
[[gnu::noinline]] uint64_t naive_calc_fee(uint64_t notional, uint64_t is_vip, volatile uint64_t* denom_ptr) noexcept {
    uint64_t bps = 0;
    if (is_vip != 0) {
        bps = 7;
    } else {
        bps = 25;
    }
    const uint64_t denom = *denom_ptr;
    const uint64_t prod = notional * bps;
    const uint64_t raw_fee = prod / denom;
    const uint64_t rem = prod % denom;
    uint64_t rounded = raw_fee;
    if (rem >= denom / 2) {
        rounded += 1;
    }
    if (rounded < 1) return 1;
    if (rounded > 50'000) return 50'000;
    return rounded;
}

// -----------------------------------------------------------------------------
// 2. Auto-packed struct example
// -----------------------------------------------------------------------------
using MarketTick = l01q::PackedStruct<
    l01q::Field<"flags",     uint8_t>,
    l01q::Field<"price",     uint64_t>,
    l01q::Field<"venue",     uint8_t>,
    l01q::Field<"qty",       uint32_t>,
    l01q::Field<"side",      uint8_t>,
    l01q::Field<"seq_lo",    uint8_t>
>;

static_assert(MarketTick::naive_size == 32, "Naive declaration order would pad to 32 bytes");
static_assert(MarketTick::packed_size == 16, "Auto-packed struct shrinks to 16 bytes");
static_assert(MarketTick::bytes_saved == 16, "Auto-packing saves 16 bytes (50%)");

// -----------------------------------------------------------------------------
// 3. Verification tests
// -----------------------------------------------------------------------------
template <uint64_t D>
void check_magic64() {
    constexpr auto m = l01q::MagicDiv64::make(D);
    constexpr std::array<uint64_t, 12> cases = {
        0ULL, 1ULL, 2ULL, D - 1ULL, D, D + 1ULL,
        123456789ULL, 0x123456789abcdef0ULL,
        (1ULL << 63) - 1ULL, (1ULL << 63),
        std::numeric_limits<uint64_t>::max() - 1ULL,
        std::numeric_limits<uint64_t>::max()
    };
    for (uint64_t n : cases) {
        L01Q_CHECK(m.div(n) == n / D);
        L01Q_CHECK(m.mod(n) == n % D);
    }
}

template <uint32_t D>
void check_magic32() {
    constexpr auto m = l01q::MagicDiv32::make(D);
    constexpr std::array<uint32_t, 10> cases = {
        0U, 1U, 2U, D - 1U, D, D + 1U,
        987654321U, 0x80000000U,
        std::numeric_limits<uint32_t>::max() - 1U,
        std::numeric_limits<uint32_t>::max()
    };
    for (uint32_t n : cases) {
        L01Q_CHECK(m.div(n) == n / D);
        L01Q_CHECK(m.mod(n) == n % D);
    }
}

void run_tests() {
    // Magic division (u32 & u64 across edge cases: pow2, primes, add-indicator cases, max)
    check_magic32<1>();
    check_magic32<2>();
    check_magic32<3>();
    check_magic32<7>();
    check_magic32<10>();
    check_magic32<641>();
    check_magic32<10'000>();
    check_magic32<0xFFFFFFFFU>();

    check_magic64<1>();
    check_magic64<2>();
    check_magic64<3>();
    check_magic64<7>();
    check_magic64<10>();
    check_magic64<13>();
    check_magic64<641>();
    check_magic64<10'000>();
    check_magic64<1'000'000'007ULL>();
    check_magic64<0xFFFFFFFFFFFFFFFFULL>();

    // Branchless ops
    L01Q_CHECK(l01q::select(true, 42, 99) == 42);
    L01Q_CHECK(l01q::select(false, 42, 99) == 99);
    L01Q_CHECK(l01q::clamp_bl(150, 10, 100) == 100);
    L01Q_CHECK(l01q::clamp_bl(5, 10, 100) == 10);
    L01Q_CHECK(l01q::abs_bl(-123456) == 123456);
    L01Q_CHECK(l01q::abs_bl(123456) == 123456);

    // Consteval L01Q program execution (can even be evaluated in static_assert!)
    static_assert(fee_calc(1'000'000, 0) == 2500);
    static_assert(fee_calc(1'000'000, 1) == 700);
    static_assert(fee_calc(10, 1) == 1); // clamped to min 1
    static_assert(fee_calc(1'000'000'000, 0) == 50'000); // clamped to max 50_000
    L01Q_CHECK(fee_calc(200'000, 0) == 500);
    L01Q_CHECK(fee_calc(200'000, 1) == 140);
    L01Q_CHECK(mix4(42) != 0);

    // Auto-packed struct access
    MarketTick tick{};
    tick.set<"price">(104'250);
    tick.set<"qty">(500);
    tick.set<"flags">(0x03);
    tick.set<"venue">(7);
    tick.set<"side">(1);
    tick.set<"seq_lo">(99);
    L01Q_CHECK(tick.get<"price">() == 104'250);
    L01Q_CHECK(tick.get<"qty">() == 500);
    L01Q_CHECK(tick.get<"flags">() == 0x03);
    L01Q_CHECK(tick.get<"venue">() == 7);
    L01Q_CHECK(tick.get<"side">() == 1);
    L01Q_CHECK(tick.get<"seq_lo">() == 99);

    // Lock-free cache-padded SPSC Ring (multi-threaded correctness)
    static l01q::Ring<MarketTick, 1024> ring;
    constexpr uint64_t kCount = 200'000;

    std::thread producer([&] {
        for (uint64_t i = 0; i < kCount; ++i) {
            MarketTick t{};
            t.set<"price">(100'000 + i);
            t.set<"qty">(static_cast<uint32_t>(i & 0xFFFF));
            t.set<"side">(static_cast<uint8_t>(i & 1));
            while (!ring.try_push(t)) {
                // spin
            }
        }
    });

    uint64_t checksum = 0;
    std::thread consumer([&] {
        MarketTick out{};
        for (uint64_t i = 0; i < kCount; ++i) {
            while (!ring.try_pop(out)) {
                // spin
            }
            L01Q_CHECK(out.get<"price">() == 100'000 + i);
            L01Q_CHECK(out.get<"qty">() == static_cast<uint32_t>(i & 0xFFFF));
            checksum += out.get<"price">();
        }
    });

    producer.join();
    consumer.join();
    L01Q_CHECK(checksum == kCount * 100'000 + (kCount * (kCount - 1)) / 2);

    std::cout << "[OK] All core L01Q tests passed (magic div, branchless, consteval IR, packed struct, SPSC ring)\n";
}

void run_module_tests() {
    // 1. l01q::LockFree (spsc_tx/rx staged + static commit check, seqlock)
    {
        l01q::lockfree::SpscChannel<uint64_t, 64> ch;
        l01q::lockfree::spsc_tx tx(ch);
        l01q::lockfree::spsc_rx rx(ch);

        l01q::lockfree::run_checked_kernel([](auto& t) {
            L01Q_CHECK(t.stage(100));
            L01Q_CHECK(!t.stage_if(false, 999));
            L01Q_CHECK(t.stage_if(true, 200));
            return t.commit();
        }, tx);

        uint64_t sum = 0;
        l01q::lockfree::run_checked_kernel([&](auto& r) {
            auto [ok1, v1] = r.try_pop();
            auto [ok2, v2] = r.try_pop();
            auto [ok3, v3] = r.try_pop();
            L01Q_CHECK(ok1 && v1 == 100);
            L01Q_CHECK(ok2 && v2 == 200);
            L01Q_CHECK(!ok3 && v3 == 0);
            sum = v1 + v2;
            return r.commit();
        }, rx);
        L01Q_CHECK(sum == 300);

        l01q::lockfree::SeqLock<MarketTick> sq;
        l01q::lockfree::seqlock_tx sq_tx(sq);
        l01q::lockfree::seqlock_rx sq_rx(sq);
        MarketTick t{};
        t.set<"price">(55'555);
        t.set<"qty">(123);
        sq_tx.write(t);
        const MarketTick got = sq_rx.read();
        L01Q_CHECK(got.get<"price">() == 55'555);
        L01Q_CHECK(got.get<"qty">() == 123);
    }

    // 2. l01q::Map (Fibonacci int hash + hardware CRC32 fixed bytes + zero-page miss safety)
    {
        struct SymRec { uint64_t lot_size; uint32_t tick_bps; };
        l01q::map::Map<uint64_t, SymRec, 128> id_map;
        L01Q_CHECK(id_map.insert(42, {100, 5}));
        auto [ok_hit, r_hit] = id_map.find(42);
        L01Q_CHECK(ok_hit && r_hit.lot_size == 100 && r_hit.tick_bps == 5);
        auto [ok_miss, r_miss] = id_map.find(9999);
        L01Q_CHECK(!ok_miss && r_miss.lot_size == 0 && r_miss.tick_bps == 0); // zero page, never traps!

        l01q::map::Map<l01q::map::FixedBytes<4>, SymRec, 64> sym_map;
        L01Q_CHECK(sym_map.insert(l01q::map::FixedBytes<4>("AAPL"), {1, 10}));
        auto [ok_s, r_s] = sym_map.find(l01q::map::FixedBytes<4>("AAPL"));
        L01Q_CHECK(ok_s && r_s.tick_bps == 10);
        auto [ok_sm, r_sm] = sym_map.find(l01q::map::FixedBytes<4>("MSFT"));
        L01Q_CHECK(!ok_sm && r_sm.tick_bps == 0);
    }

    // 3. l01q::Bits (compile-time width overflow check + BMI bextr / masked write)
    {
        using OrderHeader = l01q::bits::BitField<
            uint32_t,
            l01q::bits::BitSpec<"msg_type", 6>,
            l01q::bits::BitSpec<"side",     2>,
            l01q::bits::BitSpec<"venue",    8>,
            l01q::bits::BitSpec<"seq",     16>
        >;
        static_assert(OrderHeader::used_bits == 32);
        OrderHeader hdr{};
        hdr.set<"msg_type">(17);
        hdr.set<"side">(2);
        hdr.set<"venue">(201);
        hdr.set<"seq">(45678);
        L01Q_CHECK(hdr.get<"msg_type">() == 17);
        L01Q_CHECK(hdr.get<"side">() == 2);
        L01Q_CHECK(hdr.get<"venue">() == 201);
        L01Q_CHECK(hdr.get<"seq">() == 45678);
    }

    // 4. l01q::Quant (jumped xoshiro256++ SIMD RNG + Estrin FMA fast_exp/fast_log/fast_sqrt)
    {
        for (double x : {-3.5, -1.0, 0.0, 0.5, 2.75, 10.0}) {
            const double err = std::abs(l01q::quant::fast_exp(x) - std::exp(x)) / std::exp(x);
            L01Q_CHECK(err < 1e-8);
        }
        for (double x : {0.01, 0.5, 1.0, 2.5, 100.0, 1e6}) {
            const double err = std::abs(l01q::quant::fast_log(x) - std::log(x));
            L01Q_CHECK(err < 1e-8);
        }
        for (double x : {0.0, 0.5, 1.2, 2.1, 3.14159, 4.7, 6.0, -2.5}) {
            double s = 0.0, c = 0.0;
            l01q::quant::fast_sin_cos(x, s, c);
            L01Q_CHECK(std::abs(s - std::sin(x)) < 1e-10);
            L01Q_CHECK(std::abs(c - std::cos(x)) < 1e-10);
        }
        l01q::quant::simd_rng<> rng(12345);
        static_assert(l01q::quant::simd_rng<>::lanes == (l01q::hw::LANES_F64 >= 2 ? l01q::hw::LANES_F64 : 2));
        double mean = 0.0;
        constexpr int kDraws = 5000;
        for (int i = 0; i < kDraws; ++i) {
            auto z = rng.next_norm();
            for (std::size_t l = 0; l < l01q::quant::simd_rng<>::lanes; ++l) mean += z[l];
        }
        mean /= static_cast<double>(kDraws * l01q::quant::simd_rng<>::lanes);
        L01Q_CHECK(std::abs(mean) < 0.05);

        // Automatic SIMD batch execution (with non-multiple tail: 37 elements)
        alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 37> in_notional{};
        alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 37> in_vip{};
        alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 37> out_fee{};
        alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 37> out_mix{};
        for (std::size_t i = 0; i < 37; ++i) {
            in_notional[i] = 100'000 + i * 7919;
            in_vip[i] = i & 1;
        }
        fee_calc.run_batch(out_fee, std::span<const uint64_t>(in_notional), std::span<const uint64_t>(in_vip));
        mix4.run_batch(out_mix, std::span<const uint64_t>(in_notional));
        for (std::size_t i = 0; i < 37; ++i) {
            L01Q_CHECK(out_fee[i] == fee_calc(in_notional[i], in_vip[i]));
            L01Q_CHECK(out_mix[i] == mix4(in_notional[i]));
        }
    }

    // 5. l01q::Cal (1-bit/day L1d calendar, O(1) biz_days, tzcnt next_biz, mod_following, ACT/360)
    {
        static l01q::cal::Calendar<> cal;
        static_assert(l01q::cal::Calendar<>::bitset_bytes < 5000, "Century bitset fits comfortably in L1d (~4.6KB)");

        const auto fri = l01q::cal::make_date(2026, 1, 30); // Friday
        const auto sat = l01q::cal::make_date(2026, 1, 31); // Saturday (month end!)
        const auto mon = l01q::cal::make_date(2026, 2, 2);  // Monday
        L01Q_CHECK(cal.is_biz(fri));
        L01Q_CHECK(!cal.is_biz(sat));
        L01Q_CHECK(cal.next_biz(sat) == mon);
        L01Q_CHECK(cal.mod_following(sat) == fri); // rolls back to Friday because next_biz crosses into Feb
        L01Q_CHECK(cal.biz_days(l01q::cal::make_date(2026, 1, 26), l01q::cal::make_date(2026, 2, 2)) == 5);
        L01Q_CHECK(std::abs(l01q::cal::dcf_act360(l01q::cal::make_date(2026, 1, 1), l01q::cal::make_date(2026, 4, 1)) - 0.25) < 1e-12);
    }

    // 6. l01q::Bytes (fused checksum writer + magic-div decimal + SWAR find_byte)
    {
        std::array<uint8_t, 64> buf{};
        l01q::bytes::Writer w(buf);
        w.emit_lit("8=FIX.4.2|35=D|38=");
        w.emit_u64(12500);
        w.emit_lit("|10=");
        const uint32_t expected_csum = w.csum() & 255U;
        w.emit_u64_padded<3>(expected_csum);
        w.emit_u8('|');

        const std::string_view out(reinterpret_cast<const char*>(buf.data()), w.offset());
        L01Q_CHECK(out.starts_with("8=FIX.4.2|35=D|38=12500|10="));
        L01Q_CHECK(out.ends_with("|"));
        const std::size_t sep = l01q::bytes::find_byte(std::span<const uint8_t>(buf.data(), w.offset()), 0, '|');
        L01Q_CHECK(sep == 9);
    }

    // 7. l01q::Thread (single-writer checked streaming pipeline + zero-mutex WorkerTeam parallel_reduce)
    {
        l01q::lockfree::SpscChannel<uint64_t, 256> pipe_ch;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> received_sum{0};
        constexpr uint64_t kItems = 10'000;

        auto prod = l01q::thread::make_stage<"producer", 0, l01q::thread::Writes<"pipe_ch">>(
            [tx = l01q::lockfree::spsc_tx(pipe_ch), sent = uint64_t{0}]() mutable -> bool {
                if (sent >= kItems) return false;
                if (tx.stage(sent + 1)) {
                    (void)tx.commit();
                    ++sent;
                    return true;
                }
                return false;
            });

        auto cons = l01q::thread::make_stage<"consumer", 1, l01q::thread::Writes<>>(
            [rx = l01q::lockfree::spsc_rx(pipe_ch), count = uint64_t{0}, &stop, &received_sum]() mutable -> bool {
                auto [ok, v] = rx.try_pop();
                if (!ok) return false;
                (void)rx.commit();
                received_sum.fetch_add(v, std::memory_order_relaxed);
                if (++count == kItems) {
                    stop.store(true, std::memory_order_relaxed);
                }
                return true;
            });

        l01q::thread::run_pipeline(stop, std::move(prod), std::move(cons));
        L01Q_CHECK(received_sum.load() == (kItems * (kItems + 1)) / 2);

        l01q::thread::WorkerTeam<4> team(0);
        constexpr std::size_t kN = 100'000;
        const uint64_t total = team.parallel_reduce(
            kN, uint64_t{0},
            [](std::size_t i, uint64_t& acc) noexcept { acc += static_cast<uint64_t>(i + 1); });
        L01Q_CHECK(total == (kN * (kN + 1)) / 2);
    }

    // 8. Debug time-travel snapshots, emit_cpp eject button, hw probe & l01q_fields() flattening
    {
        auto hist = l01q::record_trace(fee_calc, 1'234'567ULL, 1ULL);
        L01Q_CHECK(hist.size() == l01q::audit(fee_calc).instrs + 1);
        const auto& end_snap = hist.current();
        L01Q_CHECK(end_snap.regs[fee_calc.ir.ret_reg] == 864);
        hist.rewind(10);
        L01Q_CHECK(hist.cursor() == hist.size() - 1 - 10);
        hist.forward(5);
        L01Q_CHECK(hist.cursor() == hist.size() - 1 - 5);

        const std::string cpp_code = l01q::emit_cpp(composed_prog);
        L01Q_CHECK(cpp_code.find("inline uint64_t add_div3") != std::string::npos);
        L01Q_CHECK(cpp_code.find("return r") != std::string::npos);

        YieldCurve yc;
        const std::array<double, 2> pt = {0.5, 1.0};
        const std::array<double, 2> dfs = {0.98, 0.95};
        yc.build(pt, dfs);
        const auto flat = l01q::flatten_all(yc, 42ULL);
        L01Q_CHECK(std::tuple_size_v<decltype(flat)> == 5);
        L01Q_CHECK(std::get<3>(flat) == 2);
        L01Q_CHECK(std::get<4>(flat) == 42ULL);
        L01Q_CHECK(l01q::hw::VEC_BYTES >= 8);
    }

    std::cout << "[OK] All 7 optional modules + debug/bench/hw/audit APIs passed\n\n";
}

int main() {
#if !defined(__OPTIMIZE__)
    std::cout << "[WARNING] Compiled without optimization (-O0 / Debug build)!\n"
              << "          Switch CLion to Release (-O3) for true straight-line L01Q benchmarks.\n\n";
#endif
    run_tests();
    run_module_tests();

    // Auto-packed struct layout report
    std::cout << "=== Auto-Packed Struct: MarketTick ===\n"
              << "  naive_size  = " << MarketTick::naive_size << " bytes\n"
              << "  packed_size = " << MarketTick::packed_size << " bytes\n"
              << "  bytes_saved = " << MarketTick::bytes_saved << " bytes ("
              << (100 * MarketTick::bytes_saved / MarketTick::naive_size) << "% reduction)\n\n";

    // Built-in IR dump
    l01q::dump_ir(fee_calc);
    std::cout << '\n';

    // Built-in step-by-step trace + time-travel diff + C++ eject button
    l01q::trace(fee_calc, std::cout, 1'234'567ULL, 1ULL);
    auto hist = l01q::record_trace(fee_calc, 1'234'567ULL, 1ULL);
    hist.print_diff(0, 8, fee_calc.ir.reg_count);
    std::cout << '\n';

    std::cout << "=== C++ Eject Button: l01q::emit_cpp(add_div3) ===\n";
    (void)l01q::emit_cpp(composed_prog, &std::cout);
    std::cout << '\n';

    // Interleaved A/B comparison
    volatile uint64_t denom = 10'000;
    l01q::compare(
        "L01Q fee_calc (straight-line)",
        [&](std::size_t i) { return l01q_exported_calc_fee(100'000 + (i * 137), i & 1); },
        "C++ naive_calc_fee (div+branch)",
        [&](std::size_t i) { return naive_calc_fee(100'000 + (i * 137), i & 1, &denom); }
    );
    std::cout << '\n';

    // Optional PMU hardware counters check
    l01q::PmuCounters pmu;
    if (pmu.available()) {
        auto snap = pmu.measure([&] {
            for (std::size_t i = 0; i < 100'000; ++i) {
                auto r = l01q_exported_calc_fee(100'000 + (i * 137), i & 1);
                l01q::do_not_optimize(r);
            }
        });
        std::cout << "=== PMU (100k calls to l01q_exported_calc_fee) ===\n"
                  << "  cycles=" << snap.cycles << ", insts=" << snap.instructions
                  << ", IPC=" << snap.ipc()
                  << ", branches=" << snap.branches << ", misses=" << snap.branch_misses << "\n\n";
    } else {
        std::cout << "=== PMU ===\n  perf_event_open restricted by OS (perf_event_paranoid); RDTSC active\n\n";
    }

    // Built-in benchmarks
    std::cout << "=== Built-in Benchmarks (hw::VEC_BYTES=" << l01q::hw::VEC_BYTES << ") ===\n";

    l01q::bench("L01Q mix4 (unrolled straight-line)", [&](std::size_t i) {
        return mix4(i + 1);
    });

    static l01q::Ring<MarketTick, 1024> bench_ring;
    MarketTick sample_tick{};
    sample_tick.set<"price">(42'000);
    sample_tick.set<"qty">(10);
    l01q::bench("L01Q Ring push+pop (cached)", [&](std::size_t i) {
        sample_tick.set<"seq_lo">(static_cast<uint8_t>(i));
        bench_ring.try_push(sample_tick);
        MarketTick out{};
        bench_ring.try_pop(out);
        return out.get<"seq_lo">();
    });

    static l01q::cal::Calendar<> bench_cal;
    const auto d1 = l01q::cal::make_date(2026, 1, 1);
    l01q::bench("L01Q Cal biz_days (O(1) popcnt)", [&](std::size_t i) {
        return bench_cal.biz_days(d1, d1 + static_cast<uint32_t>(i & 4095));
    });

    l01q::quant::simd_rng<> bench_rng(777);
    l01q::bench("L01Q Quant next_norm (auto-SIMD)", [&](std::size_t) {
        auto v = l01q_exported_next_norm(bench_rng);
        double s = 0.0;
        for (std::size_t l = 0; l < l01q::quant::simd_rng<>::lanes; ++l) s += v[l];
        return s;
    });

    alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 64> batch_in{};
    alignas(l01q::hw::VEC_BYTES) std::array<uint64_t, 64> batch_out{};
    for (std::size_t i = 0; i < 64; ++i) batch_in[i] = i + 1;
    l01q::bench("L01Q mix4.run_batch (64 elems)", [&](std::size_t) {
        l01q_exported_mix4_batch(batch_out.data(), batch_in.data(), 64);
        return batch_out[63];
    });

    std::array<uint8_t, 64> bench_buf{};
    l01q::bench("L01Q Bytes emit_u64+csum", [&](std::size_t i) {
        l01q::bytes::Writer w(bench_buf);
        w.emit_lit("38=");
        w.emit_u64(100'000 + i);
        w.emit_u8('|');
        return w.csum();
    });

    return 0;
}
