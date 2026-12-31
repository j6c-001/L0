// Native 2-Core Pinned 8-Stop Nasdaq ITCH 5.0 Trading Pipeline Benchmark
// Compares L01Q (consteval magic-div, CRC32 open-addressed map, flat pool book,
// SPSC ring, 0-branch strategy+risk, fused-checksum FIX) against a Naive C++
// baseline (runtime div, std::unordered_map, std::map/std::list book, mutex queue).

#include "itch_core.h"

#include <l01q/bench.h>
#include <l01q/thread.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::size_t kPackets = 50000;

struct RawPacket {
    std::array<uint8_t, 36> bytes{};
    std::size_t len = 36;
};

// Generate a deterministic stream of 36-byte ITCH 5.0 Add Order messages
std::vector<RawPacket> make_itch_stream(std::size_t n) {
    std::vector<RawPacket> pkts(n);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_u64 = [&]() noexcept {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const uint32_t inst = static_cast<uint32_t>(next_u64() & 7ULL);
        const bool is_bid = (next_u64() & 1ULL) == 0;
        const int off = is_bid
            ? -static_cast<int>(1 + (next_u64() % 4))
            :  static_cast<int>(1 + (next_u64() % 4));
        const uint32_t ticks = static_cast<uint32_t>(static_cast<int>(itch::kBaseTicks[inst]) + off);
        itch::DecodedMsg m{};
        m.msg_type = 'A';
        m.stock_locate = static_cast<uint16_t>(inst + 1);
        m.tracking_num = static_cast<uint16_t>(i & 0xFFFF);
        m.timestamp_ns = 34200000000000ULL + i * 250ULL;
        m.order_ref = 100000ULL + i;
        m.side = is_bid ? 'B' : 'S';
        m.shares = static_cast<uint32_t>(50 + (next_u64() % 500));
        m.stock = itch::kSymbols[inst];
        m.price4 = ticks * 100U;
        pkts[i].len = itch::encode_add_order(pkts[i].bytes.data(), m);
    }
    return pkts;
}

struct LatencyStats {
    double p50 = 0, p99 = 0, p999 = 0;
};

LatencyStats summarize(std::vector<uint64_t>& samples) {
    if (samples.empty()) return {};
    std::sort(samples.begin(), samples.end());
    auto at = [&](double q) {
        const std::size_t idx = std::min(samples.size() - 1, static_cast<std::size_t>(q * static_cast<double>(samples.size())));
        return static_cast<double>(samples[idx]);
    };
    return {at(0.50), at(0.99), at(0.999)};
}

// Naive C++ Order Book (std::map + std::list, heap allocations per order)
struct NaiveOrder {
    uint64_t ref;
    uint32_t shares;
};

struct NaiveBook {
    std::map<uint32_t, std::list<NaiveOrder>> bids;
    std::map<uint32_t, std::list<NaiveOrder>> asks;

    void add(uint64_t ref, uint8_t side, uint32_t shares, uint32_t ticks) {
        auto& levels = (side == 'B') ? bids : asks;
        auto& lst = levels[ticks];
        lst.push_back({ref, shares});
        if (lst.size() > 32) lst.pop_front();
    }

    void snapshot(uint32_t inst, itch::BookBBO& out) const {
        out.inst_idx = inst;
        if (!bids.empty()) {
            const auto& it = *bids.rbegin();
            out.best_bid_ticks = it.first;
            uint32_t q = 0;
            for (const auto& o : it.second) q += o.shares;
            out.best_bid_qty = q;
        }
        if (!asks.empty()) {
            const auto& it = *asks.begin();
            out.best_ask_ticks = it.first;
            uint32_t q = 0;
            for (const auto& o : it.second) q += o.shares;
            out.best_ask_qty = q;
        }
    }
};

// Naive branching strategy + risk check (for direct comparison against L01Q)
[[gnu::noinline]] int naive_strategy_risk(
    double bid_t, double bid_q, double ask_t, double ask_q,
    double pos, double max_pos, double max_qty, double max_notional,
    double& out_side, double& out_qty, double& out_px) {
    const double spread = ask_t - bid_t;
    const double imb = (bid_q - ask_q) / (bid_q + ask_q + 1.0);
    if (imb > 0.25) {
        out_side = 1.0; out_px = ask_t;
    } else if (imb < -0.25) {
        out_side = 2.0; out_px = bid_t;
    } else {
        return 0;
    }
    out_qty = std::clamp(std::fabs(bid_q - ask_q) * 0.25, 10.0, 250.0);
    if (spread <= 0.0 || spread > 6.0) return 0;
    const double next_pos = (out_side == 1.0) ? (pos + out_qty) : (pos - out_qty);
    if (std::fabs(next_pos) > max_pos) return 0;
    if (out_qty > max_qty) return 0;
    if (out_qty * out_px * 0.01 > max_notional) return 0;
    return 1;
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "  L01Q 8-Stop Nasdaq ITCH 5.0 Trading Pipeline (L01Q vs Naive C++)\n";
    std::cout << "  Audit kPriceToTicks : branches=" << l01q::audit(itch::kPriceToTicks).branches
              << " idivs=" << l01q::audit(itch::kPriceToTicks).idivs
              << " magic_divs=" << l01q::audit(itch::kPriceToTicks).magic_divs << "\n";
    std::cout << "  Audit kStrategyRisk : branches=" << l01q::audit(itch::kStrategyRisk).branches
              << " idivs=" << l01q::audit(itch::kStrategyRisk).idivs
              << " selects=" << l01q::audit(itch::kStrategyRisk).selects << "\n";
    std::cout << "====================================================================\n\n";

    auto pkts = make_itch_stream(kPackets);

    // -------------------------------------------------------------------------
    // 1. Per-Stop Microbenchmarks (L01Q vs Naive C++)
    // -------------------------------------------------------------------------
    itch::SymbolTable l01q_syms;
    l01q_syms.init();
    std::unordered_map<std::string, uint32_t> naive_syms;
    for (uint32_t i = 0; i < itch::kNumInstruments; ++i) {
        naive_syms.emplace(std::string(reinterpret_cast<const char*>(itch::kSymbols[i].bytes.data()), 8), i);
    }

    std::array<itch::FlatOrderBook, itch::kNumInstruments> l01q_books{};
    std::array<NaiveBook, itch::kNumInstruments> naive_books{};
    for (std::size_t i = 0; i < itch::kNumInstruments; ++i) l01q_books[i].reset(itch::kBaseTicks[i]);

    std::vector<uint64_t> l01q_s3, l01q_s4, l01q_s5, l01q_s8, l01q_bs;
    std::vector<uint64_t> nv_s3, nv_s4, nv_s5, nv_s8, nv_bs;
    l01q_s3.reserve(kPackets); l01q_s4.reserve(kPackets); l01q_s5.reserve(kPackets); l01q_s8.reserve(kPackets); l01q_bs.reserve(kPackets);
    nv_s3.reserve(kPackets); nv_s4.reserve(kPackets); nv_s5.reserve(kPackets); nv_s8.reserve(kPackets); nv_bs.reserve(kPackets);

    volatile uint64_t runtime_tick_div = 100;
    std::array<uint8_t, 128> fix_buf{};
    uint64_t l01q_orders = 0, nv_orders = 0;

    l01q::thread::pin_current_thread(0);

    for (std::size_t i = 0; i < kPackets; ++i) {
        const auto& p = pkts[i];
        itch::DecodedMsg m{};

        // Stop 3: Decode + price-to-ticks
        uint64_t t0 = l01q::rdtsc_start();
        itch::decode_itch(p.bytes.data(), p.len, m);
        uint64_t ticks = itch::kPriceToTicks(static_cast<uint64_t>(m.price4));
        l01q::do_not_optimize(ticks);
        uint64_t t1 = l01q::rdtsc_end();
        l01q_s3.push_back(t1 - t0);

        // Stop 4: CRC32 open-addressed symbol lookup
        uint32_t inst = 0;
        t0 = l01q::rdtsc_start();
        bool ok = l01q_syms.lookup(m.stock, inst);
        l01q::do_not_optimize(ok);
        t1 = l01q::rdtsc_end();
        l01q_s4.push_back(t1 - t0);

        // Stop 5: Flat pool order book update + BBO snapshot
        itch::BookBBO bbo{};
        t0 = l01q::rdtsc_start();
        l01q_books[inst].add_order(m.order_ref, static_cast<uint16_t>(inst), m.side, m.shares, static_cast<uint32_t>(ticks));
        l01q_books[inst].snapshot_bbo(inst, bbo);
        l01q::do_not_optimize(bbo.best_bid_ticks);
        t1 = l01q::rdtsc_end();
        l01q_s5.push_back(t1 - t0);

        // Stop 8: L01Q branchless strategy + pre-trade risk + FIX encode
        t0 = l01q::rdtsc_start();
        auto [side, qty, px, rej] = itch::kStrategyRisk(
            static_cast<double>(bbo.best_bid_ticks), static_cast<double>(bbo.best_bid_qty),
            static_cast<double>(bbo.best_ask_ticks), static_cast<double>(bbo.best_ask_qty),
            0.0, 500.0, 250.0, 500000.0);
        (void)rej;
        if (side > 0.5) {
            std::size_t flen = itch::encode_fix_new_order(
                fix_buf, i + 1, m.stock, side < 1.5 ? '1' : '2',
                static_cast<uint32_t>(qty), static_cast<uint32_t>(px));
            l01q::do_not_optimize(flen);
            ++l01q_orders;
        }
        t1 = l01q::rdtsc_end();
        l01q_s8.push_back(t1 - t0);

        // Quant Stop 8b: L01Q consteval Black-Scholes + Greeks (0 branches)
        const double spot = static_cast<double>(ticks) * 0.01;
        const double strike = static_cast<double>(itch::kBaseTicks[inst]) * 0.01;
        t0 = l01q::rdtsc_start();
        auto [cpx, cdel, cgam, cveg] = itch::kBlackScholesGreeks(spot, strike, 30.0 / 365.0, 0.045, 0.38);
        l01q::do_not_optimize(cpx);
        l01q::do_not_optimize(cdel);
        l01q::do_not_optimize(cgam);
        l01q::do_not_optimize(cveg);
        t1 = l01q::rdtsc_end();
        l01q_bs.push_back(t1 - t0);
    }

    for (std::size_t i = 0; i < kPackets; ++i) {
        const auto& p = pkts[i];
        itch::DecodedMsg m{};

        // Naive Stop 3: Decode + runtime division
        uint64_t t0 = l01q::rdtsc_start();
        itch::decode_itch(p.bytes.data(), p.len, m);
        uint64_t ticks = static_cast<uint64_t>(m.price4) / runtime_tick_div;
        l01q::do_not_optimize(ticks);
        uint64_t t1 = l01q::rdtsc_end();
        nv_s3.push_back(t1 - t0);

        // Naive Stop 4: std::unordered_map<std::string, uint32_t>
        uint32_t inst = 0;
        t0 = l01q::rdtsc_start();
        std::string key(reinterpret_cast<const char*>(m.stock.bytes.data()), 8);
        auto it = naive_syms.find(key);
        if (it != naive_syms.end()) inst = it->second;
        l01q::do_not_optimize(inst);
        t1 = l01q::rdtsc_end();
        nv_s4.push_back(t1 - t0);

        // Naive Stop 5: std::map + std::list book
        itch::BookBBO bbo{};
        t0 = l01q::rdtsc_start();
        naive_books[inst].add(m.order_ref, m.side, m.shares, static_cast<uint32_t>(ticks));
        naive_books[inst].snapshot(inst, bbo);
        l01q::do_not_optimize(bbo.best_bid_ticks);
        t1 = l01q::rdtsc_end();
        nv_s5.push_back(t1 - t0);

        // Naive Stop 8: branching strategy + risk + snprintf FIX
        t0 = l01q::rdtsc_start();
        double side = 0, qty = 0, px = 0;
        if (naive_strategy_risk(
                static_cast<double>(bbo.best_bid_ticks), static_cast<double>(bbo.best_bid_qty),
                static_cast<double>(bbo.best_ask_ticks), static_cast<double>(bbo.best_ask_qty),
                0.0, 500.0, 250.0, 500000.0, side, qty, px)) {
            int flen = std::snprintf(reinterpret_cast<char*>(fix_buf.data()), fix_buf.size(),
                "8=FIX.4.2\x01""35=D\x01""11=%zu\x01""55=%.8s\x01""54=%c\x01""38=%u\x01""44=%u.%02u\x01",
                i + 1, reinterpret_cast<const char*>(m.stock.bytes.data()),
                side < 1.5 ? '1' : '2', static_cast<unsigned>(qty),
                static_cast<unsigned>(px) / 100U, static_cast<unsigned>(px) % 100U);
            l01q::do_not_optimize(flen);
            ++nv_orders;
        }
        t1 = l01q::rdtsc_end();
        nv_s8.push_back(t1 - t0);

        // Naive libm Black-Scholes + Greeks
        const double spot = static_cast<double>(ticks) * 0.01;
        const double strike = static_cast<double>(itch::kBaseTicks[inst]) * 0.01;
        t0 = l01q::rdtsc_start();
        const double T = 30.0 / 365.0, r = 0.045, sig = 0.38;
        const double sqT = std::sqrt(T);
        const double ssqT = sig * sqT;
        const double d1 = (std::log(spot / strike) + (r + 0.5 * sig * sig) * T) / ssqT;
        const double d2 = d1 - ssqT;
        const double nd1 = 0.5 * std::erfc(-d1 * 0.7071067811865475);
        const double nd2 = 0.5 * std::erfc(-d2 * 0.7071067811865475);
        double cpx = std::max(spot * nd1 - strike * std::exp(-r * T) * nd2, 0.0);
        const double pdf = std::exp(-0.5 * d1 * d1) * 0.3989422804014327;
        double cdel = nd1, cgam = pdf / (spot * ssqT), cveg = spot * pdf * sqT * 0.01;
        l01q::do_not_optimize(cpx);
        l01q::do_not_optimize(cdel);
        l01q::do_not_optimize(cgam);
        l01q::do_not_optimize(cveg);
        t1 = l01q::rdtsc_end();
        nv_bs.push_back(t1 - t0);
    }

    // -------------------------------------------------------------------------
    // 2. Stop 7 + End-to-End 2-Core Pinned Pipeline (Core 0 -> SpscRing -> Core 1)
    // -------------------------------------------------------------------------
    for (std::size_t i = 0; i < itch::kNumInstruments; ++i) l01q_books[i].reset(itch::kBaseTicks[i]);

    l01q::Ring<itch::BookBBO, 1024> ring{};
    std::vector<uint64_t> e2e_cycles;
    e2e_cycles.reserve(kPackets);
    std::atomic<bool> ready{false};
    uint64_t pipe_orders = 0;

    std::thread consumer([&]() {
        l01q::thread::pin_current_thread(1);
        ready.store(true, std::memory_order_release);
        std::array<uint8_t, 128> out_fix{};
        std::size_t got = 0;
        while (got < kPackets) {
            itch::BookBBO bbo{};
            if (ring.try_pop(bbo)) {
                auto [side, qty, px, rej] = itch::kStrategyRisk(
                    static_cast<double>(bbo.best_bid_ticks), static_cast<double>(bbo.best_bid_qty),
                    static_cast<double>(bbo.best_ask_ticks), static_cast<double>(bbo.best_ask_qty),
                    0.0, 500.0, 250.0, 500000.0);
                (void)rej;
                if (side > 0.5) {
                    std::size_t flen = itch::encode_fix_new_order(
                        out_fix, bbo.seq, itch::kSymbols[bbo.inst_idx], side < 1.5 ? '1' : '2',
                        static_cast<uint32_t>(qty), static_cast<uint32_t>(px));
                    l01q::do_not_optimize(flen);
                    ++pipe_orders;
                }
                const uint64_t done_tsc = l01q::rdtsc_end();
                e2e_cycles.push_back(done_tsc - bbo.rx_tsc);
                ++got;
            } else {
                l01q::cpu_pause();
            }
        }
    });

    while (!ready.load(std::memory_order_acquire)) l01q::cpu_pause();
    for (std::size_t i = 0; i < kPackets; ++i) {
        const auto& p = pkts[i];
        const uint64_t rx = l01q::rdtsc_start();
        itch::DecodedMsg m{};
        itch::decode_itch(p.bytes.data(), p.len, m);
        const uint64_t ticks = itch::kPriceToTicks(static_cast<uint64_t>(m.price4));
        uint32_t inst = 0;
        l01q_syms.lookup(m.stock, inst);
        l01q_books[inst].add_order(m.order_ref, static_cast<uint16_t>(inst), m.side, m.shares, static_cast<uint32_t>(ticks));
        itch::BookBBO bbo{};
        l01q_books[inst].snapshot_bbo(inst, bbo);
        bbo.rx_tsc = rx;
        bbo.seq = i + 1;
        while (!ring.try_push(bbo)) l01q::cpu_pause();
    }
    consumer.join();

    // Naive 2-core mutex+queue handoff for comparison
    std::mutex q_mtx;
    std::queue<itch::BookBBO> q_naive;
    std::vector<uint64_t> nv_e2e_cycles;
    nv_e2e_cycles.reserve(kPackets);
    ready.store(false, std::memory_order_relaxed);
    std::thread nv_consumer([&]() {
        l01q::thread::pin_current_thread(1);
        ready.store(true, std::memory_order_release);
        std::size_t got = 0;
        while (got < kPackets) {
            itch::BookBBO bbo{};
            bool has = false;
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                if (!q_naive.empty()) { bbo = q_naive.front(); q_naive.pop(); has = true; }
            }
            if (has) {
                const uint64_t done_tsc = l01q::rdtsc_end();
                nv_e2e_cycles.push_back(done_tsc - bbo.rx_tsc);
                ++got;
            }
        }
    });
    while (!ready.load(std::memory_order_acquire)) l01q::cpu_pause();
    for (std::size_t i = 0; i < kPackets; ++i) {
        itch::BookBBO bbo{};
        bbo.rx_tsc = l01q::rdtsc_start();
        bbo.seq = i + 1;
        std::lock_guard<std::mutex> lk(q_mtx);
        q_naive.push(bbo);
    }
    nv_consumer.join();

    auto print_row = [](const char* label, LatencyStats l0s, LatencyStats nvs) {
        const double speedup = nvs.p50 / std::max(l0s.p50, 0.1);
        std::printf("  %-34s | %6.1f / %6.1f | %6.1f / %6.1f | %5.2fx\n",
                    label, l0s.p50, l0s.p99, nvs.p50, nvs.p99, speedup);
    };

    std::printf("  %-34s | %-15s | %-15s | Speedup\n", "Stop (cycles: p50 / p99)", "L01Q", "Naive C++");
    std::printf("  -----------------------------------+-----------------+-----------------+--------\n");
    print_row("Stop 3: ITCH Decode + Price->Ticks", summarize(l01q_s3), summarize(nv_s3));
    print_row("Stop 4: Symbol -> Book Index",       summarize(l01q_s4), summarize(nv_s4));
    print_row("Stop 5: Order Book Update + BBO",    summarize(l01q_s5), summarize(nv_s5));
    print_row("Stop 8: Risk + Strategy + FIX Out",  summarize(l01q_s8), summarize(nv_s8));
    print_row("Stop 8b: BS Call + Greeks (Quant)",  summarize(l01q_bs), summarize(nv_bs));
    print_row("Stop 7+E2E: Core0->Core1 Pipeline",  summarize(e2e_cycles), summarize(nv_e2e_cycles));

    std::cout << "\n  Orders fired: L01Q=" << l01q_orders
              << "  Naive=" << nv_orders
              << "  2-Core Pipeline=" << pipe_orders << "\n";
    return 0;
}
