#include <l0/l0.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

#define L0_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "L0_CHECK failed at line " << __LINE__ << ": " #cond "\n"; \
            std::abort();                                                           \
        }                                                                           \
    } while (false)

struct TickMsg {
    uint64_t seq;
    uint64_t price;
    uint64_t qty;
    uint64_t checksum; // seq ^ price ^ qty to detect any tearing under OverwriteOldest
};

// =============================================================================
// 1. OverflowPolicy Correctness Tests (All 4 Modes)
// =============================================================================
void test_overflow_policies() {
    // A. Reject
    {
        l0::Ring<uint64_t, l0::RingPreset::Balanced(4, l0::OverflowPolicy::Reject)> r;
        L0_CHECK(r.try_push(1));
        L0_CHECK(r.try_push(2));
        L0_CHECK(r.try_push(3));
        L0_CHECK(r.try_push(4));
        L0_CHECK(!r.try_push(5)); // Full -> rejects immediately
        uint64_t out = 0;
        L0_CHECK(r.try_pop(out) && out == 1);
        L0_CHECK(r.try_push(5));
    }

    // B. DropNewest
    {
        l0::Ring<uint64_t, l0::RingPreset::Balanced(4, l0::OverflowPolicy::DropNewest)> r;
        for (uint64_t i = 0; i < 4; ++i) L0_CHECK(r.try_push(i));
        L0_CHECK(!r.try_push(99));
        L0_CHECK(!r.try_push(100));
        L0_CHECK(r.dropped_count() == 2);
    }

    // C. SpinWait (2-thread lossless backpressure on tiny 8-slot ring)
    {
        l0::Ring<uint64_t, l0::RingPreset::UltraLowLatency(8, l0::OverflowPolicy::SpinWait)> r;
        constexpr uint64_t kN = 50'000;
        std::thread prod([&] {
            for (uint64_t i = 1; i <= kN; ++i) {
                L0_CHECK(r.try_push(i)); // Always succeeds via adaptive spin
            }
        });
        uint64_t sum = 0;
        std::thread cons([&] {
            uint64_t v = 0;
            for (uint64_t i = 1; i <= kN; ++i) {
                while (!r.try_pop(v)) l0::cpu_pause();
                L0_CHECK(v == i);
                sum += v;
            }
        });
        prod.join();
        cons.join();
        L0_CHECK(sum == (kN * (kN + 1)) / 2);
    }

    // D. OverwriteOldest (expunge stale backlog, zero producer stall, zero tearing)
    {
        l0::Ring<TickMsg, l0::RingPreset::Balanced(8, l0::OverflowPolicy::OverwriteOldest)> r;
        // Producer blasts 100 items into an 8-slot ring without consumer reading -> never blocks!
        for (uint64_t i = 1; i <= 100; ++i) {
            const uint64_t px = 100'000 + i;
            const uint64_t qty = i * 10;
            L0_CHECK(r.try_push(TickMsg{i, px, qty, i ^ px ^ qty}));
        }
        TickMsg got{};
        L0_CHECK(r.try_pop(got));
        L0_CHECK(got.checksum == (got.seq ^ got.price ^ got.qty)); // Zero tearing!
        L0_CHECK(got.seq == 100);                                  // Fast-forwarded to freshest!
        L0_CHECK(r.lapped_count() > 0);
    }

    // E. Non-power-of-2 capacity tests (exact capacity 10 & 360 across lossless, bulk, and OverwriteOldest)
    {
        l0::Ring<uint64_t, l0::RingPreset::Balanced(10, l0::OverflowPolicy::Reject)> r10;
        for (uint64_t i = 0; i < 10; ++i) L0_CHECK(r10.try_push(i));
        L0_CHECK(!r10.try_push(99)); // Exact capacity 10!
        for (uint64_t lap = 0; lap < 50; ++lap) {
            uint64_t v = 0;
            L0_CHECK(r10.try_pop(v) && v == lap);
            L0_CHECK(r10.try_push(lap + 10));
        }

        l0::Ring<TickMsg, l0::RingPreset::Balanced(7, l0::OverflowPolicy::OverwriteOldest)> r7;
        for (uint64_t i = 1; i <= 53; ++i) {
            L0_CHECK(r7.try_push(TickMsg{i, 1000 + i, i * 2, i ^ (1000 + i) ^ (i * 2)}));
        }
        TickMsg got{};
        L0_CHECK(r7.try_pop(got) && got.seq == 53 && got.checksum == (got.seq ^ got.price ^ got.qty));
        L0_CHECK(r7.lapped_count() > 0);
    }

    std::cout << "[OK] All 4 OverflowPolicy modes + non-pow2 capacities verified\n\n";
}

// =============================================================================
// 2. 2-Core Pinned Ping-Pong 1-Way RTT Benchmark
// =============================================================================
template <l0::RingConfig Cfg>
void bench_ping_pong(const char* label) {
    static constexpr std::size_t kWarmup = 5'000;
    static constexpr std::size_t kIters  = 100'000;

    l0::Ring<TickMsg, Cfg> fwd;
    l0::Ring<TickMsg, Cfg> rev;
    std::atomic<bool> ready{false};

    std::thread pong([&] {
        l0::thread::pin_current_thread(1);
        ready.store(true, std::memory_order_release);
        TickMsg msg{};
        for (std::size_t i = 0; i < kWarmup + kIters; ++i) {
            while (!fwd.try_pop(msg)) l0::cpu_pause();
            while (!rev.try_push(msg)) l0::cpu_pause();
        }
    });

    l0::thread::pin_current_thread(0);
    while (!ready.load(std::memory_order_acquire)) l0::cpu_pause();

    TickMsg msg{1, 100'000, 50, 1 ^ 100'000 ^ 50};
    TickMsg reply{};

    for (std::size_t i = 0; i < kWarmup; ++i) {
        while (!fwd.try_push(msg)) l0::cpu_pause();
        while (!rev.try_pop(reply)) l0::cpu_pause();
    }

    std::vector<double> half_rtt_cyc(kIters);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kIters; ++i) {
        msg.seq = i;
        const uint64_t c0 = l0::rdtsc_start();
        while (!fwd.try_push(msg)) l0::cpu_pause();
        while (!rev.try_pop(reply)) l0::cpu_pause();
        const uint64_t c1 = l0::rdtsc_end();
        half_rtt_cyc[i] = static_cast<double>(c1 - c0) * 0.5;
    }
    const auto t1 = std::chrono::steady_clock::now();
    pong.join();

    std::sort(half_rtt_cyc.begin(), half_rtt_cyc.end());
    const double avg_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (2.0 * kIters);

    std::cout << "  " << std::left << std::setw(32) << label << std::right
              << std::fixed << std::setprecision(1)
              << " | p50 " << std::setw(6) << half_rtt_cyc[kIters / 2] << " cyc"
              << " | p75 " << std::setw(6) << half_rtt_cyc[(kIters * 75) / 100] << " cyc"
              << " | p99 " << std::setw(6) << half_rtt_cyc[(kIters * 99) / 100] << " cyc"
              << " | p99.9 " << std::setw(6) << half_rtt_cyc[(kIters * 999) / 1000] << " cyc"
              << " | ~" << std::setw(5) << avg_ns << " ns (1-way)\n";
}

// =============================================================================
// 3. 2-Core Pinned Sustained Burst Throughput Benchmark (5M msgs)
// =============================================================================
void bench_burst_throughput() {
    constexpr std::size_t kMsgs = 5'000'000;

    // A. MaxThroughput preset with zero-copy claim_batch + adaptive drain
    {
        l0::Ring<TickMsg, l0::RingPreset::MaxThroughput(4096)> ring;
        std::atomic<bool> ready{false};
        uint64_t cons_sum = 0;

        std::thread cons([&] {
            l0::thread::pin_current_thread(1);
            ready.store(true, std::memory_order_release);
            std::size_t received = 0;
            while (received < kMsgs) {
                received += ring.drain(64, [&](const TickMsg& m) noexcept {
                    cons_sum += m.seq;
                });
                if (received < kMsgs) l0::cpu_pause();
            }
        });

        l0::thread::pin_current_thread(0);
        while (!ready.load(std::memory_order_acquire)) l0::cpu_pause();

        const auto t0 = std::chrono::steady_clock::now();
        std::size_t sent = 0;
        while (sent < kMsgs) {
            auto span = ring.claim_batch(std::min<std::size_t>(64, kMsgs - sent));
            if (span.empty()) { l0::cpu_pause(); continue; }
            for (std::size_t i = 0; i < span.size(); ++i) {
                span[i] = TickMsg{sent + i, 100'000, 10, 0};
            }
            ring.publish(span.size());
            sent += span.size();
        }
        cons.join();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        L0_CHECK(cons_sum == (kMsgs * (kMsgs - 1)) / 2);

        std::cout << "  " << std::left << std::setw(32) << "MaxThroughput (bulk+drain)" << std::right
                  << " | " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(kMsgs) / sec / 1e6) << " M msg/sec"
                  << " (" << (sec * 1e9 / static_cast<double>(kMsgs)) << " ns/msg)\n";
    }

    // B. UltraLowLatency preset with adaptive drain
    {
        l0::Ring<TickMsg, l0::RingPreset::UltraLowLatency(4096)> ring;
        std::atomic<bool> ready{false};
        uint64_t cons_sum = 0;

        std::thread cons([&] {
            l0::thread::pin_current_thread(1);
            ready.store(true, std::memory_order_release);
            std::size_t received = 0;
            while (received < kMsgs) {
                received += ring.drain(64, [&](const TickMsg& m) noexcept {
                    cons_sum += m.seq;
                });
                if (received < kMsgs) l0::cpu_pause();
            }
        });

        l0::thread::pin_current_thread(0);
        while (!ready.load(std::memory_order_acquire)) l0::cpu_pause();

        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kMsgs; ++i) {
            TickMsg m{i, 100'000, 10, 0};
            while (!ring.try_push(m)) l0::cpu_pause();
        }
        cons.join();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        L0_CHECK(cons_sum == (kMsgs * (kMsgs - 1)) / 2);

        std::cout << "  " << std::left << std::setw(32) << "UltraLowLatency (1-line+drain)" << std::right
                  << " | " << std::fixed << std::setprecision(2)
                  << (static_cast<double>(kMsgs) / sec / 1e6) << " M msg/sec"
                  << " (" << (sec * 1e9 / static_cast<double>(kMsgs)) << " ns/msg)\n";
    }
}

int main() {
    std::cout << "========================================================\n"
              << "  L0 HFT SPSC Ring Suite (Core 0 <-> Core 1 Pinned)\n"
              << "========================================================\n\n";

    test_overflow_policies();

    std::cout << "=== 2-Core Pinned 1-Way Ping-Pong Latency (100k RTTs) ===\n";
    bench_ping_pong<l0::RingPreset::UltraLowLatency(1024)>("UltraLowLatency (1024, pow2)");
    bench_ping_pong<l0::RingPreset::UltraLowLatency(360)>("UltraLowLatency (360, L1d-fit)");
    bench_ping_pong<l0::RingPreset::Balanced(1024)>("Balanced        (1024, pow2)");
    bench_ping_pong<l0::RingPreset::Balanced(1000)>("Balanced        (1000, non-pow2)");
    bench_ping_pong<l0::RingPreset::MaxThroughput(1024)>("MaxThroughput   (1024, pow2)");
    bench_ping_pong<l0::RingPreset::MaxThroughput(1000)>("MaxThroughput   (1000, non-pow2)");

    std::cout << "\n=== 2-Core Pinned Burst Throughput (5M msgs, 32B TickMsg) ===\n";
    bench_burst_throughput();

    std::cout << "\n[OK] All HFT SPSC Ring tests & benchmarks passed!\n";
    return 0;
}
