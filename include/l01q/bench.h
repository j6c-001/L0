#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <string_view>
#include <type_traits>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace l01q {

/// Prevent the compiler from optimizing away a computed value.
template <typename T>
[[gnu::always_inline]] inline void do_not_optimize(T& value) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__EMSCRIPTEN__)
#if defined(__x86_64__) || defined(__i386__)
    if constexpr (std::is_floating_point_v<T>) {
        asm volatile("" : "+x"(value) : : "memory");
    } else {
        asm volatile("" : "+r"(value) : : "memory");
    }
#else
    asm volatile("" : "+r"(value) : : "memory");
#endif
#else
    volatile auto sink = value;
    (void)sink;
#endif
}

[[gnu::always_inline]] inline uint64_t rdtsc_start() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo = 0, hi = 0;
    asm volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) : : "memory");
    return (static_cast<uint64_t>(hi) << 32) | lo;
#elif defined(__aarch64__)
    uint64_t val = 0;
    asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(val) : : "memory");
    return val;
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

[[gnu::always_inline]] inline uint64_t rdtsc_end() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo = 0, hi = 0;
    asm volatile("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) : : "rcx", "memory");
    return (static_cast<uint64_t>(hi) << 32) | lo;
#elif defined(__aarch64__)
    uint64_t val = 0;
    asm volatile("mrs %0, cntvct_el0\n\tisb" : "=r"(val) : : "memory");
    return val;
#else
    return static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

struct BenchResult {
    std::string_view name;
    double min_cycles = 0.0;
    double p50_cycles = 0.0;
    double p75_cycles = 0.0;
    double p99_cycles = 0.0;
    double p999_cycles = 0.0;
    double ns_per_op = 0.0;
    double mops_per_sec = 0.0;

    void print(std::ostream& os = std::cout) const {
        os << "  " << std::left << std::setw(32) << name << std::right
           << std::fixed << std::setprecision(2)
           << " | p50 " << std::setw(6) << p50_cycles << " cyc"
           << " | p75 " << std::setw(6) << p75_cycles << " cyc"
           << " | p99 " << std::setw(6) << p99_cycles << " cyc"
           << " | p99.9 " << std::setw(6) << p999_cycles << " cyc"
           << " | " << std::setw(6) << ns_per_op << " ns/op"
           << " | " << std::setw(7) << mops_per_sec << " Mops/s\n";
    }
};

/// Built-in low-overhead micro-benchmarker (no heap allocation, serialized RDTSC).
template <std::size_t Samples = 256, std::size_t BatchIters = 4096, typename Fn>
BenchResult bench(std::string_view name, Fn&& fn, std::ostream& os = std::cout) {
    // Warm-up
    for (std::size_t i = 0; i < BatchIters; ++i) {
        auto r = fn(i);
        do_not_optimize(r);
    }

    std::array<double, Samples> cyc_samples{};
    const auto t0 = std::chrono::steady_clock::now();

    for (std::size_t s = 0; s < Samples; ++s) {
        const uint64_t c0 = rdtsc_start();
        for (std::size_t i = 0; i < BatchIters; ++i) {
            auto r = fn(i + s * BatchIters);
            do_not_optimize(r);
        }
        const uint64_t c1 = rdtsc_end();
        cyc_samples[s] = static_cast<double>(c1 - c0) / static_cast<double>(BatchIters);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    const double total_ops = static_cast<double>(Samples) * static_cast<double>(BatchIters);

    std::sort(cyc_samples.begin(), cyc_samples.end());

    BenchResult res{};
    res.name = name;
    res.min_cycles = cyc_samples.front();
    res.p50_cycles = cyc_samples[Samples / 2];
    res.p75_cycles = cyc_samples[(Samples * 75) / 100];
    res.p99_cycles = cyc_samples[(Samples * 99) / 100];
    res.p999_cycles = cyc_samples[(Samples * 999) / 1000];
    res.ns_per_op = total_ns / total_ops;
    res.mops_per_sec = 1000.0 / res.ns_per_op;
    res.print(os);
    return res;
}

struct CompareResult {
    BenchResult a;
    BenchResult b;
    double speedup_p50 = 1.0; // b.p50 / a.p50 (>1.0 means A is faster than B)
};

/// Interleaved A/B comparison: alternates A and B on every sample to cancel turbo/thermal drift.
template <std::size_t Samples = 256, std::size_t BatchIters = 4096, typename FnA, typename FnB>
CompareResult compare(std::string_view name_a, FnA&& fn_a,
                      std::string_view name_b, FnB&& fn_b,
                      std::ostream& os = std::cout) {
    // Warm up both
    for (std::size_t i = 0; i < BatchIters; ++i) {
        auto ra = fn_a(i); do_not_optimize(ra);
        auto rb = fn_b(i); do_not_optimize(rb);
    }

    std::array<double, Samples> cyc_a{};
    std::array<double, Samples> cyc_b{};
    double ns_a = 0.0, ns_b = 0.0;

    for (std::size_t s = 0; s < Samples; ++s) {
        // Flip execution order every other sample (AB, BA, AB, BA...) to eliminate order bias
        const bool a_first = (s & 1U) == 0;
        auto run_a = [&] {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t c0 = rdtsc_start();
            for (std::size_t i = 0; i < BatchIters; ++i) {
                auto r = fn_a(i + s * BatchIters);
                do_not_optimize(r);
            }
            const uint64_t c1 = rdtsc_end();
            const auto t1 = std::chrono::steady_clock::now();
            cyc_a[s] = static_cast<double>(c1 - c0) / static_cast<double>(BatchIters);
            ns_a += std::chrono::duration<double, std::nano>(t1 - t0).count();
        };
        auto run_b = [&] {
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t c0 = rdtsc_start();
            for (std::size_t i = 0; i < BatchIters; ++i) {
                auto r = fn_b(i + s * BatchIters);
                do_not_optimize(r);
            }
            const uint64_t c1 = rdtsc_end();
            const auto t1 = std::chrono::steady_clock::now();
            cyc_b[s] = static_cast<double>(c1 - c0) / static_cast<double>(BatchIters);
            ns_b += std::chrono::duration<double, std::nano>(t1 - t0).count();
        };

        if (a_first) { run_a(); run_b(); }
        else         { run_b(); run_a(); }
    }

    std::sort(cyc_a.begin(), cyc_a.end());
    std::sort(cyc_b.begin(), cyc_b.end());
    const double total_ops = static_cast<double>(Samples) * static_cast<double>(BatchIters);

    auto make_res = [&](std::string_view nm, const auto& arr, double ns) {
        BenchResult r{};
        r.name = nm;
        r.min_cycles = arr.front();
        r.p50_cycles = arr[Samples / 2];
        r.p75_cycles = arr[(Samples * 75) / 100];
        r.p99_cycles = arr[(Samples * 99) / 100];
        r.p999_cycles = arr[(Samples * 999) / 1000];
        r.ns_per_op = ns / total_ops;
        r.mops_per_sec = 1000.0 / r.ns_per_op;
        return r;
    };

    CompareResult cmp{};
    cmp.a = make_res(name_a, cyc_a, ns_a);
    cmp.b = make_res(name_b, cyc_b, ns_b);
    cmp.speedup_p50 = (cmp.a.p50_cycles > 0.0) ? (cmp.b.p50_cycles / cmp.a.p50_cycles) : 1.0;

    os << "=== Interleaved A/B Comparison ===\n";
    cmp.a.print(os);
    cmp.b.print(os);
    os << "  => speedup (p50): " << std::fixed << std::setprecision(2)
       << cmp.speedup_p50 << "x (" << name_a << " vs " << name_b << ")\n";
    return cmp;
}

/// Optional Linux PMU hardware counter reader (gracefully degrades if perf_event_paranoid blocks it).
struct PmuSnapshot {
    bool available = false;
    uint64_t cycles = 0;
    uint64_t instructions = 0;
    uint64_t branches = 0;
    uint64_t branch_misses = 0;

    [[nodiscard]] double ipc() const noexcept {
        return cycles > 0 ? static_cast<double>(instructions) / static_cast<double>(cycles) : 0.0;
    }
};

class PmuCounters {
#if defined(__linux__)
    int fd_cycles_ = -1;
    int fd_insts_ = -1;
    int fd_branches_ = -1;
    int fd_misses_ = -1;

    static int open_hw(uint64_t config) noexcept {
        perf_event_attr pe{};
        pe.type = PERF_TYPE_HARDWARE;
        pe.size = sizeof(pe);
        pe.config = config;
        pe.disabled = 1;
        pe.exclude_kernel = 1;
        pe.exclude_hv = 1;
        return static_cast<int>(syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0));
    }
#endif

public:
    PmuCounters() noexcept {
#if defined(__linux__)
        fd_cycles_   = open_hw(PERF_COUNT_HW_CPU_CYCLES);
        fd_insts_    = open_hw(PERF_COUNT_HW_INSTRUCTIONS);
        fd_branches_ = open_hw(PERF_COUNT_HW_BRANCH_INSTRUCTIONS);
        fd_misses_   = open_hw(PERF_COUNT_HW_BRANCH_MISSES);
#endif
    }

    ~PmuCounters() {
#if defined(__linux__)
        if (fd_cycles_ >= 0)   close(fd_cycles_);
        if (fd_insts_ >= 0)    close(fd_insts_);
        if (fd_branches_ >= 0) close(fd_branches_);
        if (fd_misses_ >= 0)   close(fd_misses_);
#endif
    }

    PmuCounters(const PmuCounters&) = delete;
    PmuCounters& operator=(const PmuCounters&) = delete;

    [[nodiscard]] bool available() const noexcept {
#if defined(__linux__)
        return fd_cycles_ >= 0 && fd_insts_ >= 0;
#else
        return false;
#endif
    }

    template <typename Fn>
    PmuSnapshot measure(Fn&& fn) noexcept {
        PmuSnapshot s{};
#if defined(__linux__)
        if (!available()) {
            fn();
            return s;
        }
        auto reset_en = [](int fd) {
            if (fd >= 0) {
                ioctl(fd, PERF_EVENT_IOC_RESET, 0);
                ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
            }
        };
        auto dis_read = [](int fd) -> uint64_t {
            if (fd < 0) return 0;
            ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
            uint64_t val = 0;
            if (read(fd, &val, sizeof(val)) != sizeof(val)) return 0;
            return val;
        };

        reset_en(fd_cycles_);
        reset_en(fd_insts_);
        reset_en(fd_branches_);
        reset_en(fd_misses_);
        fn();
        s.cycles = dis_read(fd_cycles_);
        s.instructions = dis_read(fd_insts_);
        s.branches = dis_read(fd_branches_);
        s.branch_misses = dis_read(fd_misses_);
        s.available = true;
#else
        fn();
#endif
        return s;
    }
};

} // namespace l01q
