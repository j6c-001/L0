#pragma once

#include <l01q/fixed_string.h>
#include <l01q/lockfree.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace l01q::thread {

/// Pin the calling thread to a specific logical CPU core (Linux pthread_setaffinity_np).
inline bool pin_current_thread(int core_id) noexcept {
#if defined(__linux__)
    if (core_id < 0) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<std::size_t>(core_id), &cpuset);
    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0;
#else
    (void)core_id;
    return false;
#endif
}

// -----------------------------------------------------------------------------
// Streaming: Compile-time single-writer checked stages on pinned cores
// -----------------------------------------------------------------------------

/// Compile-time channel tag list for a stage's write endpoints.
template <FixedString... WriteChans>
struct Writes {
    static constexpr std::size_t count = sizeof...(WriteChans);

    template <FixedString Target>
    static consteval std::size_t count_occurrences() noexcept {
        return (std::size_t{0} + ... + (WriteChans == Target ? std::size_t{1} : std::size_t{0}));
    }
};

/// A streaming stage pinned to `CoreId` that spins calling `kernel(stop)` with auto `_mm_pause()`.
template <FixedString Name, int CoreId, typename WriteList, typename Kernel>
struct Stage {
    static constexpr auto name = Name;
    static constexpr int core_id = CoreId;
    using writes = WriteList;

    Kernel kernel;
};

template <FixedString Name, int CoreId, typename WriteList = Writes<>, typename Kernel>
auto make_stage(Kernel&& kernel) {
    return Stage<Name, CoreId, WriteList, std::decay_t<Kernel>>{std::forward<Kernel>(kernel)};
}

namespace detail {

template <FixedString Chan, typename... Stages>
consteval std::size_t total_writers_for() noexcept {
    return (std::size_t{0} + ... + Stages::writes::template count_occurrences<Chan>());
}

template <typename WriteList, typename... AllStages>
struct CheckSingleWriter;

template <FixedString... Chans, typename... AllStages>
struct CheckSingleWriter<Writes<Chans...>, AllStages...> {
    static constexpr bool ok = ((total_writers_for<Chans, AllStages...>() <= 1) && ...);
};

} // namespace detail

/// Run a set of streaming stages with compile-time single-writer verification,
/// core pinning, and automatic `_mm_pause()` spin backoff.
template <typename... Stages>
void run_pipeline(std::atomic<bool>& stop_flag, Stages&&... stages) {
    static_assert((detail::CheckSingleWriter<typename std::decay_t<Stages>::writes,
                                             std::decay_t<Stages>...>::ok && ...),
                  "l01q::thread::run_pipeline: single-writer violation! Multiple stages write to the same channel");

    std::array<std::thread, sizeof...(Stages)> threads{};
    std::size_t idx = 0;

    auto launch = [&](auto&& st) {
        using S = std::decay_t<decltype(st)>;
        threads[idx++] = std::thread([&stop_flag, fn = std::forward<decltype(st)>(st).kernel]() mutable {
            pin_current_thread(S::core_id);
            while (!stop_flag.load(std::memory_order_relaxed)) {
                if (!fn()) {
                    l01q::lockfree::cpu_pause();
                }
            }
        });
    };

    (launch(std::forward<Stages>(stages)), ...);
    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
}

// -----------------------------------------------------------------------------
// Batch: Pre-pinned zero-mutex WorkerTeam with cache-line-isolated accumulators
// -----------------------------------------------------------------------------

template <std::size_t Cores>
class WorkerTeam {
    static_assert(Cores >= 1, "l01q::thread::WorkerTeam: Cores must be >= 1");

    struct alignas(cache_line_size) WorkerSlot {
        std::atomic<uint64_t> done_epoch{0};
    };

    alignas(cache_line_size) std::atomic<uint64_t> epoch_{0};
    alignas(cache_line_size) std::atomic<bool> shutdown_{false};

    // Active task dispatch descriptor (read-only by workers during an epoch)
    void (*task_fn_)(void*, std::size_t) noexcept = nullptr;
    void* task_ctx_ = nullptr;

    std::array<WorkerSlot, Cores> slots_{};
    std::array<std::thread, Cores> workers_{};

public:
    explicit WorkerTeam(int base_core = 0) {
        pin_current_thread(base_core);
        for (std::size_t w = 1; w < Cores; ++w) {
            workers_[w] = std::thread([this, w, core = base_core + static_cast<int>(w)]() {
                pin_current_thread(core);
                uint64_t seen_epoch = 0;
                while (true) {
                    uint64_t cur = epoch_.load(std::memory_order_acquire);
                    while (cur == seen_epoch) {
                        if (shutdown_.load(std::memory_order_relaxed)) return;
                        l01q::lockfree::cpu_pause();
                        cur = epoch_.load(std::memory_order_acquire);
                    }
                    seen_epoch = cur;
                    task_fn_(task_ctx_, w);
                    slots_[w].done_epoch.store(seen_epoch, std::memory_order_release);
                }
            });
        }
    }

    ~WorkerTeam() {
        shutdown_.store(true, std::memory_order_release);
        for (std::size_t w = 1; w < Cores; ++w) {
            if (workers_[w].joinable()) workers_[w].join();
        }
    }

    WorkerTeam(const WorkerTeam&) = delete;
    WorkerTeam& operator=(const WorkerTeam&) = delete;

    /// Parallel reduction over [0, end) using zero mutexes and cache-line-isolated accumulators.
    template <typename Acc, typename BodyFn, typename ReduceFn = std::plus<Acc>>
    [[nodiscard]] Acc parallel_reduce(
        std::size_t end, Acc init, BodyFn&& body, ReduceFn&& reduce = ReduceFn{}) noexcept {

        struct alignas(cache_line_size) PaddedAcc {
            Acc value;
        };

        struct Context {
            std::size_t end;
            Acc init;
            BodyFn* body;
            std::array<PaddedAcc, Cores> accs;
        };

        Context ctx{end, init, &body, {}};
        for (std::size_t w = 0; w < Cores; ++w) {
            ctx.accs[w].value = init;
        }

        auto trampoline = [](void* raw_ctx, std::size_t worker_id) noexcept {
            auto* c = static_cast<Context*>(raw_ctx);
            const std::size_t chunk = (c->end + Cores - 1) / Cores;
            const std::size_t start = worker_id * chunk;
            const std::size_t stop = (start + chunk < c->end) ? (start + chunk) : c->end;
            Acc local = c->init;
            for (std::size_t i = start; i < stop; ++i) {
                (*c->body)(i, local);
            }
            c->accs[worker_id].value = local;
        };

        task_fn_ = trampoline;
        task_ctx_ = &ctx;

        const uint64_t next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
        epoch_.store(next_epoch, std::memory_order_release);

        // Caller executes worker 0 directly (zero wakeup latency)
        trampoline(&ctx, 0);

        // Spin-wait for workers 1..Cores-1 with _mm_pause()
        for (std::size_t w = 1; w < Cores; ++w) {
            while (slots_[w].done_epoch.load(std::memory_order_acquire) != next_epoch) {
                l01q::lockfree::cpu_pause();
            }
        }

        Acc total = init;
        for (std::size_t w = 0; w < Cores; ++w) {
            total = reduce(total, ctx.accs[w].value);
        }
        return total;
    }
};

} // namespace l01q::thread
