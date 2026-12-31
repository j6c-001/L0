#pragma once

#include <l01q/ring.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace l01q::lockfree {

using l01q::cpu_pause;

/// Compile-time receipt proving that an SPSC endpoint called commit().
template <typename Endpoint>
struct CommitReceipt {
    using endpoint_type = Endpoint;
};

/// Combine receipts when a kernel uses multiple SPSC endpoints.
template <typename... Receipts>
struct CommitBundle {};

template <typename... Receipts>
[[nodiscard]] constexpr CommitBundle<Receipts...> commit_bundle(Receipts...) noexcept {
    return {};
}

/// Shared backing storage for an SPSC channel (64B-padded, zero heap).
template <typename T, std::size_t Capacity>
struct SpscChannel {
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity),
                  "l01q::lockfree::SpscChannel: Capacity must be power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "l01q::lockfree::SpscChannel: T must be trivially copyable");

    static constexpr std::size_t capacity = Capacity;
    static constexpr std::size_t mask = Capacity - 1;

    alignas(spatial_prefetch_guard) std::atomic<std::size_t> head{0};
    alignas(spatial_prefetch_guard) std::atomic<std::size_t> tail{0};
    alignas(spatial_prefetch_guard) std::array<T, Capacity> buffer{};

    SpscChannel() noexcept = default;
    SpscChannel(const SpscChannel&) = delete;
    SpscChannel& operator=(const SpscChannel&) = delete;
};

/// Producer endpoint for SpscChannel with cached shadow tail and staged commits.
template <typename T, std::size_t Capacity>
class spsc_tx {
    SpscChannel<T, Capacity>& ch_;
    alignas(cache_line_size) std::size_t staged_head_{0};
    std::size_t cached_tail_{0};

public:
    using value_type = T;
    static constexpr std::size_t capacity = Capacity;

    explicit spsc_tx(SpscChannel<T, Capacity>& ch) noexcept
        : ch_(ch),
          staged_head_(ch.head.load(std::memory_order_relaxed)),
          cached_tail_(ch.tail.load(std::memory_order_acquire)) {}

    [[gnu::always_inline]] bool has_space() noexcept {
        if (staged_head_ - cached_tail_ >= Capacity) {
            cached_tail_ = ch_.tail.load(std::memory_order_acquire);
            return (staged_head_ - cached_tail_) < Capacity;
        }
        return true;
    }

    /// Stage a value into the ring without publishing yet (requires commit()).
    [[gnu::always_inline]] bool stage(const T& v) noexcept {
        if (!has_space()) return false;
        ch_.buffer[staged_head_ & SpscChannel<T, Capacity>::mask] = v;
        ++staged_head_;
        return true;
    }

    /// Branchless conditional stage: writes slot and advances head only if `cond` is true.
    [[gnu::always_inline]] bool stage_if(bool cond, const T& v) noexcept {
        if (!has_space()) return false;
        ch_.buffer[staged_head_ & SpscChannel<T, Capacity>::mask] = v;
        staged_head_ += static_cast<std::size_t>(cond);
        return cond;
    }

    /// Publish all staged writes with release ordering.
    [[gnu::always_inline]] [[nodiscard]] CommitReceipt<spsc_tx> commit() noexcept {
        ch_.head.store(staged_head_, std::memory_order_release);
        return {};
    }
};

/// Consumer endpoint for SpscChannel with cached shadow head and staged commits.
template <typename T, std::size_t Capacity>
class spsc_rx {
    SpscChannel<T, Capacity>& ch_;
    alignas(cache_line_size) std::size_t staged_tail_{0};
    std::size_t cached_head_{0};

public:
    using value_type = T;
    static constexpr std::size_t capacity = Capacity;

    explicit spsc_rx(SpscChannel<T, Capacity>& ch) noexcept
        : ch_(ch),
          staged_tail_(ch.tail.load(std::memory_order_relaxed)),
          cached_head_(ch.head.load(std::memory_order_acquire)) {}

    struct PopResult {
        bool ok;
        T value;
    };

    /// Attempt to pop next element (call commit() to release slot back to producer).
    [[gnu::always_inline]] PopResult try_pop() noexcept {
        if (staged_tail_ == cached_head_) {
            cached_head_ = ch_.head.load(std::memory_order_acquire);
            if (staged_tail_ == cached_head_) {
                return {false, T{}};
            }
        }
        const T v = ch_.buffer[staged_tail_ & SpscChannel<T, Capacity>::mask];
        ++staged_tail_;
        return {true, v};
    }

    /// Publish consumed tail index with release ordering.
    [[gnu::always_inline]] [[nodiscard]] CommitReceipt<spsc_rx> commit() noexcept {
        ch_.tail.store(staged_tail_, std::memory_order_release);
        return {};
    }
};

/// Static verification helper: ensures a kernel using SPSC endpoints returns CommitReceipt(s)
/// for every spsc_tx / spsc_rx passed to it; otherwise compilation fails.
namespace detail {
template <typename T>
struct is_spsc_endpoint : std::false_type {};
template <typename T, std::size_t C>
struct is_spsc_endpoint<spsc_tx<T, C>> : std::true_type {};
template <typename T, std::size_t C>
struct is_spsc_endpoint<spsc_rx<T, C>> : std::true_type {};

template <typename Target, typename Result>
struct receipt_contains : std::false_type {};

template <typename Target>
struct receipt_contains<Target, CommitReceipt<Target>> : std::true_type {};

template <typename Target, typename... Rs>
struct receipt_contains<Target, CommitBundle<Rs...>>
    : std::bool_constant<(receipt_contains<Target, Rs>::value || ...)> {};

template <typename Result, typename Endpoint>
constexpr bool check_endpoint_committed() {
    using Clean = std::remove_cvref_t<Endpoint>;
    if constexpr (is_spsc_endpoint<Clean>::value) {
        return receipt_contains<Clean, Result>::value;
    } else {
        return true;
    }
}
} // namespace detail

/// Execute a kernel with compile-time verification that every spsc_tx/spsc_rx calls commit().
template <typename Kernel, typename... Args>
[[gnu::always_inline]] inline void run_checked_kernel(Kernel&& kernel, Args&&... args) noexcept {
    using Ret = std::invoke_result_t<Kernel, Args...>;
    static_assert((detail::check_endpoint_committed<Ret, Args>() && ...),
                  "l01q::lockfree: every spsc_tx and spsc_rx used in a kernel MUST call commit()");
    (void)kernel(std::forward<Args>(args)...);
}

/// Backing storage for a 64B-padded lock-free SeqLock (single-writer, multi-reader).
template <typename T>
struct SeqLock {
    static_assert(std::is_trivially_copyable_v<T>,
                  "l01q::lockfree::SeqLock: T must be trivially copyable");

    alignas(spatial_prefetch_guard) std::atomic<uint64_t> seq{0};
    alignas(spatial_prefetch_guard) T payload{};

    SeqLock() noexcept = default;
    SeqLock(const SeqLock&) = delete;
    SeqLock& operator=(const SeqLock&) = delete;
};

template <typename T>
class seqlock_tx {
    SeqLock<T>& sq_;

public:
    using value_type = T;
    explicit seqlock_tx(SeqLock<T>& sq) noexcept : sq_(sq) {}

    [[gnu::always_inline]] void write(const T& v) noexcept {
        const uint64_t s = sq_.seq.load(std::memory_order_relaxed);
        sq_.seq.store(s + 1, std::memory_order_release); // odd = write in progress
        std::atomic_signal_fence(std::memory_order_acq_rel);
        sq_.payload = v;
        std::atomic_signal_fence(std::memory_order_acq_rel);
        sq_.seq.store(s + 2, std::memory_order_release); // even = stable
    }
};

template <typename T>
class seqlock_rx {
    const SeqLock<T>& sq_;

public:
    using value_type = T;
    explicit seqlock_rx(const SeqLock<T>& sq) noexcept : sq_(sq) {}

    [[gnu::always_inline]] T read() const noexcept {
        T out{};
        while (true) {
            const uint64_t s1 = sq_.seq.load(std::memory_order_acquire);
            if (s1 & 1ULL) {
                cpu_pause();
                continue;
            }
            std::atomic_signal_fence(std::memory_order_acquire);
            out = sq_.payload;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = sq_.seq.load(std::memory_order_relaxed);
            if (s1 == s2) {
                return out;
            }
            cpu_pause();
        }
    }
};

} // namespace l01q::lockfree
