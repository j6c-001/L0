#pragma once

#include <l0/magic_div.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace l0 {

// =============================================================================
// 1. Hardware Constants & Adaptive Spin Backoff
// =============================================================================

/// Single L1/L2 cache line size on x86-64 / ARM64.
inline constexpr std::size_t cache_line_size = 64;

/// Two cache lines (128B) to prevent Intel/AMD L2 adjacent-line spatial prefetcher false sharing.
inline constexpr std::size_t spatial_prefetch_guard = 128;

[[gnu::always_inline]] inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

/// Lightweight adaptive spinner: hot single-pause for immediate wake-up,
/// scaling pause bursts under sustained idle to avoid pipeline clears.
class AdaptiveSpinner {
    uint32_t count_ = 0;

public:
    [[gnu::always_inline]] void spin_once() noexcept {
        if (count_ < 16) {
            cpu_pause();
            ++count_;
        } else {
            for (int i = 0; i < 4; ++i) cpu_pause();
        }
    }

    [[gnu::always_inline]] void reset() noexcept { count_ = 0; }
};

// =============================================================================
// 2. Compile-Time Ring Configuration & Presets
// =============================================================================

/// Overload behavior when the producer encounters a full ring.
enum class OverflowPolicy : uint8_t {
    Reject,          ///< Non-blocking: return false immediately (explicit backpressure).
    SpinWait,        ///< Lossless: spin with adaptive backoff until a slot frees up.
    DropNewest,      ///< Load-shedding: drop incoming item, increment dropped_count(), return false.
    OverwriteOldest  ///< Lossy (expunge stale): never stall producer; consumer detects lap & jumps to freshest.
};

/// Structural compile-time configuration for l0::Ring (usable as a C++23 NTTP).
struct RingConfig {
    std::size_t    capacity      = 1024;
    std::size_t    pad_bytes     = spatial_prefetch_guard; // 64 or 128
    bool           inline_seq    = true;                   // 1-cache-line {seq, T} slot vs head/tail
    std::size_t    slot_align    = cache_line_size;        // 128, 64, or 0 (natural/dense)
    std::size_t    prefetch_dist = 0;                      // L1d software prefetch lookahead
    OverflowPolicy overflow      = OverflowPolicy::Reject;
};

/// Curated compile-time presets for common HFT / systems workloads.
namespace RingPreset {

/// Minimum 1-way cross-core RTT: 1 cache line per hop, 128B slot stride (zero prefetcher bounce).
consteval RingConfig UltraLowLatency(
    std::size_t cap = 1024, OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    return RingConfig{cap, spatial_prefetch_guard, true, spatial_prefetch_guard, 0, ov};
}

/// 1-cache-line latency with half the memory footprint (64B slot stride).
consteval RingConfig Balanced(
    std::size_t cap = 1024, OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    return RingConfig{cap, spatial_prefetch_guard, true, cache_line_size, 0, ov};
}

/// Maximum sustained burst bandwidth: dense buffer packing + bulk spans + L1d prefetching.
consteval RingConfig MaxThroughput(
    std::size_t cap = 4096, OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    return RingConfig{cap, spatial_prefetch_guard, false, 0, 8, ov};
}

} // namespace RingPreset

namespace detail {

template <typename V>
consteval RingConfig normalize_ring_config(V v) noexcept {
    if constexpr (std::is_same_v<std::remove_cvref_t<V>, RingConfig>) {
        return v;
    } else {
        return RingPreset::Balanced(static_cast<std::size_t>(v));
    }
}

template <std::size_t Requested, std::size_t Natural>
consteval std::size_t effective_align() noexcept {
    return Requested > Natural ? Requested : Natural;
}

/// Zero-overhead index cursor:
/// - Power-of-2 capacity: stateless, lowers to 1-cycle `seq & (Cap - 1)`.
/// - Arbitrary capacity:  branchless `cmp + cmove` wrap (+ MagicDiv64 on arbitrary lap jumps).
template <std::size_t Cap>
class RingCursor {
    static constexpr bool kIsPow2 = std::has_single_bit(Cap);
    static constexpr std::size_t kMask = Cap - 1;

    struct Empty {};
    [[no_unique_address]] std::conditional_t<kIsPow2, Empty, std::size_t> pos_{};

public:
    constexpr RingCursor() noexcept = default;

    [[gnu::always_inline]] [[nodiscard]] constexpr std::size_t index(uint64_t seq) const noexcept {
        if constexpr (kIsPow2) {
            return static_cast<std::size_t>(seq) & kMask;
        } else {
            return pos_;
        }
    }

    [[gnu::always_inline]] constexpr void advance_one() noexcept {
        if constexpr (!kIsPow2) {
            const std::size_t next = pos_ + 1;
            pos_ = (next == Cap) ? 0 : next;
        }
    }

    /// Advance by `n` (requires `n <= Cap - pos_`, as guaranteed by contiguous bulk spans).
    [[gnu::always_inline]] constexpr void advance(std::size_t n) noexcept {
        if constexpr (!kIsPow2) {
            const std::size_t next = pos_ + n;
            pos_ = (next >= Cap) ? (next - Cap) : next;
        }
    }

    /// Resync cursor after an arbitrary jump (e.g., OverwriteOldest lap recovery) using MagicDiv64.
    [[gnu::always_inline]] constexpr void sync_from(uint64_t seq) noexcept {
        if constexpr (!kIsPow2) {
            constexpr auto kMagic = MagicDiv64::make(Cap);
            pos_ = static_cast<std::size_t>(kMagic.mod(seq));
        }
    }

    [[gnu::always_inline]] [[nodiscard]] constexpr std::size_t lookahead(
        uint64_t seq, std::size_t dist) const noexcept {
        if constexpr (kIsPow2) {
            return static_cast<std::size_t>(seq + dist) & kMask;
        } else if (dist < Cap) {
            const std::size_t next = pos_ + dist;
            return (next >= Cap) ? (next - Cap) : next;
        } else {
            constexpr auto kMagic = MagicDiv64::make(Cap);
            return static_cast<std::size_t>(kMagic.mod(seq + dist));
        }
    }
};

// =============================================================================
// 3A. Storage Backend: 1-Cache-Line Inline-Sequence Ring (Lossless & OverwriteOldest)
// =============================================================================

template <typename T, RingConfig Cfg>
class InlineSeqRing {
    static constexpr std::size_t kCap  = Cfg.capacity;
    static constexpr std::size_t kPad  = effective_align<Cfg.pad_bytes, cache_line_size>();
    static constexpr std::size_t kSlotAlign = effective_align<Cfg.slot_align, alignof(T)>();

    struct alignas(kSlotAlign) Slot {
        std::atomic<uint64_t> seq{0};
        T payload{};
    };

    // Producer-owned state (isolated on its own 128B-guarded region)
    alignas(kPad) uint64_t head_{0};
    [[no_unique_address]] RingCursor<kCap> head_cur_{};
    std::atomic<uint64_t> latest_head_{0}; // Used by OverwriteOldest lap recovery
    std::atomic<uint64_t> dropped_{0};

    // Consumer-owned state (isolated on its own 128B-guarded region)
    alignas(kPad) uint64_t tail_{0};
    [[no_unique_address]] RingCursor<kCap> tail_cur_{};
    std::atomic<uint64_t> lapped_{0};

    // Ring slots (isolated from head/tail)
    alignas(kPad) std::array<Slot, kCap> slots_{};

    [[gnu::always_inline]] void prefetch_slot(uint64_t idx, const RingCursor<kCap>& cur, int rw) const noexcept {
        if constexpr (Cfg.prefetch_dist > 0) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&slots_[cur.lookahead(idx, Cfg.prefetch_dist)], rw, 3);
#else
            (void)idx; (void)cur; (void)rw;
#endif
        }
    }

    /// Lossless push (Reject / SpinWait / DropNewest): 1-cache-line Vyukov protocol.
    [[gnu::always_inline]] bool push_lossless(const T& value) noexcept {
        Slot& slot = slots_[head_cur_.index(head_)];
        if (slot.seq.load(std::memory_order_acquire) != head_) {
            if constexpr (Cfg.overflow == OverflowPolicy::SpinWait) {
                AdaptiveSpinner spinner;
                while (slot.seq.load(std::memory_order_acquire) != head_) {
                    spinner.spin_once();
                }
            } else if constexpr (Cfg.overflow == OverflowPolicy::DropNewest) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            } else {
                return false; // Reject
            }
        }

        slot.payload = value;
        slot.seq.store(head_ + 1, std::memory_order_release);
        ++head_;
        head_cur_.advance_one();
        prefetch_slot(head_, head_cur_, 1);
        return true;
    }

    /// Lossy push (OverwriteOldest): per-slot seqlock, producer NEVER stalls.
    [[gnu::always_inline]] bool push_overwrite(const T& value) noexcept {
        Slot& slot = slots_[head_cur_.index(head_)];
        const uint64_t odd_seq = head_ * 2ULL + 1ULL;
        slot.seq.store(odd_seq, std::memory_order_release);
        std::atomic_signal_fence(std::memory_order_acq_rel);
        slot.payload = value;
        std::atomic_signal_fence(std::memory_order_acq_rel);
        slot.seq.store(odd_seq + 1ULL, std::memory_order_release);
        ++head_;
        head_cur_.advance_one();
        latest_head_.store(head_, std::memory_order_release);
        prefetch_slot(head_, head_cur_, 1);
        return true;
    }

    /// Lossless pop: reads payload from the same 64B cache line as `slot.seq`.
    [[gnu::always_inline]] bool pop_lossless(T& out) noexcept {
        Slot& slot = slots_[tail_cur_.index(tail_)];
        if (slot.seq.load(std::memory_order_acquire) != tail_ + 1) {
            return false;
        }
        out = slot.payload;
        slot.seq.store(tail_ + kCap, std::memory_order_release);
        ++tail_;
        tail_cur_.advance_one();
        prefetch_slot(tail_, tail_cur_, 0);
        return true;
    }

    /// Lossy pop (OverwriteOldest): detects producer lap & fast-forwards to freshest slot.
    [[gnu::always_inline]] bool pop_overwrite(T& out) noexcept {
        while (true) {
            const uint64_t expected_even = tail_ * 2ULL + 2ULL;
            Slot& slot = slots_[tail_cur_.index(tail_)];
            const uint64_t s1 = slot.seq.load(std::memory_order_acquire);

            if (s1 < expected_even) {
                return false; // Empty
            }

            if (s1 == expected_even) {
                std::atomic_signal_fence(std::memory_order_acquire);
                const T tmp = slot.payload;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint64_t s2 = slot.seq.load(std::memory_order_relaxed);
                if (s1 == s2) {
                    out = tmp;
                    ++tail_;
                    tail_cur_.advance_one();
                    prefetch_slot(tail_, tail_cur_, 0);
                    return true;
                }
            }

            // Producer lapped us: expunge stale backlog and jump to the freshest slot.
            const uint64_t latest = latest_head_.load(std::memory_order_acquire);
            const uint64_t fresh_tail = (latest > 0) ? (latest - 1) : tail_;
            const uint64_t skipped = (fresh_tail > tail_) ? (fresh_tail - tail_) : 1ULL;
            lapped_.fetch_add(skipped, std::memory_order_relaxed);
            tail_ = fresh_tail;
            tail_cur_.sync_from(tail_);
            cpu_pause();
        }
    }

public:
    constexpr InlineSeqRing() noexcept {
        if constexpr (Cfg.overflow != OverflowPolicy::OverwriteOldest) {
            for (std::size_t i = 0; i < kCap; ++i) {
                slots_[i].seq.store(static_cast<uint64_t>(i), std::memory_order_relaxed);
            }
        }
    }

    [[gnu::always_inline]] bool try_push(const T& value) noexcept {
        if constexpr (Cfg.overflow == OverflowPolicy::OverwriteOldest) {
            return push_overwrite(value);
        } else {
            return push_lossless(value);
        }
    }

    [[gnu::always_inline]] bool try_pop(T& out) noexcept {
        if constexpr (Cfg.overflow == OverflowPolicy::OverwriteOldest) {
            return pop_overwrite(out);
        } else {
            return pop_lossless(out);
        }
    }

    /// Runtime load-adaptive drain: pops up to `max_batch` immediately ready items.
    template <typename Fn>
    [[gnu::always_inline]] std::size_t drain(std::size_t max_batch, Fn&& fn) noexcept {
        std::size_t count = 0;
        T item{};
        while (count < max_batch && try_pop(item)) {
            fn(item);
            ++count;
        }
        return count;
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t lapped_count() const noexcept  { return lapped_.load(std::memory_order_relaxed); }
};

// =============================================================================
// 3B. Storage Backend: 128B-Padded Dense Index Ring (Zero-Copy Bulk Batches)
// =============================================================================

template <typename T, RingConfig Cfg>
class DenseIndexRing {
    static_assert(Cfg.overflow != OverflowPolicy::OverwriteOldest,
                  "l0::Ring: OverflowPolicy::OverwriteOldest requires inline_seq = true");

    static constexpr std::size_t kCap  = Cfg.capacity;
    static constexpr std::size_t kPad  = effective_align<Cfg.pad_bytes, cache_line_size>();

    // Producer-owned region
    alignas(kPad) std::atomic<std::size_t> head_{0};
    std::size_t cached_tail_{0};
    [[no_unique_address]] RingCursor<kCap> head_cur_{};
    std::atomic<uint64_t> dropped_{0};

    // Consumer-owned region
    alignas(kPad) std::atomic<std::size_t> tail_{0};
    std::size_t cached_head_{0};
    [[no_unique_address]] RingCursor<kCap> tail_cur_{};

    // Dense contiguous data buffer
    alignas(kPad) std::array<T, kCap> buffer_{};

    [[gnu::always_inline]] void prefetch_idx(std::size_t idx, const RingCursor<kCap>& cur, int rw) const noexcept {
        if constexpr (Cfg.prefetch_dist > 0) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&buffer_[cur.lookahead(idx, Cfg.prefetch_dist)], rw, 3);
#else
            (void)idx; (void)cur; (void)rw;
#endif
        }
    }

public:
    constexpr DenseIndexRing() noexcept = default;

    /// Zero-copy batch claim: returns a contiguous writable span up to `max_n` elements.
    [[gnu::always_inline]] std::span<T> claim_batch(std::size_t max_n) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        std::size_t free_slots = kCap - (head - cached_tail_);
        if (free_slots == 0) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            free_slots = kCap - (head - cached_tail_);
            if (free_slots == 0) return {};
        }
        const std::size_t pos = head_cur_.index(head);
        const std::size_t contiguous = kCap - pos;
        const std::size_t n = std::min({max_n, free_slots, contiguous});
        return {&buffer_[pos], n};
    }

    /// Publish `n` elements written into the span returned by `claim_batch`.
    [[gnu::always_inline]] void publish(std::size_t n) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        head_cur_.advance(n);
        head_.store(head + n, std::memory_order_release);
    }

    /// Zero-copy batch peek: returns a contiguous readable span up to `max_n` elements.
    [[gnu::always_inline]] std::span<const T> peek_batch(std::size_t max_n) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        std::size_t avail = cached_head_ - tail;
        if (avail == 0) {
            cached_head_ = head_.load(std::memory_order_acquire);
            avail = cached_head_ - tail;
            if (avail == 0) return {};
        }
        const std::size_t pos = tail_cur_.index(tail);
        const std::size_t contiguous = kCap - pos;
        const std::size_t n = std::min({max_n, avail, contiguous});
        prefetch_idx(tail, tail_cur_, 0);
        return {&buffer_[pos], n};
    }

    /// Release `n` elements read from `peek_batch` with a single coalesced release store.
    [[gnu::always_inline]] void consume(std::size_t n) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        tail_cur_.advance(n);
        tail_.store(tail + n, std::memory_order_release);
    }

    [[gnu::always_inline]] bool try_push(const T& value) noexcept {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        const std::size_t next_head = head + 1;

        if (next_head - cached_tail_ > kCap) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (next_head - cached_tail_ > kCap) {
                if constexpr (Cfg.overflow == OverflowPolicy::SpinWait) {
                    AdaptiveSpinner spinner;
                    while (next_head - cached_tail_ > kCap) {
                        spinner.spin_once();
                        cached_tail_ = tail_.load(std::memory_order_acquire);
                    }
                } else if constexpr (Cfg.overflow == OverflowPolicy::DropNewest) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    return false;
                } else {
                    return false;
                }
            }
        }

        buffer_[head_cur_.index(head)] = value;
        head_cur_.advance_one();
        head_.store(next_head, std::memory_order_release);
        prefetch_idx(next_head, head_cur_, 1);
        return true;
    }

    [[gnu::always_inline]] bool try_pop(T& out) noexcept {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == cached_head_) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (tail == cached_head_) return false;
        }
        out = buffer_[tail_cur_.index(tail)];
        tail_cur_.advance_one();
        tail_.store(tail + 1, std::memory_order_release);
        prefetch_idx(tail + 1, tail_cur_, 0);
        return true;
    }

    /// Runtime load-adaptive drain: processes up to `max_batch` items with a SINGLE tail commit!
    template <typename Fn>
    [[gnu::always_inline]] std::size_t drain(std::size_t max_batch, Fn&& fn) noexcept {
        std::size_t total = 0;
        while (total < max_batch) {
            auto batch = peek_batch(max_batch - total);
            if (batch.empty()) break;
            for (const T& item : batch) {
                fn(item);
            }
            consume(batch.size());
            total += batch.size();
        }
        return total;
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t lapped_count() const noexcept  { return 0; }
};

} // namespace detail

// =============================================================================
// 4. Unified Public Ring<T, ConfigOrCapacity>
// =============================================================================

/// Configurable, zero-heap, lock-free SPSC ring buffer.
/// Accepts either a plain power-of-2 capacity (`l0::Ring<T, 1024>`) or a full
/// compile-time `RingConfig` / `RingPreset` (`l0::Ring<T, l0::RingPreset::UltraLowLatency(1024)>`).
template <typename T, auto ConfigOrCapacity>
class Ring {
    static constexpr RingConfig kCfg = detail::normalize_ring_config(ConfigOrCapacity);
    static_assert(kCfg.capacity >= 2,
                  "l0::Ring: capacity must be >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "l0::Ring: T must be trivially copyable");

    using Impl = std::conditional_t<
        kCfg.inline_seq,
        detail::InlineSeqRing<T, kCfg>,
        detail::DenseIndexRing<T, kCfg>>;

    Impl impl_{};

public:
    static constexpr RingConfig  config   = kCfg;
    static constexpr std::size_t capacity = kCfg.capacity;

    constexpr Ring() noexcept = default;
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;

    [[gnu::always_inline]] bool try_push(const T& value) noexcept { return impl_.try_push(value); }
    [[gnu::always_inline]] bool try_pop(T& out) noexcept          { return impl_.try_pop(out); }

    /// Runtime load-adaptive burst drain (coalesces tail publication under load).
    template <typename Fn>
    [[gnu::always_inline]] std::size_t drain(std::size_t max_batch, Fn&& fn) noexcept {
        return impl_.drain(max_batch, std::forward<Fn>(fn));
    }

    // Zero-copy bulk span API (available when inline_seq == false / MaxThroughput preset)
    [[gnu::always_inline]] std::span<T> claim_batch(std::size_t max_n) noexcept
    requires (!kCfg.inline_seq) {
        return impl_.claim_batch(max_n);
    }

    [[gnu::always_inline]] void publish(std::size_t n) noexcept
    requires (!kCfg.inline_seq) {
        impl_.publish(n);
    }

    [[gnu::always_inline]] std::span<const T> peek_batch(std::size_t max_n) noexcept
    requires (!kCfg.inline_seq) {
        return impl_.peek_batch(max_n);
    }

    [[gnu::always_inline]] void consume(std::size_t n) noexcept
    requires (!kCfg.inline_seq) {
        impl_.consume(n);
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept { return impl_.dropped_count(); }
    [[nodiscard]] uint64_t lapped_count() const noexcept  { return impl_.lapped_count(); }
};

} // namespace l0
