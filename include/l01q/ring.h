#pragma once

#include <l01q/magic_div.h>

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

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace l01q {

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

/// Structural compile-time configuration for l01q::Ring / l01q::DynamicRing (usable as a C++23 NTTP).
struct RingConfig {
    std::size_t    capacity       = 1024;
    std::size_t    pad_bytes      = spatial_prefetch_guard; // 64 or 128
    bool           inline_seq     = true;                   // 1-cache-line {seq, T} slot vs head/tail
    std::size_t    slot_align     = cache_line_size;        // 128, 64, or 0 (natural/dense)
    std::size_t    prefetch_dist  = 0;                      // L1d software prefetch lookahead (consumer)
    OverflowPolicy overflow       = OverflowPolicy::Reject;
    std::size_t    prod_pref_near = 0;                      // Producer near prefetchw (0 = use prefetch_dist)
    std::size_t    prod_pref_far  = 0;                      // Producer far  prefetchw (0 = disabled)
    bool           burst_prime    = false;                  // Prime t+1..t+prefetch_dist on burst start
    bool           hugepages      = false;                  // Try 2MB MAP_HUGETLB for DynamicRing >= 64KB
    bool           empty_lfence   = false;                  // Issue lfence on empty pop to prevent ROB load-queue flooding
    std::size_t    cons_pref_far  = 0;                      // Consumer far prefetcht0 lookahead (0 = disabled)
};

/// Hardware latency parameters used to derive optimal SPSC prefetch depths via Little's Law.
///
/// Burst latency model (open-loop bursts of position k = 0, 1, ...):
///   - Steady / burst head (k = 0):  L_steady = L_first = L_hop + L_harness
///   - Burst message k:              L(k)     ~ L_first + k * T_pop   (when L_hop is hidden)
///   - Mean / tail latency:          E[L]     ~ L_first + E[k] * T_pop
///
/// Optimal prefetch bounds (Little's Law):
///   1. Consumer lookahead D (prefetch_dist):
///        Lower bound (hide transfer miss):     D * T_pop  >= L_hop  => D >= ceil(L_hop / T_pop)
///        Upper bound (don't overtake writer):  D * T_push <= L_hop  => D <= floor(L_hop / T_push)
///      Values below D_lo stall every burst pop; values above D_hi steal unwritten slots into
///      Shared state on burst start and steady traffic, causing S->M stalls on the producer.
///   2. Producer near RFO lookahead P_near (prod_pref_near):
///        P_near >= ceil(L_rfo / T_push)  and  P_near > D  (disjoint from consumer +1..+D on steady)
///   3. Producer far RFO lookahead P_far (prod_pref_far):
///        P_far  ~  ceil(3 * L_rfo / T_push)  (covers worst-case L3/RFO jitter during long bursts)
/// Measured hardware/workload INPUTS to `RingPreset::FromLatencyModel(...)` (not derived constants).
/// Defaults are empirical AMD Zen 2 same-CCX (shared-L3) measurements for a 48B message workload;
/// pass your target CPU/topology's measured cycle counts (e.g., hop_cycles ~ 320, rfo_cycles ~ 300
/// for cross-CCX) when tuning for a different machine or workload.
struct RingLatencyModel {
    std::size_t hop_cycles  = 195; ///< Measured 1-way core-to-core transfer latency L_hop (steady - harness).
    std::size_t pop_cycles  = 55;  ///< Measured consumer L1-hit burst drain time T_pop (burst slope dL/dk).
    std::size_t push_cycles = 35;  ///< Measured producer L1-hit burst push time T_push.
    std::size_t rfo_cycles  = 150; ///< Measured producer S->M RFO latency L_rfo on slot reuse.
};

/// Curated compile-time presets for common HFT / systems workloads.
namespace RingPreset {

/// Derive a RingConfig directly from measured hardware latencies using the Little's Law bounds above.
consteval RingConfig FromLatencyModel(
    RingLatencyModel m,
    std::size_t cap = 1024,
    std::size_t slot_align = cache_line_size,
    bool hugepages = true,
    bool empty_lfence = true,
    OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    const std::size_t d_lo = (m.hop_cycles + m.pop_cycles - 1) / m.pop_cycles;
    const std::size_t d_hi = m.hop_cycles / m.push_cycles;
    const std::size_t d_opt = (d_hi >= d_lo) ? d_lo : (d_hi > 0 ? d_hi : 1);
    const std::size_t p_rfo = (m.rfo_cycles + m.push_cycles - 1) / m.push_cycles;
    const std::size_t p_near = (p_rfo > d_opt) ? p_rfo : (d_opt + 1);
    const std::size_t p_far = (3 * m.rfo_cycles + m.push_cycles - 1) / m.push_cycles;
    return RingConfig{cap, spatial_prefetch_guard, true, slot_align,
                      d_opt, ov, p_near, p_far, d_opt > 1, hugepages, empty_lfence, 0};
}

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

/// Cross-CCX / cross-die fabric-pipelined SPSC: 1-cache-line handoff, 128B stride,
/// dual-stage producer prefetchw (4, 20), and unrolled burst-priming consumer prefetcht0 (8)
/// sized by Little's Law to hide ~300-cycle Zen 2 Infinity Fabric latency.
consteval RingConfig CrossCCX(
    std::size_t cap = 1024, OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    return RingConfig{cap, spatial_prefetch_guard, true, spatial_prefetch_guard,
                      8, ov, 4, 20, true, false};
}

/// Same-CCX / shared-L3 burst-pipelined SPSC: 1-cache-line handoff, 64B slot stride
/// (half L2/TLB footprint), dual-stage producer prefetchw (3, 10), burst-priming
/// consumer prefetcht0 (3) sized for ~80-100 cycle shared-L3 latency, and 2MB hugepages.
consteval RingConfig SameCCX(
    std::size_t cap = 1024, OverflowPolicy ov = OverflowPolicy::Reject) noexcept {
    return RingConfig{cap, spatial_prefetch_guard, true, cache_line_size,
                      3, ov, 3, 10, true, true};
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
    static constexpr std::size_t kProdPrefNear =
        Cfg.prod_pref_near > 0 ? Cfg.prod_pref_near : Cfg.prefetch_dist;
    static constexpr std::size_t kProdPrefFar = Cfg.prod_pref_far;
    static constexpr bool kBurstPrime = Cfg.burst_prime && (Cfg.prefetch_dist > 1);

    struct alignas(kSlotAlign) Slot {
        std::atomic<uint64_t> seq{0};
        T payload{};
    };

    struct Empty {};

    // Producer-owned state (isolated on its own 128B-guarded region)
    alignas(kPad) std::atomic<uint64_t> head_{0};
    uint64_t cached_tail_{0};
    [[no_unique_address]] RingCursor<kCap> head_cur_{};
    std::atomic<uint64_t> latest_head_{0}; // Used by OverwriteOldest lap recovery
    std::atomic<uint64_t> dropped_{0};

    // Consumer-owned state (isolated on its own 128B-guarded region)
    alignas(kPad) std::atomic<uint64_t> tail_{0};
    [[no_unique_address]] std::conditional_t<kBurstPrime, bool, Empty> was_empty_{};
    [[no_unique_address]] RingCursor<kCap> tail_cur_{};
    std::atomic<uint64_t> lapped_{0};

    // Ring slots (isolated from head/tail)
    alignas(kPad) std::array<Slot, kCap> slots_{};

    [[gnu::always_inline]] void prefetch_prod(uint64_t idx, const RingCursor<kCap>& cur) const noexcept {
        if constexpr (kProdPrefNear > 0) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&slots_[cur.lookahead(idx, kProdPrefNear)], 1, 3);
#else
            (void)idx; (void)cur;
#endif
        }
        if constexpr (kProdPrefFar > 0 && kProdPrefFar != kProdPrefNear) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&slots_[cur.lookahead(idx, kProdPrefFar)], 1, 3);
#else
            (void)idx; (void)cur;
#endif
        }
    }

    template <std::size_t... Ds>
    [[gnu::always_inline]] void prefetch_cons_burst(
        uint64_t idx, const RingCursor<kCap>& cur, std::index_sequence<Ds...>) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        (__builtin_prefetch(&slots_[cur.lookahead(idx, Ds + 1)], 0, 3), ...);
#else
        (void)idx; (void)cur;
#endif
    }

    [[gnu::always_inline]] void prefetch_cons(uint64_t idx, const RingCursor<kCap>& cur) noexcept {
        if constexpr (kBurstPrime) {
            if (was_empty_) {
                was_empty_ = false;
                prefetch_cons_burst(idx, cur, std::make_index_sequence<Cfg.prefetch_dist>{});
            } else {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(&slots_[cur.lookahead(idx, Cfg.prefetch_dist)], 0, 3);
#else
                (void)idx; (void)cur;
#endif
            }
        } else if constexpr (Cfg.prefetch_dist > 0) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&slots_[cur.lookahead(idx, Cfg.prefetch_dist)], 0, 3);
#else
            (void)idx; (void)cur;
#endif
        }
    }

    /// Lossless push (Reject / SpinWait / DropNewest):
    /// 1-cache-line `{seq, T}` handoff + cached consumer `tail_` (zero slot reads on push).
    [[gnu::always_inline]] bool push_lossless(const T& value) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h - cached_tail_ >= kCap) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (h - cached_tail_ >= kCap) {
                if constexpr (Cfg.overflow == OverflowPolicy::SpinWait) {
                    AdaptiveSpinner spinner;
                    while (h - cached_tail_ >= kCap) {
                        spinner.spin_once();
                        cached_tail_ = tail_.load(std::memory_order_acquire);
                    }
                } else if constexpr (Cfg.overflow == OverflowPolicy::DropNewest) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    return false;
                } else {
                    return false; // Reject
                }
            }
        }

        prefetch_prod(h, head_cur_);
        Slot& slot = slots_[head_cur_.index(h)];
        slot.payload = value;
        slot.seq.store(h + 1, std::memory_order_release);
        head_cur_.advance_one();
        head_.store(h + 1, std::memory_order_relaxed);
        return true;
    }

    /// Lossy push (OverwriteOldest): per-slot seqlock, producer NEVER stalls.
    [[gnu::always_inline]] bool push_overwrite(const T& value) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        prefetch_prod(h, head_cur_);
        Slot& slot = slots_[head_cur_.index(h)];
        const uint64_t odd_seq = h * 2ULL + 1ULL;
        slot.seq.store(odd_seq, std::memory_order_release);
        std::atomic_signal_fence(std::memory_order_acq_rel);
        slot.payload = value;
        std::atomic_signal_fence(std::memory_order_acq_rel);
        slot.seq.store(odd_seq + 1ULL, std::memory_order_release);
        head_cur_.advance_one();
        head_.store(h + 1, std::memory_order_relaxed);
        latest_head_.store(h + 1, std::memory_order_release);
        return true;
    }

    /// Lossless pop: reads payload from the same cache line as `slot.seq` without
    /// writing back to the slot (eliminating consumer-side RFOs).
    [[gnu::always_inline]] bool pop_lossless(T& out) noexcept {
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const Slot& slot = slots_[tail_cur_.index(t)];
        if (slot.seq.load(std::memory_order_acquire) != t + 1) {
            if constexpr (kBurstPrime) {
                if (!was_empty_) was_empty_ = true;
            }
            return false;
        }
        prefetch_cons(t, tail_cur_);
        out = slot.payload;
        tail_cur_.advance_one();
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }

    /// Lossy pop (OverwriteOldest): detects producer lap & fast-forwards to freshest slot.
    [[gnu::always_inline]] bool pop_overwrite(T& out) noexcept {
        uint64_t t = tail_.load(std::memory_order_relaxed);
        while (true) {
            const uint64_t expected_even = t * 2ULL + 2ULL;
            const Slot& slot = slots_[tail_cur_.index(t)];
            const uint64_t s1 = slot.seq.load(std::memory_order_acquire);

            if (s1 < expected_even) {
                if constexpr (kBurstPrime) {
                    if (!was_empty_) was_empty_ = true;
                }
                return false; // Empty
            }

            if (s1 == expected_even) {
                std::atomic_signal_fence(std::memory_order_acquire);
                const T tmp = slot.payload;
                std::atomic_thread_fence(std::memory_order_acquire);
                const uint64_t s2 = slot.seq.load(std::memory_order_relaxed);
                if (s1 == s2) {
                    prefetch_cons(t, tail_cur_);
                    out = tmp;
                    tail_cur_.advance_one();
                    tail_.store(t + 1, std::memory_order_relaxed);
                    return true;
                }
            }

            // Producer lapped us: expunge stale backlog and jump to the freshest slot.
            const uint64_t latest = latest_head_.load(std::memory_order_acquire);
            const uint64_t fresh_tail = (latest > 0) ? (latest - 1) : t;
            const uint64_t skipped = (fresh_tail > t) ? (fresh_tail - t) : 1ULL;
            lapped_.fetch_add(skipped, std::memory_order_relaxed);
            t = fresh_tail;
            tail_.store(t, std::memory_order_relaxed);
            tail_cur_.sync_from(t);
            cpu_pause();
        }
    }

public:
    constexpr InlineSeqRing() noexcept {
        if constexpr (kBurstPrime) {
            was_empty_ = true;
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

    [[nodiscard]] std::size_t size() const noexcept {
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (h <= t) return 0;
        const uint64_t diff = h - t;
        return diff > kCap ? kCap : static_cast<std::size_t>(diff);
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
                  "l01q::Ring: OverflowPolicy::OverwriteOldest requires inline_seq = true");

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

    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t h = head_.load(std::memory_order_acquire);
        const std::size_t t = tail_.load(std::memory_order_acquire);
        if (h <= t) return 0;
        const std::size_t diff = h - t;
        return diff > kCap ? kCap : diff;
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept { return dropped_.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t lapped_count() const noexcept  { return 0; }
};

} // namespace detail

// =============================================================================
// 4. Unified Public Ring<T, ConfigOrCapacity>
// =============================================================================

/// Configurable, zero-heap, lock-free SPSC ring buffer.
/// Accepts either a plain power-of-2 capacity (`l01q::Ring<T, 1024>`) or a full
/// compile-time `RingConfig` / `RingPreset` (`l01q::Ring<T, l01q::RingPreset::UltraLowLatency(1024)>`).
template <typename T, auto ConfigOrCapacity>
class Ring {
    static constexpr RingConfig kCfg = detail::normalize_ring_config(ConfigOrCapacity);
    static_assert(kCfg.capacity >= 2,
                  "l01q::Ring: capacity must be >= 2");
    static_assert(std::is_trivially_copyable_v<T>,
                  "l01q::Ring: T must be trivially copyable");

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

    [[nodiscard]] std::size_t size() const noexcept       { return impl_.size(); }
    [[nodiscard]] uint64_t dropped_count() const noexcept { return impl_.dropped_count(); }
    [[nodiscard]] uint64_t lapped_count() const noexcept  { return impl_.lapped_count(); }
};

// =============================================================================
// 5. Runtime-Capacity 1-Cache-Line Hybrid SPSC Ring (DynamicRing)
// =============================================================================

/// Runtime power-of-2 capacity SPSC variant of l01q::Ring driven by RingConfig:
/// - Producer -> Consumer: 1-cache-line `{seq, T}` handoff (single fabric hop).
/// - Consumer -> Producer: cached `tail_` index (consumer never writes to slots,
///   eliminating consumer-side RFOs and producer-side Shared-to-Modified upgrades).
/// - Honors RingConfig::pad_bytes, slot_align, prefetch_dist, prod_pref_near,
///   prod_pref_far, burst_prime, and all lossless OverflowPolicy modes.
/// - Supports every power-of-2 capacity >= 1.
template <typename T, RingConfig Cfg = RingPreset::CrossCCX(0)>
class DynamicRing {
    static_assert(std::is_trivially_copyable_v<T>,
                  "l01q::DynamicRing: T must be trivially copyable");
    static_assert(Cfg.overflow != OverflowPolicy::OverwriteOldest,
                  "l01q::DynamicRing: OverwriteOldest is supported by compile-time l01q::Ring");

    static constexpr std::size_t kPad = detail::effective_align<Cfg.pad_bytes, cache_line_size>();
    static constexpr std::size_t kSlotAlign = detail::effective_align<Cfg.slot_align, alignof(T)>();
    static constexpr std::size_t kAllocAlign = std::max(kPad, kSlotAlign);
    static constexpr std::size_t kConsPrefNear = Cfg.prefetch_dist;
    static constexpr std::size_t kConsPrefFar  = Cfg.cons_pref_far;
    static constexpr std::size_t kProdPrefNear =
        Cfg.prod_pref_near > 0 ? Cfg.prod_pref_near : Cfg.prefetch_dist;
    static constexpr std::size_t kProdPrefFar = Cfg.prod_pref_far;
    static constexpr std::size_t kGuardSlots =
        std::max({kConsPrefNear, kConsPrefFar, kProdPrefNear, kProdPrefFar});

    struct alignas(kSlotAlign) Slot {
        std::atomic<uint64_t> seq{0};
        T payload{};
    };

    struct Empty {};

    // Producer-owned region (128B-guarded; 1-based head_ avoids +1 on seq store;
    // cached_limit_ = cached_tail + cap turns the full check into a single cmp;
    // direct pointer cursor eliminates mask/shift/add on the hot path).
    alignas(kPad) std::atomic<uint64_t> head_{1};
    uint64_t cached_limit_{1};
    Slot* prod_cur_{nullptr};
    Slot* prod_begin_{nullptr};
    Slot* prod_end_{nullptr};
    std::size_t prod_cap_{0};
    [[no_unique_address]] std::conditional_t<
        Cfg.overflow == OverflowPolicy::DropNewest, std::atomic<uint64_t>, Empty> dropped_{};

    // Consumer-owned region (128B-guarded; 1-based tail_ avoids +1 on seq compare;
    // direct pointer cursor minimizes empty-spin critical path).
    alignas(kPad) std::atomic<uint64_t> tail_{1};
    Slot* cons_cur_{nullptr};
    Slot* cons_begin_{nullptr};
    Slot* cons_end_{nullptr};
    [[no_unique_address]] std::conditional_t<
        Cfg.burst_prime && (kConsPrefNear > 1), bool, Empty> was_empty_{};

    // Backing allocation metadata (only touched in ctor/dtor).
    alignas(kPad) Slot* alloc_slots_{nullptr};
    std::size_t mmap_bytes_{0};

    template <std::size_t... Ds>
    [[gnu::always_inline]] static void prefetch_burst_slots(
        const Slot* cur, std::index_sequence<Ds...>) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        (__builtin_prefetch(cur + (Ds + 1), 0, 3), ...);
#else
        (void)cur;
#endif
    }

public:
    static constexpr RingConfig config = Cfg;

    explicit DynamicRing(std::size_t capacity) {
        const std::size_t cap = (capacity > 0 && std::has_single_bit(capacity))
            ? capacity : std::bit_ceil(capacity ? capacity : std::size_t(1));
        const std::size_t total_slots = cap + kGuardSlots;
        const std::size_t bytes = total_slots * sizeof(Slot);
        void* raw = nullptr;
#if defined(__linux__) && defined(MAP_HUGETLB)
        if constexpr (Cfg.hugepages) {
            constexpr std::size_t kHugePage = 2ULL * 1024ULL * 1024ULL;
            if (bytes >= 64ULL * 1024ULL) {
                const std::size_t map_len = (bytes + kHugePage - 1) & ~(kHugePage - 1);
                void* p = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
                if (p != MAP_FAILED) {
                    raw = p;
                    mmap_bytes_ = map_len;
                }
            }
        }
#endif
        if (!raw) {
            raw = ::operator new(bytes, std::align_val_t{kAllocAlign});
        }
        alloc_slots_ = static_cast<Slot*>(raw);
        for (std::size_t i = 0; i < total_slots; ++i) {
            new (&alloc_slots_[i]) Slot{};
        }
        cached_limit_ = 1 + cap;
        prod_cur_     = alloc_slots_;
        prod_begin_   = alloc_slots_;
        prod_end_     = alloc_slots_ + cap;
        prod_cap_     = cap;
        cons_cur_     = alloc_slots_;
        cons_begin_   = alloc_slots_;
        cons_end_     = alloc_slots_ + cap;
        if constexpr (Cfg.burst_prime && (kConsPrefNear > 1)) {
            was_empty_ = true;
        }
    }

    ~DynamicRing() {
        if (alloc_slots_) {
#if defined(__linux__)
            if (mmap_bytes_ > 0) {
                ::munmap(alloc_slots_, mmap_bytes_);
                return;
            }
#endif
            ::operator delete(alloc_slots_, std::align_val_t{kAllocAlign});
        }
    }

    DynamicRing(const DynamicRing&) = delete;
    DynamicRing& operator=(const DynamicRing&) = delete;

    [[gnu::always_inline]] bool try_push(const T& value) noexcept {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h >= cached_limit_) [[unlikely]] {
            cached_limit_ = tail_.load(std::memory_order_acquire) + prod_cap_;
            if (h >= cached_limit_) [[unlikely]] {
                if constexpr (Cfg.overflow == OverflowPolicy::SpinWait) {
                    AdaptiveSpinner spinner;
                    while (h >= cached_limit_) {
                        spinner.spin_once();
                        cached_limit_ = tail_.load(std::memory_order_acquire) + prod_cap_;
                    }
                } else if constexpr (Cfg.overflow == OverflowPolicy::DropNewest) {
                    dropped_.fetch_add(1, std::memory_order_relaxed);
                    return false;
                } else {
                    return false;
                }
            }
        }
        Slot* const cur = prod_cur_;
        cur->payload = value;
        cur->seq.store(h, std::memory_order_release);
        Slot* const next = cur + 1;
        prod_cur_ = (next == prod_end_) ? prod_begin_ : next;
        head_.store(h + 1, std::memory_order_relaxed);
        if constexpr (kProdPrefNear > 0) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(cur + kProdPrefNear, 1, 3);
#endif
        }
        if constexpr (kProdPrefFar > 0 && kProdPrefFar != kProdPrefNear) {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(cur + kProdPrefFar, 1, 3);
#endif
        }
        return true;
    }

    [[gnu::always_inline]] bool try_pop(T& out) noexcept {
        Slot* const cur = cons_cur_;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        if (cur->seq.load(std::memory_order_acquire) != t) {
            if constexpr (Cfg.burst_prime && (kConsPrefNear > 1)) {
                if (!was_empty_) [[unlikely]] was_empty_ = true;
            }
            if constexpr (Cfg.empty_lfence) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_lfence();
#endif
            }
            return false;
        }
        out = cur->payload;
        Slot* const next = cur + 1;
        cons_cur_ = (next == cons_end_) ? cons_begin_ : next;
        tail_.store(t + 1, std::memory_order_release);
        if constexpr (Cfg.burst_prime && (kConsPrefNear > 1)) {
            if (was_empty_) [[unlikely]] {
                was_empty_ = false;
                prefetch_burst_slots(cur, std::make_index_sequence<kConsPrefNear>{});
            } else {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(cur + kConsPrefNear, 0, 3);
#endif
            }
        } else {
            if constexpr (kConsPrefNear > 0) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(cur + kConsPrefNear, 0, 3);
#endif
            }
            if constexpr (kConsPrefFar > 0 && kConsPrefFar != kConsPrefNear) {
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(cur + kConsPrefFar, 0, 3);
#endif
            }
        }
        return true;
    }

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

    [[nodiscard]] std::size_t capacity() const noexcept { return prod_cap_; }

    [[nodiscard]] std::size_t size() const noexcept {
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (h <= t) return 0;
        const uint64_t diff = h - t;
        return diff > prod_cap_ ? prod_cap_ : static_cast<std::size_t>(diff);
    }

    [[nodiscard]] uint64_t dropped_count() const noexcept {
        if constexpr (Cfg.overflow == OverflowPolicy::DropNewest) {
            return dropped_.load(std::memory_order_relaxed);
        } else {
            return 0;
        }
    }

    [[nodiscard]] uint64_t lapped_count() const noexcept { return 0; }
};

} // namespace l01q
