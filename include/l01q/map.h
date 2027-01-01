#pragma once

#include <l01q/ring.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#elif defined(__ARM_FEATURE_CRC32) && defined(__aarch64__)
#include <arm_acle.h>
#endif

namespace l01q::map {

/// Fixed-size byte key usable in l01q::map::Map with hardware CRC32 hashing.
template <std::size_t N>
struct FixedBytes {
    std::array<uint8_t, N> bytes{};

    constexpr FixedBytes() noexcept = default;
    constexpr FixedBytes(const char (&s)[N + 1]) noexcept {
        for (std::size_t i = 0; i < N; ++i) bytes[i] = static_cast<uint8_t>(s[i]);
    }

    constexpr bool operator==(const FixedBytes&) const noexcept = default;
};

namespace detail {

/// Fibonacci hash for integral keys.
template <typename K>
requires std::is_integral_v<K>
[[gnu::always_inline]] inline uint64_t hash_key(K k) noexcept {
    constexpr uint64_t kFib64 = 11400714819323198485ULL; // 2^64 / phi
    return static_cast<uint64_t>(k) * kFib64;
}

/// Hardware CRC32 hash for fixed byte arrays (falls back to FNV-1a if SSE4.2 unavailable).
template <std::size_t N>
[[gnu::always_inline]] inline uint64_t hash_key(const FixedBytes<N>& fb) noexcept {
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    std::size_t i = 0;
    while (i + 8 <= N) {
        uint64_t w = 0;
        std::memcpy(&w, fb.bytes.data() + i, 8);
        h = _mm_crc32_u64(h, w);
        i += 8;
    }
    while (i < N) {
        h = _mm_crc32_u8(static_cast<uint32_t>(h), fb.bytes[i]);
        ++i;
    }
    return h * 11400714819323198485ULL;
#elif defined(__ARM_FEATURE_CRC32) && defined(__aarch64__)
    uint32_t h = 0x9e3779b9u;
    std::size_t i = 0;
    while (i + 8 <= N) {
        uint64_t w = 0;
        std::memcpy(&w, fb.bytes.data() + i, 8);
        h = __crc32cd(h, w);
        i += 8;
    }
    while (i < N) {
        h = __crc32cb(h, fb.bytes[i]);
        ++i;
    }
    return static_cast<uint64_t>(h) * 11400714819323198485ULL;
#else
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : fb.bytes) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
#endif
}

template <std::size_t N>
[[gnu::always_inline]] inline uint64_t hash_key(const std::array<uint8_t, N>& arr) noexcept {
    FixedBytes<N> fb;
    fb.bytes = arr;
    return hash_key(fb);
}

} // namespace detail

/// 64B-aligned flat open-addressing hash map (zero heap, branchless-safe find).
/// On lookup miss, `find(k)` binds `rec` to a static zero page so `r.field` never traps.
template <typename K, typename Rec, std::size_t Capacity>
class Map {
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity),
                  "l01q::map::Map: Capacity must be a power of 2 >= 2");
    static_assert(std::is_trivially_copyable_v<Rec>,
                  "l01q::map::Map: Rec must be trivially copyable");

    static constexpr std::size_t mask_ = Capacity - 1;
    static constexpr unsigned shift_ = 64U - static_cast<unsigned>(std::countr_zero(Capacity));

    struct Slot {
        K key{};
        Rec value{};
        uint8_t occupied = 0;
    };

    alignas(cache_line_size) std::array<Slot, Capacity> slots_{};
    std::size_t count_ = 0;

    static constexpr Rec kZeroPage{};

public:
    static constexpr std::size_t capacity = Capacity;

    struct FindResult {
        bool ok;
        const Rec& rec;
    };

    constexpr Map() noexcept = default;

    /// Insert or update a key/record pair. Returns false if table is full.
    bool insert(const K& key, const Rec& rec) noexcept {
        if (count_ >= Capacity - 1) return false;
        std::size_t idx = static_cast<std::size_t>(detail::hash_key(key) >> shift_) & mask_;
        for (std::size_t probe = 0; probe < Capacity; ++probe) {
            Slot& s = slots_[idx];
            if (!s.occupied) {
                s.key = key;
                s.value = rec;
                s.occupied = 1;
                ++count_;
                return true;
            }
            if (s.key == key) {
                s.value = rec;
                return true;
            }
            idx = (idx + 1) & mask_;
        }
        return false;
    }

    /// Branchless-safe lookup: on miss, `rec` refers to a valid zero-initialized page.
    [[gnu::always_inline]] [[nodiscard]] FindResult find(const K& key) const noexcept {
        std::size_t idx = static_cast<std::size_t>(detail::hash_key(key) >> shift_) & mask_;
        for (std::size_t probe = 0; probe < Capacity; ++probe) {
            const Slot& s = slots_[idx];
            if (!s.occupied) {
                return {false, kZeroPage};
            }
            if (s.key == key) {
                return {true, s.value};
            }
            idx = (idx + 1) & mask_;
        }
        return {false, kZeroPage};
    }

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
};

} // namespace l01q::map
