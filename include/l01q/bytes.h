#pragma once

#include <l01q/magic_div.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace l01q::bytes {

/// SWAR 64-bit word-at-a-time byte search. Returns index in [pos, v.size()) or v.size() if not found.
[[gnu::always_inline]] inline std::size_t find_byte(
    std::span<const uint8_t> v, std::size_t pos, uint8_t byte) noexcept {
    const std::size_t n = v.size();
    const uint64_t pattern = static_cast<uint64_t>(byte) * 0x0101010101010101ULL;

    while (pos + 8 <= n) {
        uint64_t word = 0;
        std::memcpy(&word, v.data() + pos, 8);
        const uint64_t x = word ^ pattern;
        const uint64_t has_zero = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        if (has_zero != 0) {
            return pos + static_cast<std::size_t>(std::countr_zero(has_zero) >> 3);
        }
        pos += 8;
    }
    while (pos < n) {
        if (v[pos] == byte) return pos;
        ++pos;
    }
    return n;
}

/// Zero-allocation byte writer that fuses a running byte sum (e.g. FIX checksum) into every write.
class Writer {
    std::span<uint8_t> buf_;
    std::size_t offset_ = 0;
    uint32_t csum_ = 0;

public:
    constexpr Writer(std::span<uint8_t> mut_view, std::size_t offset = 0, uint32_t csum = 0) noexcept
        : buf_(mut_view), offset_(offset), csum_(csum) {}

    [[nodiscard]] constexpr std::size_t offset() const noexcept { return offset_; }
    [[nodiscard]] constexpr uint32_t csum() const noexcept { return csum_; }

    /// Emit a single byte with fused checksum.
    [[gnu::always_inline]] constexpr void emit_u8(uint8_t x) noexcept {
        buf_[offset_++] = x;
        csum_ += x;
    }

    /// Copy `len` bytes from `src` starting at `off`, fusing running byte sum.
    [[gnu::always_inline]] constexpr void copy_fixed(
        std::span<const uint8_t> src, std::size_t off, std::size_t len) noexcept {
        uint32_t sum = csum_;
        for (std::size_t i = 0; i < len; ++i) {
            const uint8_t b = src[off + i];
            buf_[offset_ + i] = b;
            sum += b;
        }
        offset_ += len;
        csum_ = sum;
    }

    /// Emit a compile-time string literal with fused checksum.
    template <std::size_t N>
    [[gnu::always_inline]] constexpr void emit_lit(const char (&lit)[N]) noexcept {
        constexpr std::size_t len = N - 1;
        uint32_t sum = csum_;
        for (std::size_t i = 0; i < len; ++i) {
            const uint8_t b = static_cast<uint8_t>(lit[i]);
            buf_[offset_ + i] = b;
            sum += b;
        }
        offset_ += len;
        csum_ = sum;
    }

    /// Emit unsigned 64-bit integer as ASCII decimal using magic-number division by 10.
    [[gnu::always_inline]] constexpr void emit_u64(uint64_t x) noexcept {
        constexpr auto div10 = MagicDiv64::make(10);
        std::array<uint8_t, 20> tmp{};
        std::size_t count = 0;
        do {
            const uint64_t q = div10.div(x);
            const uint64_t r = x - q * 10ULL;
            tmp[count++] = static_cast<uint8_t>('0' + r);
            x = q;
        } while (x != 0);

        uint32_t sum = csum_;
        for (std::size_t i = 0; i < count; ++i) {
            const uint8_t b = tmp[count - 1 - i];
            buf_[offset_ + i] = b;
            sum += b;
        }
        offset_ += count;
        csum_ = sum;
    }

    /// Emit unsigned 64-bit integer as fixed-width zero-padded N-digit ASCII decimal (magic div10).
    template <std::size_t Width>
    [[gnu::always_inline]] constexpr void emit_u64_padded(uint64_t x) noexcept {
        static_assert(Width >= 1 && Width <= 20, "l01q::bytes::Writer::emit_u64_padded: Width in 1..20");
        constexpr auto div10 = MagicDiv64::make(10);
        uint32_t sum = csum_;
        for (std::size_t i = Width; i-- > 0;) {
            const uint64_t q = div10.div(x);
            const uint64_t r = x - q * 10ULL;
            const uint8_t b = static_cast<uint8_t>('0' + r);
            buf_[offset_ + i] = b;
            sum += b;
            x = q;
        }
        offset_ += Width;
        csum_ = sum;
    }
};

} // namespace l01q::bytes
