#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace l01q::cal {

/// Serial date: days since 1970-01-01 (Unix epoch = 0, Thursday).
using date = uint32_t;

struct Ymd {
    int32_t year;
    uint32_t month;
    uint32_t day;
};

/// Howard Hinnant's branchless civil Y/M/D -> serial days since 1970-01-01.
[[nodiscard]] constexpr date make_date(int32_t y, uint32_t m, uint32_t d) noexcept {
    y -= (m <= 2) ? 1 : 0;
    const int32_t era = (y >= 0 ? y : y - 399) / 400;
    const uint32_t yoe = static_cast<uint32_t>(y - era * 400);
    const uint32_t doy = (153U * (m + (m > 2 ? static_cast<uint32_t>(-3) : 9U)) + 2U) / 5U + d - 1U;
    const uint32_t doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
    return static_cast<date>(era * 146097 + static_cast<int32_t>(doe) - 719468);
}

/// Howard Hinnant's branchless serial days since 1970-01-01 -> civil Y/M/D.
[[nodiscard]] constexpr Ymd to_ymd(date serial) noexcept {
    const int32_t z = static_cast<int32_t>(serial) + 719468;
    const int32_t era = (z >= 0 ? z : z - 146096) / 146097;
    const uint32_t doe = static_cast<uint32_t>(z - era * 146097);
    const uint32_t yoe = (doe - doe / 1460U + doe / 36524U - doe / 146096U) / 365U;
    int32_t y = static_cast<int32_t>(yoe) + era * 400;
    const uint32_t doy = doe - (365U * yoe + yoe / 4U - yoe / 100U);
    const uint32_t mp = (5U * doy + 2U) / 153U;
    const uint32_t d = doy - (153U * mp + 2U) / 5U + 1U;
    const uint32_t m = mp + (mp < 10U ? 3U : static_cast<uint32_t>(-9));
    y += (m <= 2U) ? 1 : 0;
    return {y, m, d};
}

/// Day of week: 0 = Sun, 1 = Mon, ..., 6 = Sat (1970-01-01 was Thursday = 4).
[[nodiscard]] constexpr uint32_t day_of_week(date d) noexcept {
    return (d + 4U) % 7U;
}

/// ACT/360 day-count fraction.
[[gnu::always_inline]] [[nodiscard]] constexpr double dcf_act360(date d1, date d2) noexcept {
    return static_cast<double>(static_cast<int64_t>(d2) - static_cast<int64_t>(d1)) / 360.0;
}

/// L1d-resident 1-bit/day business-day calendar (~4.6 KB bitset per century)
/// with O(1) prefix-sum + popcount `biz_days` and O(1) tzcnt `next_biz`.
template <std::size_t NumDays = 36600> // ~100 years from 1970-01-01
class Calendar {
    static constexpr std::size_t kNumWords = (NumDays + 63) / 64;

    alignas(64) std::array<uint64_t, kNumWords> biz_bits_{};
    alignas(64) std::array<uint32_t, kNumWords + 1> prefix_{};

    [[gnu::always_inline]] [[nodiscard]] constexpr uint32_t rank(date d) const noexcept {
        const std::size_t w = d >> 6;
        const unsigned b = d & 63U;
        const uint64_t mask = (1ULL << b) - 1ULL;
        return prefix_[w] + static_cast<uint32_t>(std::popcount(biz_bits_[w] & mask));
    }

public:
    static constexpr std::size_t bitset_bytes = sizeof(biz_bits_);

    constexpr Calendar() noexcept {
        // Initialize Mon..Fri as business days (bit = 1), Sat/Sun as 0.
        for (date d = 0; d < NumDays; ++d) {
            const uint32_t dow = day_of_week(d);
            if (dow >= 1 && dow <= 5) {
                biz_bits_[d >> 6] |= (1ULL << (d & 63U));
            }
        }
        build_index();
    }

    /// Mark a date as a holiday (non-business day). Call build_index() after batch edits.
    constexpr void add_holiday(date d) noexcept {
        if (d < NumDays) {
            biz_bits_[d >> 6] &= ~(1ULL << (d & 63U));
        }
    }

    /// Rebuild O(1) prefix-sum index after adding holidays.
    constexpr void build_index() noexcept {
        uint32_t acc = 0;
        for (std::size_t w = 0; w < kNumWords; ++w) {
            prefix_[w] = acc;
            acc += static_cast<uint32_t>(std::popcount(biz_bits_[w]));
        }
        prefix_[kNumWords] = acc;
    }

    /// O(1) business day test.
    [[gnu::always_inline]] [[nodiscard]] constexpr bool is_biz(date d) const noexcept {
        return (biz_bits_[d >> 6] >> (d & 63U)) & 1ULL;
    }

    /// O(1) business days in [d1, d2) via prefix-sum + hardware popcnt.
    [[gnu::always_inline]] [[nodiscard]] constexpr int32_t biz_days(date d1, date d2) const noexcept {
        return static_cast<int32_t>(rank(d2)) - static_cast<int32_t>(rank(d1));
    }

    /// O(1) next business day >= d using hardware tzcnt (std::countr_zero).
    [[gnu::always_inline]] [[nodiscard]] constexpr date next_biz(date d) const noexcept {
        std::size_t w = d >> 6;
        const unsigned b = d & 63U;
        uint64_t word = biz_bits_[w] & (~0ULL << b);
        while (word == 0 && ++w < kNumWords) {
            word = biz_bits_[w];
        }
        return static_cast<date>((w << 6) + static_cast<std::size_t>(std::countr_zero(word)));
    }

    /// O(1) previous business day <= d using hardware lzcnt (std::countl_zero).
    [[gnu::always_inline]] [[nodiscard]] constexpr date prev_biz(date d) const noexcept {
        std::size_t w = d >> 6;
        const unsigned b = d & 63U;
        const uint64_t mask = (b == 63U) ? ~0ULL : ((1ULL << (b + 1U)) - 1ULL);
        uint64_t word = biz_bits_[w] & mask;
        while (word == 0 && w > 0) {
            --w;
            word = biz_bits_[w];
        }
        return static_cast<date>((w << 6) + static_cast<std::size_t>(63 - std::countl_zero(word)));
    }

    /// Modified Following: next business day unless it crosses into the next month, then prev_biz.
    [[gnu::always_inline]] [[nodiscard]] constexpr date mod_following(date d) const noexcept {
        const date nb = next_biz(d);
        const auto ym_orig = to_ymd(d);
        const auto ym_next = to_ymd(nb);
        return (ym_next.month == ym_orig.month) ? nb : prev_biz(d);
    }
};

} // namespace l01q::cal
