#pragma once

#include <l01q/fixed_string.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__BMI__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

namespace l01q::bits {

/// Compile-time bitfield descriptor: field name + bit width.
template <FixedString Name, std::size_t Width>
struct BitSpec {
    static constexpr auto name = Name;
    static constexpr std::size_t width = Width;
    static_assert(Width > 0, "l01q::bits::BitSpec: field width must be > 0");
};

/// Packed bitfield over uint32_t or uint64_t with compile-time overflow checks.
/// Reads lower to shift/mask or x86 BMI `bextr` when compiled with -mbmi.
template <typename StorageT, typename... Specs>
class BitField {
    static_assert(std::is_same_v<StorageT, uint32_t> || std::is_same_v<StorageT, uint64_t>,
                  "l01q::bits::BitField: backing type must be uint32_t or uint64_t");

    static constexpr std::size_t storage_bits = sizeof(StorageT) * 8;
    static constexpr std::size_t total_bits = (0 + ... + Specs::width);
    static_assert(total_bits <= storage_bits,
                  "l01q::bits::BitField: total field width overflows backing storage type");

    struct Layout {
        std::size_t offset = 0;
        std::size_t width = 0;
        bool found = false;
    };

    template <FixedString Name>
    static consteval Layout find_layout() {
        Layout res{};
        std::size_t cur_offset = 0;
        auto check = [&](auto tag) {
            using S = decltype(tag);
            if (S::name == Name) {
                res = {cur_offset, S::width, true};
            }
            cur_offset += S::width;
        };
        (check(Specs{}), ...);
        if (!res.found) {
            throw "l01q::bits::BitField: unknown field name";
        }
        return res;
    }

    StorageT raw_{0};

public:
    using storage_type = StorageT;
    static constexpr std::size_t used_bits = total_bits;

    constexpr BitField() noexcept = default;
    constexpr explicit BitField(StorageT raw) noexcept : raw_(raw) {}

    [[nodiscard]] constexpr StorageT raw() const noexcept { return raw_; }

    /// Read a named bitfield (uses x86 BMI bextr when available and not in constant evaluation).
    template <FixedString Name>
    [[gnu::always_inline]] [[nodiscard]] constexpr StorageT get() const noexcept {
        constexpr Layout L = find_layout<Name>();
        if !consteval {
#if defined(__BMI__) && (defined(__x86_64__) || defined(_M_X64))
            if constexpr (std::is_same_v<StorageT, uint32_t>) {
                return _bextr_u32(raw_, static_cast<unsigned>(L.offset), static_cast<unsigned>(L.width));
            } else {
                return _bextr_u64(raw_, static_cast<unsigned>(L.offset), static_cast<unsigned>(L.width));
            }
#endif
        }
        constexpr StorageT mask = (L.width == storage_bits)
            ? ~StorageT{0}
            : ((StorageT{1} << L.width) - StorageT{1});
        return (raw_ >> L.offset) & mask;
    }

    /// Masked write to a named bitfield.
    template <FixedString Name>
    [[gnu::always_inline]] constexpr void set(StorageT val) noexcept {
        constexpr Layout L = find_layout<Name>();
        constexpr StorageT mask = (L.width == storage_bits)
            ? ~StorageT{0}
            : ((StorageT{1} << L.width) - StorageT{1});
        raw_ = static_cast<StorageT>((raw_ & ~(mask << L.offset)) | ((val & mask) << L.offset));
    }
};

} // namespace l01q::bits
