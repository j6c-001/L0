#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace l01q {

/// Structural fixed-capacity string usable as a C++23 non-type template parameter (NTTP).
template <std::size_t N>
struct FixedString {
    std::array<char, N> data{};

    consteval FixedString(const char (&str)[N]) noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            data[i] = str[i];
        }
    }

    [[nodiscard]] constexpr std::string_view view() const noexcept {
        return {data.data(), N > 0 ? N - 1 : 0};
    }

    [[nodiscard]] constexpr std::string_view sv() const noexcept {
        return view();
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return N > 0 ? N - 1 : 0;
    }

    constexpr bool operator==(const FixedString&) const noexcept = default;

    template <std::size_t M>
    constexpr bool operator==(const FixedString<M>& other) const noexcept {
        return view() == other.view();
    }
};

template <std::size_t N>
FixedString(const char (&)[N]) -> FixedString<N>;

/// Compile-time `+` composition for building reusable L01Q source libraries.
template <std::size_t A, std::size_t B>
consteval auto operator+(const FixedString<A>& a, const FixedString<B>& b) noexcept {
    char buf[A + B - 1]{};
    for (std::size_t i = 0; i < A - 1; ++i) buf[i] = a.data[i];
    for (std::size_t i = 0; i < B; ++i) buf[A - 1 + i] = b.data[i];
    return FixedString<A + B - 1>(buf);
}

/// Fixed-capacity identifier name for compile-time symbol tables and IR.
template <std::size_t MaxLen = 32>
struct FixedName {
    std::array<char, MaxLen> buf{};
    std::size_t len = 0;

    constexpr FixedName() noexcept = default;

    constexpr FixedName(std::string_view sv) noexcept {
        len = sv.size() < MaxLen ? sv.size() : MaxLen;
        for (std::size_t i = 0; i < len; ++i) {
            buf[i] = sv[i];
        }
    }

    [[nodiscard]] constexpr std::string_view view() const noexcept {
        return {buf.data(), len};
    }

    [[nodiscard]] constexpr bool operator==(const FixedName& other) const noexcept {
        if (len != other.len) return false;
        for (std::size_t i = 0; i < len; ++i) {
            if (buf[i] != other.buf[i]) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr bool operator==(std::string_view sv) const noexcept {
        return view() == sv;
    }
};

} // namespace l01q
