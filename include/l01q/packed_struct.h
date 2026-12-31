#pragma once

#include <l01q/fixed_string.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

namespace l01q {

/// Named field descriptor for an auto-packed struct.
template <FixedString Name, typename T>
struct Field {
    static constexpr auto name = Name;
    using value_type = T;
    static constexpr std::size_t alignment = alignof(T);
    static constexpr std::size_t size = sizeof(T);
};

namespace detail {

struct FieldMeta {
    std::size_t original_index;
    std::size_t alignment;
    std::size_t size;
};

template <std::size_t N>
consteval std::array<std::size_t, N> compute_packed_order(std::array<FieldMeta, N> metas) {
    // Insertion sort by descending alignment, then descending size, preserving declaration order on ties.
    for (std::size_t i = 1; i < N; ++i) {
        auto key = metas[i];
        std::size_t j = i;
        while (j > 0 && (metas[j - 1].alignment < key.alignment ||
                         (metas[j - 1].alignment == key.alignment && metas[j - 1].size < key.size))) {
            metas[j] = metas[j - 1];
            --j;
        }
        metas[j] = key;
    }
    std::array<std::size_t, N> order{};
    for (std::size_t i = 0; i < N; ++i) {
        order[i] = metas[i].original_index;
    }
    return order;
}

template <std::size_t N>
consteval std::size_t compute_naive_size(const std::array<FieldMeta, N>& metas) {
    std::size_t offset = 0;
    std::size_t max_align = 1;
    for (const auto& m : metas) {
        if (m.alignment > max_align) max_align = m.alignment;
        const std::size_t rem = offset % m.alignment;
        if (rem != 0) offset += (m.alignment - rem);
        offset += m.size;
    }
    const std::size_t rem = offset % max_align;
    if (rem != 0) offset += (max_align - rem);
    return offset == 0 ? 1 : offset;
}

template <typename... Fields>
struct FieldList {};

template <std::size_t I, typename List>
struct FieldAt;

template <std::size_t I, typename Head, typename... Tail>
struct FieldAt<I, FieldList<Head, Tail...>> : FieldAt<I - 1, FieldList<Tail...>> {};

template <typename Head, typename... Tail>
struct FieldAt<0, FieldList<Head, Tail...>> {
    using type = Head;
};

template <std::size_t I, typename List>
using FieldAtT = typename FieldAt<I, List>::type;

/// Standard-layout storage chain in optimal packed order (no std::tuple layout quirks).
template <typename... SortedFields>
struct PackedStorage;

template <>
struct PackedStorage<> {};

template <typename Head, typename... Tail>
struct PackedStorage<Head, Tail...> {
    typename Head::value_type value{};
    [[no_unique_address]] PackedStorage<Tail...> rest{};

    template <FixedString Name>
    [[gnu::always_inline]] constexpr auto& get() noexcept {
        if constexpr (Head::name == Name) {
            return value;
        } else {
            return rest.template get<Name>();
        }
    }

    template <FixedString Name>
    [[gnu::always_inline]] constexpr const auto& get() const noexcept {
        if constexpr (Head::name == Name) {
            return value;
        } else {
            return rest.template get<Name>();
        }
    }
};

template <typename List, auto Order, typename Seq>
struct MakePackedStorage;

template <typename List, auto Order, std::size_t... Is>
struct MakePackedStorage<List, Order, std::index_sequence<Is...>> {
    using type = PackedStorage<FieldAtT<Order[Is], List>...>;
};

} // namespace detail

/// Auto-packed struct: sorts fields at compile time by descending alignment/size
/// to eliminate unintended internal padding while preserving natural alignment.
template <typename... Fields>
class PackedStruct {
    static constexpr std::size_t field_count = sizeof...(Fields);
    using List = detail::FieldList<Fields...>;

    static consteval auto make_metas() {
        std::array<detail::FieldMeta, field_count> metas{};
        std::size_t idx = 0;
        ((metas[idx] = {idx, Fields::alignment, Fields::size}, ++idx), ...);
        return metas;
    }

    static constexpr auto metas_ = make_metas();
    static constexpr auto order_ = detail::compute_packed_order(metas_);

    using Storage = typename detail::MakePackedStorage<
        List, order_, std::make_index_sequence<field_count>>::type;

    Storage storage_{};

public:
    static constexpr std::size_t naive_size = detail::compute_naive_size(metas_);
    static constexpr std::size_t packed_size = sizeof(Storage);
    static constexpr std::size_t bytes_saved = naive_size > packed_size ? (naive_size - packed_size) : 0;

    constexpr PackedStruct() noexcept = default;

    template <FixedString Name>
    [[gnu::always_inline]] constexpr auto& get() noexcept {
        return storage_.template get<Name>();
    }

    template <FixedString Name>
    [[gnu::always_inline]] constexpr const auto& get() const noexcept {
        return storage_.template get<Name>();
    }

    template <FixedString Name, typename V>
    [[gnu::always_inline]] constexpr void set(V&& v) noexcept {
        storage_.template get<Name>() = static_cast<std::remove_reference_t<decltype(get<Name>())>>(v);
    }
};

} // namespace l01q
