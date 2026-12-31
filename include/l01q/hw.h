#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>

namespace l01q {

/// Compile-time SIMD width probing (zero #ifdefs in user kernels).
namespace hw {
#if defined(__AVX512F__)
    inline constexpr std::size_t VEC_BYTES = 64;
    inline constexpr bool HAS_MASK_OPS     = true;
#elif defined(__AVX2__)
    inline constexpr std::size_t VEC_BYTES = 32;
    inline constexpr bool HAS_MASK_OPS     = false;
#elif defined(__ARM_NEON)
    inline constexpr std::size_t VEC_BYTES = 16;
    inline constexpr bool HAS_MASK_OPS     = false;
#else
    inline constexpr std::size_t VEC_BYTES = 8;
    inline constexpr bool HAS_MASK_OPS     = false;
#endif

    inline constexpr std::size_t LANES_U64 = VEC_BYTES >= sizeof(uint64_t) ? (VEC_BYTES / sizeof(uint64_t)) : 1;
    inline constexpr std::size_t LANES_U32 = VEC_BYTES >= sizeof(uint32_t) ? (VEC_BYTES / sizeof(uint32_t)) : 1;
    inline constexpr std::size_t LANES_F64 = VEC_BYTES >= sizeof(double)   ? (VEC_BYTES / sizeof(double))   : 1;
    inline constexpr std::size_t LANES_F32 = VEC_BYTES >= sizeof(float)    ? (VEC_BYTES / sizeof(float))    : 1;
} // namespace hw

/// Object flattening helper: binds C++ host structs via a zero-overhead `l01q_fields()` hook.
template <typename T>
[[gnu::always_inline]] constexpr auto flatten_arg(const T& arg) noexcept {
    if constexpr (requires { arg.l01q_fields(); }) {
        return arg.l01q_fields();
    } else {
        return std::tuple{arg};
    }
}

template <typename... Args>
[[gnu::always_inline]] constexpr auto flatten_all(const Args&... args) noexcept {
    return std::tuple_cat(flatten_arg(args)...);
}

} // namespace l01q
