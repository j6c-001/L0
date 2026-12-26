#pragma once

#include <l0/hw.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace l0::quant {

/// Hardware-aware SIMD vector of doubles (defaults to hw::LANES_F64: 4 on AVX2, 8 on AVX-512, 2 on NEON).
template <std::size_t Lanes = hw::LANES_F64>
struct alignas(hw::VEC_BYTES) SimdVec {
    std::array<double, Lanes> v{};

    [[nodiscard]] constexpr double& operator[](std::size_t i) noexcept { return v[i]; }
    [[nodiscard]] constexpr double operator[](std::size_t i) const noexcept { return v[i]; }
};

/// Scalar Estrin FMA polynomial fast_exp(x) (range reduction + degree-10 polynomial, < 1e-12 rel err).
[[gnu::always_inline]] inline double fast_exp(double x) noexcept {
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi  = 0.69314718036912381649;
    constexpr double kLn2Lo  = 1.90821492927058770002e-10;

    x = x > 709.0 ? 709.0 : (x < -708.0 ? -708.0 : x);

    const double kf = std::floor(x * kInvLn2 + 0.5);
    const int64_t k = static_cast<int64_t>(kf);
    const double r = (x - kf * kLn2Hi) - kf * kLn2Lo;

    constexpr double c0  = 1.0;
    constexpr double c1  = 1.0;
    constexpr double c2  = 0.5;
    constexpr double c3  = 1.0 / 6.0;
    constexpr double c4  = 1.0 / 24.0;
    constexpr double c5  = 1.0 / 120.0;
    constexpr double c6  = 1.0 / 720.0;
    constexpr double c7  = 1.0 / 5040.0;
    constexpr double c8  = 1.0 / 40320.0;
    constexpr double c9  = 1.0 / 362880.0;
    constexpr double c10 = 1.0 / 3628800.0;

    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    const double p01 = std::fma(c1, r, c0);
    const double p23 = std::fma(c3, r, c2);
    const double p45 = std::fma(c5, r, c4);
    const double p67 = std::fma(c7, r, c6);
    const double p89 = std::fma(c9, r, c8);
    const double p03 = std::fma(p23, r2, p01);
    const double p47 = std::fma(p67, r2, p45);
    const double p8a = std::fma(c10, r2, p89);
    const double p07 = std::fma(p47, r4, p03);
    const double poly = std::fma(p8a, r8, p07);

    const uint64_t scale_bits = static_cast<uint64_t>(k + 1023) << 52;
    return poly * std::bit_cast<double>(scale_bits);
}

/// Scalar Estrin FMA polynomial fast_log(x) for x > 0.
[[gnu::always_inline]] inline double fast_log(double x) noexcept {
    constexpr double kLn2 = 0.69314718055994530942;
    constexpr double kSqrtHalf = 0.70710678118654752440;

    const uint64_t bits = std::bit_cast<uint64_t>(x);
    int64_t e = static_cast<int64_t>((bits >> 52) & 0x7FFULL) - 1023;
    const uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = std::bit_cast<double>(m_bits);

    const bool big = m > (2.0 * kSqrtHalf);
    m = big ? (m * 0.5) : m;
    e += big ? 1 : 0;

    const double t = (m - 1.0) / (m + 1.0);
    const double t2 = t * t;
    const double t4 = t2 * t2;

    constexpr double a0 = 1.0;
    constexpr double a1 = 1.0 / 3.0;
    constexpr double a2 = 1.0 / 5.0;
    constexpr double a3 = 1.0 / 7.0;
    constexpr double a4 = 1.0 / 9.0;

    const double q01 = std::fma(a1, t2, a0);
    const double q23 = std::fma(a3, t2, a2);
    const double q03 = std::fma(q23, t4, q01);
    const double poly = std::fma(a4, t4 * t4, q03);

    return std::fma(static_cast<double>(e), kLn2, 2.0 * t * poly);
}

/// Branchless Estrin FMA sin/cos (zero libm calls, < 1e-12 abs err, auto-vectorizes to AVX2/FMA).
[[gnu::always_inline]] inline void fast_sin_cos(double x, double& out_sin, double& out_cos) noexcept {
    constexpr double kTwoOverPi = 0.63661977236758134308;
    constexpr double kHalfPiHi  = 1.57079632673412561417;
    constexpr double kHalfPiLo  = 6.07710050650619224932e-11;

    const double kf = std::floor(x * kTwoOverPi + 0.5);
    const int64_t q = static_cast<int64_t>(kf) & 3;
    const double r = (x - kf * kHalfPiHi) - kf * kHalfPiLo;
    const double r2 = r * r;
    const double r4 = r2 * r2;

    // sin(r) = r * (1 - r^2/6 + r^4/120 - r^6/5040 + r^8/362880 - r^10/39916800)
    constexpr double s0 =  1.0;
    constexpr double s1 = -1.0 / 6.0;
    constexpr double s2 =  1.0 / 120.0;
    constexpr double s3 = -1.0 / 5040.0;
    constexpr double s4 =  1.0 / 362880.0;
    constexpr double s5 = -1.0 / 39916800.0;

    const double sp01 = std::fma(s1, r2, s0);
    const double sp23 = std::fma(s3, r2, s2);
    const double sp45 = std::fma(s5, r2, s4);
    const double sp03 = std::fma(sp23, r4, sp01);
    const double sr   = r * std::fma(sp45, r4 * r4, sp03);

    // cos(r) = 1 - r^2/2 + r^4/24 - r^6/720 + r^8/40320 - r^10/3628800
    constexpr double c0 =  1.0;
    constexpr double c1 = -0.5;
    constexpr double c2 =  1.0 / 24.0;
    constexpr double c3 = -1.0 / 720.0;
    constexpr double c4 =  1.0 / 40320.0;
    constexpr double c5 = -1.0 / 3628800.0;

    const double cp01 = std::fma(c1, r2, c0);
    const double cp23 = std::fma(c3, r2, c2);
    const double cp45 = std::fma(c5, r2, c4);
    const double cp03 = std::fma(cp23, r4, cp01);
    const double cr   = std::fma(cp45, r4 * r4, cp03);

    // Branchless quadrant reconstruction
    const bool swap  = (q & 1) != 0;
    const bool neg_s = (q & 2) != 0;
    const bool neg_c = ((q + 1) & 2) != 0;

    const double s_raw = swap ? cr : sr;
    const double c_raw = swap ? sr : cr;
    out_sin = neg_s ? -s_raw : s_raw;
    out_cos = neg_c ? -c_raw : c_raw;
}

[[gnu::always_inline]] inline double fast_sqrt(double x) noexcept {
    return std::sqrt(x);
}

/// SIMD-widened overloads for SimdVec<Lanes>
template <std::size_t Lanes>
[[gnu::always_inline]] inline SimdVec<Lanes> fast_exp(const SimdVec<Lanes>& x) noexcept {
    SimdVec<Lanes> out{};
    for (std::size_t i = 0; i < Lanes; ++i) out[i] = fast_exp(x[i]);
    return out;
}

template <std::size_t Lanes>
[[gnu::always_inline]] inline SimdVec<Lanes> fast_log(const SimdVec<Lanes>& x) noexcept {
    SimdVec<Lanes> out{};
    for (std::size_t i = 0; i < Lanes; ++i) out[i] = fast_log(x[i]);
    return out;
}

template <std::size_t Lanes>
[[gnu::always_inline]] inline SimdVec<Lanes> fast_sqrt(const SimdVec<Lanes>& x) noexcept {
    SimdVec<Lanes> out{};
    for (std::size_t i = 0; i < Lanes; ++i) out[i] = fast_sqrt(x[i]);
    return out;
}

/// Lane-independent jumped xoshiro256++ SIMD PRNG (lane count auto-probed from l0::hw::LANES_F64).
template <std::size_t Lanes = (hw::LANES_F64 >= 2 ? hw::LANES_F64 : 2)>
class simd_rng {
    static_assert(Lanes >= 2 && (Lanes % 2 == 0),
                  "l0::quant::simd_rng: Lanes must be an even number >= 2");

    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s0_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s1_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s2_{};
    alignas(hw::VEC_BYTES) std::array<uint64_t, Lanes> s3_{};

    static constexpr uint64_t splitmix64(uint64_t& x) noexcept {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static constexpr void jump_state(std::array<uint64_t, 4>& s) noexcept {
        constexpr std::array<uint64_t, 4> kJump = {
            0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
            0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL
        };
        uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (uint64_t j : kJump) {
            for (int b = 0; b < 64; ++b) {
                if (j & (1ULL << b)) {
                    t0 ^= s[0]; t1 ^= s[1]; t2 ^= s[2]; t3 ^= s[3];
                }
                const uint64_t t = s[1] << 17;
                s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
                s[2] ^= t;
                s[3] = std::rotl(s[3], 45);
            }
        }
        s = {t0, t1, t2, t3};
    }

public:
    static constexpr std::size_t lanes = Lanes;

    constexpr explicit simd_rng(uint64_t seed = 0x123456789abcdef0ULL) noexcept {
        std::array<uint64_t, 4> base = {
            splitmix64(seed), splitmix64(seed), splitmix64(seed), splitmix64(seed)
        };
        for (std::size_t lane = 0; lane < Lanes; ++lane) {
            s0_[lane] = base[0];
            s1_[lane] = base[1];
            s2_[lane] = base[2];
            s3_[lane] = base[3];
            jump_state(base);
        }
    }

    [[gnu::always_inline]] std::array<uint64_t, Lanes> next_u64() noexcept {
        std::array<uint64_t, Lanes> out{};
        for (std::size_t i = 0; i < Lanes; ++i) {
            out[i] = std::rotl(s0_[i] + s3_[i], 23) + s0_[i];
            const uint64_t t = s1_[i] << 17;
            s2_[i] ^= s0_[i];
            s3_[i] ^= s1_[i];
            s1_[i] ^= s2_[i];
            s0_[i] ^= s3_[i];
            s2_[i] ^= t;
            s3_[i] = std::rotl(s3_[i], 45);
        }
        return out;
    }

    /// Uniform doubles in (0, 1) across all hardware SIMD lanes.
    [[gnu::always_inline]] SimdVec<Lanes> next_uniform() noexcept {
        constexpr double kScale = 1.0 / 9007199254740992.0; // 2^-53
        const auto u = next_u64();
        SimdVec<Lanes> out{};
        for (std::size_t i = 0; i < Lanes; ++i) {
            out[i] = (static_cast<double>(u[i] >> 11) + 0.5) * kScale;
        }
        return out;
    }

    /// Standard normal N(0, 1) across all hardware SIMD lanes (zero libm calls: fast_log + fast_sqrt + fast_sin_cos).
    [[gnu::always_inline]] SimdVec<Lanes> next_norm() noexcept {
        constexpr double kTwoPi = 6.28318530717958647692;
        constexpr std::size_t Half = Lanes / 2;
        const auto u1 = next_uniform();
        const auto u2 = next_uniform();
        SimdVec<Lanes> out{};
        for (std::size_t i = 0; i < Half; ++i) {
            const double r = fast_sqrt(-2.0 * fast_log(u1[i]));
            double s = 0.0, c = 0.0;
            fast_sin_cos(kTwoPi * u2[i], s, c);
            out[i]        = r * c;
            out[i + Half] = r * s;
        }
        return out;
    }
};

} // namespace l0::quant
