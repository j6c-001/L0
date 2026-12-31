#pragma once
// Optional Monte Carlo & runtime-looped GBM quant primitives.
// Auto-discovered by <l01q/quant.h> via __has_include(<l01q/quant_mc.h>).

namespace l01q::quant {

/// Lane-independent jumped xoshiro256++ SIMD PRNG (lane count auto-probed from l01q::hw::LANES_F64).
template <std::size_t Lanes = (hw::LANES_F64 >= 2 ? hw::LANES_F64 : 2)>
class simd_rng {
    static_assert(Lanes >= 2 && (Lanes % 2 == 0),
                  "l01q::quant::simd_rng: Lanes must be an even number >= 2");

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

// ============================================================================
// Runtime-Looped Quant Primitives (for cold fallbacks / arbitrary runtime steps)
// ============================================================================

struct DiscreteMoments {
    double M1;
    double V;
    double D;
};

/// Exact discrete arithmetic-average GBM moments (M1, V, D) for arbitrary runtime `steps`
/// and any rate/vol (including r == 0, r < 0, vol == 0, T <= 0).
[[gnu::noinline]] inline DiscreteMoments discrete_gbm_moments(
    double S, double r, double vol, double T, int steps) noexcept {
    const double inv_steps = 1.0 / static_cast<double>(steps);
    const double dt = T * inv_steps;
    const double D  = fast_exp(-r * T);
    const double a  = fast_exp(r * dt);
    const double b  = fast_exp(vol * vol * dt);

    double suf_a = 0.0, cur_a = a;
    for (int k = 1; k <= steps; ++k) {
        suf_a += cur_a;
        cur_a *= a;
    }
    const double m1 = inv_steps * suf_a;
    if (T <= 0.0 || vol <= 0.0) {
        return {S * m1, 0.0, D};
    }

    double s2 = 0.0, rem_a = suf_a, ak = a, bk = b;
    for (int i = 1; i <= steps; ++i) {
        rem_a -= ak;
        s2 += ak * bk * (ak + 2.0 * rem_a);
        ak *= a;
        bk *= b;
    }
    const double m2 = (inv_steps * inv_steps) * s2;
    return {S * m1, S * S * (m2 - m1 * m1), D};
}

/// Cold antithetic GBM Monte Carlo simulator powered by `l01q::quant::simd_rng` and a pure L01Q payoff kernel.
/// Supports: mode 1 = arithmetic Asian, mode 2 = Up-and-Out barrier, mode 3 = Down-and-Out barrier.
template <typename PayoffKernel>
[[gnu::noinline]] inline std::pair<double, double> mc_simulate_gbm(
    double S, double K, double B, double r, double vol, double T,
    int mode, bool is_call, int paths, int steps, const PayoffKernel& payoff_kernel) noexcept {
    const int pairs = (paths / 2 > 1) ? (paths / 2) : 1;
    const double inv_steps = 1.0 / static_cast<double>(steps);
    const double dt    = T * inv_steps;
    const double drift = (r - 0.5 * vol * vol) * dt;
    const double diff  = vol * fast_sqrt(dt > 0.0 ? dt : 0.0);
    const double disc  = fast_exp(-r * T);
    const double log_s0 = fast_log(S);
    const double log_b  = (B > 0.0) ? fast_log(B) : 0.0;
    const double phi    = is_call ? 1.0 : -1.0;

    simd_rng<> rng(42ULL);
    decltype(rng.next_norm()) zbuf{};
    std::size_t zidx = zbuf.v.size();

    double sum = 0.0, sum2 = 0.0;
    for (int p = 0; p < pairs; ++p) {
        double x1 = log_s0, x2 = log_s0;
        double avg1 = 0.0, avg2 = 0.0;
        bool ko1 = false, ko2 = false;
        for (int t = 0; t < steps; ++t) {
            if (zidx >= zbuf.v.size()) {
                zbuf = rng.next_norm();
                zidx = 0;
            }
            const double z = zbuf[zidx++];
            x1 += drift + diff * z;
            x2 += drift - diff * z;
            if (mode == 1) {
                avg1 += fast_exp(x1);
                avg2 += fast_exp(x2);
            } else if (mode == 2) {
                if (x1 >= log_b) ko1 = true;
                if (x2 >= log_b) ko2 = true;
            } else if (mode == 3) {
                if (x1 <= log_b) ko1 = true;
                if (x2 <= log_b) ko2 = true;
            }
        }
        const double v1 = (mode == 1) ? (avg1 * inv_steps) : fast_exp(x1);
        const double v2 = (mode == 1) ? (avg2 * inv_steps) : fast_exp(x2);
        const double a1 = (mode == 1 || !ko1) ? 1.0 : 0.0;
        const double a2 = (mode == 1 || !ko2) ? 1.0 : 0.0;
        const double pm = payoff_kernel(v1, v2, K, disc, phi, a1, a2);
        sum  += pm;
        sum2 += pm * pm;
    }

    const double mean = sum / static_cast<double>(pairs);
    const double raw_var = sum2 / static_cast<double>(pairs) - mean * mean;
    const double var = raw_var > 0.0 ? raw_var : 0.0;
    return {mean, fast_sqrt(var / static_cast<double>(pairs))};
}

/// Default-payoff overload of `mc_simulate_gbm` used by L01Q `mc_gbm(...)` inside `fallback { ... }` blocks.
[[gnu::noinline]] inline std::pair<double, double> mc_simulate_gbm(
    double S, double K, double B, double r, double vol, double T,
    int mode, bool is_call, int paths, int steps) noexcept {
    return mc_simulate_gbm(
        S, K, B, r, vol, T, mode, is_call, paths, steps,
        [](double v1, double v2, double K_, double disc, double phi, double a1, double a2) noexcept {
            const double d1 = phi * (v1 - K_);
            const double d2 = phi * (v2 - K_);
            const double p1 = (a1 > 0.5 && d1 > 0.0) ? (disc * d1) : 0.0;
            const double p2 = (a2 > 0.5 && d2 > 0.0) ? (disc * d2) : 0.0;
            return 0.5 * (p1 + p2);
        });
}

} // namespace l01q::quant
