#include <l0/l0.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <span>

#define L0_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "L0_CHECK failed at line " << __LINE__ << ": " #cond "\n"; \
            std::abort();                                                           \
        }                                                                           \
    } while (false)

// =============================================================================
// L0 Kernels for Quantitative Finance (100% consteval-compiled, 0 branches, 0 div)
// =============================================================================

// Kernel 1: ENTIRE Monte Carlo European Call Pricer (16 paths/call) written 100% in L0!
// Includes SplitMix64 PRNG, Box-Muller normal pair, GBM terminal spot, branchless Call payoff & accumulator.
constexpr auto mc_call_16_kernel = l0::compile<R"(
    fn mc_call_16(seed: u64, s0: f64, strike: f64, drift: f64, vol_sqrt_t: f64) -> f64 {
        let mut s = seed;
        let mut acc: f64 = 0.0;
        let inv_2p53 = 1.1102230246251565e-16;
        let two_pi   = 6.283185307179586;

        unroll for i in 0..8 {
            // SplitMix64 draw #1 -> u1 in (0, 1)
            s = s + 0x9e3779b97f4a7c15;
            let mut z1 = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9;
            z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111eb;
            z1 = z1 ^ (z1 >> 31);
            let u1 = (f64(z1 >> 11) + 0.5) * inv_2p53;

            // SplitMix64 draw #2 -> u2 in (0, 1)
            s = s + 0x9e3779b97f4a7c15;
            let mut z2 = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9;
            z2 = (z2 ^ (z2 >> 27)) * 0x94d049bb133111eb;
            z2 = z2 ^ (z2 >> 31);
            let u2 = (f64(z2 >> 11) + 0.5) * inv_2p53;

            // Box-Muller normal pair (zero libm calls: Estrin FMA fast_log/sqrt/cos/sin)
            let r     = fast_sqrt(-2.0 * fast_log(u1));
            let theta = two_pi * u2;
            let n1    = r * fast_cos(theta);
            let n2    = r * fast_sin(theta);

            // GBM terminal spot + branchless Call payoff for both paths
            let st1 = s0 * fast_exp(drift + vol_sqrt_t * n1);
            let st2 = s0 * fast_exp(drift + vol_sqrt_t * n2);
            acc = acc + max(st1 - strike, 0.0) + max(st2 - strike, 0.0);
        }
        return acc;
    }
)">();
static_assert(l0::audit(mc_call_16_kernel).branches == 0);
static_assert(l0::audit(mc_call_16_kernel).idivs == 0);
static_assert(l0::audit(mc_call_16_kernel).unrolled_iters == 8);

// Kernel 2: Branchless Fixed-Point Curve Interpolation (180-day pillar bucket, magic div / 180)
constexpr auto curve_interp_kernel = l0::compile<R"(
    fn interp_rate_bps(dt_days: u64, r0_bps: u64, r1_bps: u64) -> u64 {
        let clamped_dt = clamp(dt_days, 0, 180);
        let rising     = r1_bps >= r0_bps;
        let diff       = if rising { r1_bps - r0_bps } else { r0_bps - r1_bps };
        let delta      = (diff * clamped_dt) / 180;
        return if rising { r0_bps + delta } else { r0_bps - delta };
    }
)">();
static_assert(l0::audit(curve_interp_kernel).branches == 0);
static_assert(l0::audit(curve_interp_kernel).idivs == 0);

// Kernel 3: ACT/360 Fixed-Leg Coupon & Accrued Interest (magic div / 360 and / 10_000)
constexpr auto act360_coupon_kernel = l0::compile<R"(
    fn act360_coupon_cents(notional_cents: u64, rate_bps: u64, accrual_days: u64) -> u64 {
        // coupon = notional_cents * rate_bps * accrual_days / (360 * 10_000)
        let annual_cents = (notional_cents * rate_bps) / 10_000;
        return (annual_cents * accrual_days) / 360;
    }
)">();
static_assert(l0::audit(act360_coupon_kernel).branches == 0);
static_assert(l0::audit(act360_coupon_kernel).idivs == 0);

// Kernel 4: Branchless Portfolio Margin & Haircut Calculator (magic div / 2, / 5, / 10_000)
constexpr auto margin_kernel = l0::compile<R"(
    fn calc_margin(notional_cents: u64, vol_bps: u64, is_hedged: u64) -> u64 {
        let raw_bps  = 200 + (vol_bps / 2);
        let base_bps = clamp(raw_bps, 200, 2500);
        let eff_bps  = if is_hedged != 0 { (base_bps * 3) / 5 } else { base_bps };
        return (notional_cents * eff_bps) / 10_000;
    }
)">();
static_assert(l0::audit(margin_kernel).branches == 0);
static_assert(l0::audit(margin_kernel).idivs == 0);

// Analytical Black-Scholes European Call for validation
double bs_call(double S, double K, double r, double sigma, double T) {
    const double sqrtT = std::sqrt(T);
    const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
    const double d2 = d1 - sigma * sqrtT;
    auto norm_cdf = [](double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); };
    return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
}

int main() {
    std::cout << "========================================================\n"
              << "  L0 Quant Examples (hw::VEC_BYTES=" << l0::hw::VEC_BYTES
              << ", LANES_F64=" << l0::hw::LANES_F64 << ")\n"
              << "========================================================\n\n";

    // -------------------------------------------------------------------------
    // Example 1: ENTIRE Monte Carlo European Call Pricer Written 100% in L0
    // -------------------------------------------------------------------------
    {
        const auto val_date = l0::cal::make_date(2026, 1, 2);
        const auto mat_date = l0::cal::make_date(2027, 1, 2);
        const double T = l0::cal::dcf_act360(val_date, mat_date);
        const double S0 = 100.0, K = 105.0, r = 0.045, sigma = 0.22;
        const double drift = (r - 0.5 * sigma * sigma) * T;
        const double vol_sqrt_t = sigma * l0::quant::fast_sqrt(T);
        const double disc = l0::quant::fast_exp(-r * T);

        constexpr std::size_t kChunks = 25'000; // 25k * 16 L0 paths = 400k paths
        l0::thread::WorkerTeam<4> team(0);

        // C++ only dispatches the 4-core WorkerTeam; the entire MC pricer runs inside L0!
        const double sum_payoff = team.parallel_reduce(
            kChunks, 0.0,
            [&](std::size_t chunk_id, double& acc) noexcept {
                acc += mc_call_16_kernel(
                    0xCAFEBABE00000000ULL + chunk_id * 0x9e3779b97f4a7c15ULL,
                    S0, K, drift, vol_sqrt_t);
            });

        const double total_paths = static_cast<double>(kChunks * 16);
        const double mc_price = disc * (sum_payoff / total_paths);
        const double analytic = bs_call(S0, K, r, sigma, T);

        std::cout << "[1] ENTIRE Monte Carlo Call in L0 `mc_call_16_kernel` (" << static_cast<uint64_t>(total_paths)
                  << " paths, " << l0::audit(mc_call_16_kernel).instrs << " L0 IR insts, 0 branches, 0 div):\n"
                  << std::fixed << std::setprecision(4)
                  << "    MC price = " << mc_price << " | Black-Scholes = " << analytic
                  << " | diff = " << std::abs(mc_price - analytic) << "\n\n";
        L0_CHECK(std::abs(mc_price - analytic) < 0.25);
    }

    // -------------------------------------------------------------------------
    // Example 2: Yield Curve Rate Interpolation via L0 `curve_interp_kernel`
    // -------------------------------------------------------------------------
    {
        const uint64_t r_6m  = 435; // 4.35% in bps
        const uint64_t r_12m = 465; // 4.65% in bps
        const uint64_t r_9m  = curve_interp_kernel(90, r_6m, r_12m);
        const double df_9m   = l0::quant::fast_exp(-(static_cast<double>(r_9m) / 10'000.0) * 0.75);
        L0_CHECK(r_9m == 450);

        std::cout << "[2] Curve Interpolation via L0 `curve_interp_kernel` (magic div / 180):\n"
                  << "    r(6M)=4.35%, r(12M)=4.65% -> r(9M)=" << std::setprecision(2)
                  << (static_cast<double>(r_9m) / 100.0) << "% | DF(9M)="
                  << std::setprecision(6) << df_9m << "\n\n";
    }

    // -------------------------------------------------------------------------
    // Example 3: Swap Schedule Coupons via L0 `act360_coupon_kernel` + L1d Cal
    // -------------------------------------------------------------------------
    {
        static l0::cal::Calendar<> us_cal;
        us_cal.add_holiday(l0::cal::make_date(2026, 1, 1));
        us_cal.add_holiday(l0::cal::make_date(2026, 7, 3));
        us_cal.add_holiday(l0::cal::make_date(2026, 12, 25));
        us_cal.build_index();

        const std::array<l0::cal::date, 5> unadj = {
            l0::cal::make_date(2026, 1, 31),
            l0::cal::make_date(2026, 4, 30),
            l0::cal::make_date(2026, 7, 31),
            l0::cal::make_date(2026, 10, 31),
            l0::cal::make_date(2027, 1, 31)
        };

        std::cout << "[3] Quarterly Swap Schedule via L0 `act360_coupon_kernel` (magic div / 360, / 10_000):\n";
        const uint64_t notional_cents = 1'000'000'000ULL; // $10,000,000.00
        const uint64_t rate_bps       = 425;              // 4.25%
        uint64_t total_cents = 0;

        for (std::size_t i = 0; i + 1 < unadj.size(); ++i) {
            const auto start = us_cal.mod_following(unadj[i]);
            const auto end   = us_cal.mod_following(unadj[i + 1]);
            const uint64_t days = static_cast<uint64_t>(end - start);
            const int32_t bdays = us_cal.biz_days(start, end);
            const uint64_t coupon_cents = act360_coupon_kernel(notional_cents, rate_bps, days);
            total_cents += coupon_cents;

            const auto s_ymd = l0::cal::to_ymd(start);
            const auto e_ymd = l0::cal::to_ymd(end);
            std::cout << "    Period " << (i + 1) << ": "
                      << s_ymd.year << "-" << std::setw(2) << std::setfill('0') << s_ymd.month
                      << "-" << std::setw(2) << s_ymd.day << " -> "
                      << e_ymd.year << "-" << std::setw(2) << e_ymd.month
                      << "-" << std::setw(2) << e_ymd.day << std::setfill(' ')
                      << " | days=" << days << " (biz=" << bdays << ")"
                      << " | coupon=$" << (coupon_cents / 100) << "."
                      << std::setw(2) << std::setfill('0') << (coupon_cents % 100) << std::setfill(' ') << '\n';
        }
        std::cout << "    Total Annual Fixed Leg = $" << (total_cents / 100) << "."
                  << std::setw(2) << std::setfill('0') << (total_cents % 100) << std::setfill(' ') << "\n\n";
        L0_CHECK(total_cents > 40'000'000 && total_cents < 45'000'000);
    }

    // -------------------------------------------------------------------------
    // Example 4: Portfolio Margin via L0 `margin_kernel.run_batch` (256 pos)
    // -------------------------------------------------------------------------
    {
        constexpr std::size_t kPositions = 256;
        alignas(l0::hw::VEC_BYTES) std::array<uint64_t, kPositions> notionals{};
        alignas(l0::hw::VEC_BYTES) std::array<uint64_t, kPositions> vols{};
        alignas(l0::hw::VEC_BYTES) std::array<uint64_t, kPositions> hedged{};
        alignas(l0::hw::VEC_BYTES) std::array<uint64_t, kPositions> margins{};

        for (std::size_t i = 0; i < kPositions; ++i) {
            notionals[i] = 1'000'000 + i * 50'000;
            vols[i]      = 150 + (i % 40) * 100;
            hedged[i]    = i & 1;
        }

        margin_kernel.run_batch(
            margins,
            std::span<const uint64_t>(notionals),
            std::span<const uint64_t>(vols),
            std::span<const uint64_t>(hedged));

        uint64_t total_margin = 0;
        for (std::size_t i = 0; i < kPositions; ++i) {
            L0_CHECK(margins[i] == margin_kernel(notionals[i], vols[i], hedged[i]));
            total_margin += margins[i];
        }

        std::cout << "[4] Portfolio Margin via L0 `margin_kernel.run_batch` (256 positions):\n"
                  << "    Total Portfolio Margin = $" << (total_margin / 100) << "."
                  << std::setw(2) << std::setfill('0') << (total_margin % 100) << std::setfill(' ') << "\n\n";

        std::cout << "=== L0 Quant Kernel Benchmarks ===\n";
        l0::bench("L0 mc_call_16 (16 full paths)", [&](std::size_t i) {
            return mc_call_16_kernel(0x12345678ULL + i, 100.0, 105.0, 0.021, 0.22);
        });
        l0::bench("L0 curve_interp_kernel", [&](std::size_t i) {
            return curve_interp_kernel(i & 255, 435, 465);
        });
        l0::bench("L0 act360_coupon_kernel", [&](std::size_t i) {
            return act360_coupon_kernel(1'000'000'000ULL, 425, 88 + (i & 7));
        });
        l0::bench("L0 margin_kernel (256 batch)", [&](std::size_t) {
            margin_kernel.run_batch(
                margins,
                std::span<const uint64_t>(notionals),
                std::span<const uint64_t>(vols),
                std::span<const uint64_t>(hedged));
            return margins[kPositions - 1];
        });
    }

    std::cout << "\n[OK] All 4 L0 Quant kernels passed!\n";
    return 0;
}
