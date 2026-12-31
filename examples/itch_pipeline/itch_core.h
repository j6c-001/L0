#pragma once
// Shared C++23 core for the 8-Stop Nasdaq ITCH 5.0 Trading Pipeline example.
// Used identically by both the native 2-core pinned benchmark and the WebAssembly visualizer.

#include <l01q/l01q.h>
#include <l01q/bytes.h>
#include <l01q/map.h>
#include <l01q/ring.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace itch {

// =============================================================================
// Stop 1 & 3: Nasdaq ITCH 5.0 Wire Format (36-byte Add Order 'A', BE, UB-free)
// =============================================================================

inline constexpr std::size_t kAddOrderBytes = 36;
inline constexpr std::size_t kCancelOrderBytes = 23;
inline constexpr std::size_t kExecOrderBytes = 31;

struct DecodedMsg {
    uint8_t  msg_type = 0;      // 'A' = Add, 'X' = Cancel, 'E' = Execute
    uint16_t stock_locate = 0;
    uint16_t tracking_num = 0;
    uint64_t timestamp_ns = 0;  // 48-bit ns since midnight
    uint64_t order_ref = 0;
    uint8_t  side = 'B';        // 'B' or 'S'
    uint32_t shares = 0;
    l01q::map::FixedBytes<8> stock{};
    uint32_t price4 = 0;        // fixed-point price * 10,000 ($142.35 -> 1423500)
};

[[gnu::always_inline]] inline uint16_t read_be16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    return v;
}

[[gnu::always_inline]] inline uint32_t read_be32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    return v;
}

[[gnu::always_inline]] inline uint64_t read_be64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    return v;
}

[[gnu::always_inline]] inline uint64_t read_be48(const uint8_t* p) noexcept {
    uint64_t hi = read_be16(p);
    uint64_t lo = read_be32(p + 2);
    return (hi << 32) | lo;
}

[[gnu::always_inline]] inline void write_be16(uint8_t* p, uint16_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    std::memcpy(p, &v, 2);
}

[[gnu::always_inline]] inline void write_be32(uint8_t* p, uint32_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    std::memcpy(p, &v, 4);
}

[[gnu::always_inline]] inline void write_be64(uint8_t* p, uint64_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) v = std::byteswap(v);
    std::memcpy(p, &v, 8);
}

[[gnu::always_inline]] inline void write_be48(uint8_t* p, uint64_t v) noexcept {
    write_be16(p, static_cast<uint16_t>((v >> 32) & 0xFFFFULL));
    write_be32(p + 2, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
}

/// Encode a canonical 36-byte Nasdaq ITCH 5.0 Add Order ('A') message.
inline std::size_t encode_add_order(uint8_t* dst, const DecodedMsg& m) noexcept {
    dst[0] = 'A';
    write_be16(dst + 1, m.stock_locate);
    write_be16(dst + 3, m.tracking_num);
    write_be48(dst + 5, m.timestamp_ns);
    write_be64(dst + 11, m.order_ref);
    dst[19] = m.side;
    write_be32(dst + 20, m.shares);
    std::memcpy(dst + 24, m.stock.bytes.data(), 8);
    write_be32(dst + 32, m.price4);
    return kAddOrderBytes;
}

/// Encode a canonical 23-byte Nasdaq ITCH 5.0 Order Cancel ('X') message.
inline std::size_t encode_cancel_order(uint8_t* dst, const DecodedMsg& m) noexcept {
    dst[0] = 'X';
    write_be16(dst + 1, m.stock_locate);
    write_be16(dst + 3, m.tracking_num);
    write_be48(dst + 5, m.timestamp_ns);
    write_be64(dst + 11, m.order_ref);
    write_be32(dst + 19, m.shares);
    return kCancelOrderBytes;
}

/// Encode a canonical 31-byte Nasdaq ITCH 5.0 Order Executed ('E') message.
inline std::size_t encode_exec_order(uint8_t* dst, const DecodedMsg& m, uint64_t match_num = 1) noexcept {
    dst[0] = 'E';
    write_be16(dst + 1, m.stock_locate);
    write_be16(dst + 3, m.tracking_num);
    write_be48(dst + 5, m.timestamp_ns);
    write_be64(dst + 11, m.order_ref);
    write_be32(dst + 19, m.shares);
    write_be64(dst + 23, match_num);
    return kExecOrderBytes;
}

/// UB-free ITCH 5.0 decoder (uses memcpy + bswap, zero unaligned pointer casts).
[[gnu::always_inline]] inline bool decode_itch(const uint8_t* buf, std::size_t len, DecodedMsg& out) noexcept {
    if (len < 1) return false;
    out.msg_type = buf[0];
    if (out.msg_type == 'A' && len >= kAddOrderBytes) {
        out.stock_locate = read_be16(buf + 1);
        out.tracking_num = read_be16(buf + 3);
        out.timestamp_ns = read_be48(buf + 5);
        out.order_ref    = read_be64(buf + 11);
        out.side         = buf[19];
        out.shares       = read_be32(buf + 20);
        std::memcpy(out.stock.bytes.data(), buf + 24, 8);
        out.price4       = read_be32(buf + 32);
        return true;
    }
    if (out.msg_type == 'X' && len >= kCancelOrderBytes) {
        out.stock_locate = read_be16(buf + 1);
        out.tracking_num = read_be16(buf + 3);
        out.timestamp_ns = read_be48(buf + 5);
        out.order_ref    = read_be64(buf + 11);
        out.shares       = read_be32(buf + 19);
        return true;
    }
    if (out.msg_type == 'E' && len >= kExecOrderBytes) {
        out.stock_locate = read_be16(buf + 1);
        out.tracking_num = read_be16(buf + 3);
        out.timestamp_ns = read_be48(buf + 5);
        out.order_ref    = read_be64(buf + 11);
        out.shares       = read_be32(buf + 19);
        return true;
    }
    return false;
}

// =============================================================================
// Stop 3 & 8: L01Q Consteval Kernels (0 branches, 0 integer divides)
// =============================================================================

/// Convert ITCH price4 (price * 10,000) into integer penny ticks ($0.01 = 100 units)
/// using a 128-bit magic multiply instead of a 29-cycle hardware `div`.
inline constexpr auto kPriceToTicks = l01q::compile<R"(
    fn price_to_ticks(price4: u64) -> u64 {
        return price4 / 100;
    }
)">();
static_assert(l01q::audit(kPriceToTicks).branches == 0 && l01q::audit(kPriceToTicks).idivs == 0);

/// Default L01Q strategy + pre-trade risk kernel (also used as starter code in the live WASM editor).
/// Inputs:
///   bid_ticks, bid_qty, ask_ticks, ask_qty : current BBO from the flat order book
///   position                               : current signed position (shares)
///   max_pos, max_order_qty, max_notional   : pre-trade risk limits
/// Outputs (4-tuple):
///   (order_side, qty, price_ticks, reject_mask)
///   order_side: 0 = no order, 1 = Buy, 2 = Sell
///   reject_mask bits: 1=spread_too_wide, 2=pos_limit, 4=qty_limit, 8=notional_limit
inline constexpr char kDefaultRiskStrategySrc[] = R"(
// L01Q Strategy + Pre-Trade Risk Kernel (0 branches, 0 integer divides)
// Inputs:  bid_t, bid_q, ask_t, ask_q, pos, max_pos, max_qty, max_notional
// Returns: (order_side [0=none,1=buy,2=sell], qty, px_ticks, reject_mask)
//   TRY: lower max_pos to 200 or change spread threshold from 6.0 to 2.0!
fn strategy_risk(
    bid_t: f64, bid_q: f64,
    ask_t: f64, ask_q: f64,
    pos: f64,
    max_pos: f64, max_qty: f64, max_notional: f64
) -> (f64, f64, f64, f64) {
    let spread = ask_t - bid_t;
    let total_q = bid_q + ask_q + 1.0;
    let imb = (bid_q - ask_q) / total_q;

    // Signal: buy if bid book is heavy (imb > 0.25), sell if ask book is heavy (imb < -0.25)
    let want_buy  = if imb > 0.25  { 1.0 } else { 0.0 };
    let want_sell = if imb < -0.25 { 1.0 } else { 0.0 };
    let want_any  = max(want_buy, want_sell);

    let side = if want_buy > 0.5 { 1.0 } else { 2.0 };
    let px   = if want_buy > 0.5 { ask_t } else { bid_t };
    let qty  = clamp(abs(bid_q - ask_q) * 0.25, 10.0, 250.0);

    // Pre-trade risk checks (branchless bitmask)
    let bad_spread = if spread <= 0.0 { 1.0 } else { if spread > 6.0 { 1.0 } else { 0.0 } };
    let next_pos   = if want_buy > 0.5 { pos + qty } else { pos - qty };
    let bad_pos    = if abs(next_pos) > max_pos { 2.0 } else { 0.0 };
    let bad_qty    = if qty > max_qty { 4.0 } else { 0.0 };
    let notional   = qty * px * 0.01;
    let bad_not    = if notional > max_notional { 8.0 } else { 0.0 };

    let reject_mask = bad_spread + bad_pos + bad_qty + bad_not;
    let fire = if want_any > 0.5 { if reject_mask < 0.5 { 1.0 } else { 0.0 } } else { 0.0 };
    let order_side = if fire > 0.5 { side } else { 0.0 };
    return (order_side, qty, px, reject_mask);
}
)";

inline constexpr auto kStrategyRisk = l01q::compile<R"(
    fn strategy_risk(
        bid_t: f64, bid_q: f64,
        ask_t: f64, ask_q: f64,
        pos: f64,
        max_pos: f64, max_qty: f64, max_notional: f64
    ) -> (f64, f64, f64, f64) {
        let spread = ask_t - bid_t;
        let total_q = bid_q + ask_q + 1.0;
        let imb = (bid_q - ask_q) / total_q;

        let want_buy  = if imb > 0.25  { 1.0 } else { 0.0 };
        let want_sell = if imb < -0.25 { 1.0 } else { 0.0 };
        let want_any  = max(want_buy, want_sell);

        let side = if want_buy > 0.5 { 1.0 } else { 2.0 };
        let px   = if want_buy > 0.5 { ask_t } else { bid_t };
        let qty  = clamp(abs(bid_q - ask_q) * 0.25, 10.0, 250.0);

        let bad_spread = if spread <= 0.0 { 1.0 } else { if spread > 6.0 { 1.0 } else { 0.0 } };
        let next_pos   = if want_buy > 0.5 { pos + qty } else { pos - qty };
        let bad_pos    = if abs(next_pos) > max_pos { 2.0 } else { 0.0 };
        let bad_qty    = if qty > max_qty { 4.0 } else { 0.0 };
        let notional   = qty * px * 0.01;
        let bad_not    = if notional > max_notional { 8.0 } else { 0.0 };

        let reject_mask = bad_spread + bad_pos + bad_qty + bad_not;
        let fire = if want_any > 0.5 { if reject_mask < 0.5 { 1.0 } else { 0.0 } } else { 0.0 };
        let order_side = if fire > 0.5 { side } else { 0.0 };
        return (order_side, qty, px, reject_mask);
    }
)">();
static_assert(l01q::audit(kStrategyRisk).branches == 0 && l01q::audit(kStrategyRisk).idivs == 0);

/// Consteval L01Q Black-Scholes Call Pricer + Analytical Greeks (0 branches, 0 idivs).
/// Inputs:  S (spot), K (strike), T (years), r (rate), sigma (vol)
/// Returns: (call_price, delta, gamma, vega)
inline constexpr auto kBlackScholesGreeks = l01q::compile<R"(
    fn bs_call_greeks(S: f64, K: f64, T: f64, r: f64, sigma: f64) -> (f64, f64, f64, f64) {
        let sqrtT = fast_sqrt(max(T, 0.0001));
        let sig_sqrtT = max(sigma * sqrtT, 0.0001);
        let d1 = (fast_log(S / K) + (r + 0.5 * sigma * sigma) * T) / sig_sqrtT;
        let d2 = d1 - sig_sqrtT;
        let nd1 = fast_norm_cdf(d1);
        let nd2 = fast_norm_cdf(d2);
        let disc = fast_exp(-r * T);
        let call_px = max(S * nd1 - K * disc * nd2, 0.0);
        // Standard normal PDF n(d1) = exp(-0.5 * d1^2) / sqrt(2*pi)
        let pdf = fast_exp(-0.5 * d1 * d1) * 0.3989422804014327;
        let gamma = pdf / (S * sig_sqrtT);
        let vega = S * pdf * sqrtT * 0.01; // per 1% vol move
        return (call_px, nd1, gamma, vega);
    }
)">();
static_assert(l01q::audit(kBlackScholesGreeks).branches == 0 && l01q::audit(kBlackScholesGreeks).idivs == 0);

/// Preset 1: Options Black-Scholes Vol Edge + Portfolio Delta/Gamma/Notional Risk
/// Uses the same 8-arg signature as equities so any preset can be edited live in the same slot:
///   (spot_ticks, mkt_opt_cents, fair_opt_cents, delta_x100, net_delta, max_delta, max_qty, max_notional)
/// Returns: (order_side [0=none,1=buy,2=sell], qty, px_cents, reject_mask)
///   reject_mask bits: 1=edge_too_small, 2=delta_limit, 4=qty_limit, 8=notional_limit
inline constexpr char kOptionsVolArbSrc[] = R"(
// L01Q Options Vol-Edge Strategy + Greeks Risk (0 branches, 0 idivs)
// Inputs:  spot_t, mkt_c, fair_c, delta_pct, net_delta, max_delta, max_qty, max_notional
// Returns: (order_side [0=none,1=buy,2=sell], qty, px_cents, reject_mask)
//   TRY: lower edge_min from 12.0 cents to 4.0, or tighten max_delta!
fn options_vol_arb(
    spot_t: f64, mkt_c: f64,
    fair_c: f64, delta_pct: f64,
    net_delta: f64,
    max_delta: f64, max_qty: f64, max_notional: f64
) -> (f64, f64, f64, f64) {
    let edge = fair_c - mkt_c;
    let edge_min = 12.0; // $0.12 minimum theoretical edge

    let want_buy  = if edge >  edge_min { 1.0 } else { 0.0 };
    let want_sell = if edge < -edge_min { 1.0 } else { 0.0 };
    let want_any  = max(want_buy, want_sell);

    let side = if want_buy > 0.5 { 1.0 } else { 2.0 };
    let qty  = clamp(abs(edge) * 2.0, 10.0, 200.0);
    let px   = mkt_c;

    // Portfolio Greeks & notional pre-trade risk (branchless bitmask)
    let opt_delta = delta_pct * 0.01;
    let next_delta = if want_buy > 0.5 { net_delta + qty * opt_delta } else { net_delta - qty * opt_delta };
    let bad_delta = if abs(next_delta) > max_delta { 2.0 } else { 0.0 };
    let bad_qty   = if qty > max_qty { 4.0 } else { 0.0 };
    let notional  = qty * (spot_t * 0.01) * opt_delta;
    let bad_not   = if notional > max_notional { 8.0 } else { 0.0 };

    let reject_mask = bad_delta + bad_qty + bad_not;
    let fire = if want_any > 0.5 { if reject_mask < 0.5 { 1.0 } else { 0.0 } } else { 0.0 };
    let order_side = if fire > 0.5 { side } else { 0.0 };
    return (order_side, qty, px, reject_mask);
}
)";

/// Preset 2: Options Delta-Neutral Gamma Scalper (auto-hedges underlying when |net_delta| breaches band)
inline constexpr char kOptionsGammaScalpSrc[] = R"(
// L01Q Delta-Neutral Gamma Scalper + Risk (0 branches, 0 idivs)
// Hedges underlying shares whenever portfolio net_delta drifts outside +/- band.
//   TRY: lower hedge_band from 80.0 to 25.0 to hedge aggressively on every tick!
fn options_gamma_scalp(
    spot_t: f64, mkt_c: f64,
    fair_c: f64, delta_pct: f64,
    net_delta: f64,
    max_delta: f64, max_qty: f64, max_notional: f64
) -> (f64, f64, f64, f64) {
    let hedge_band = 80.0;
    let need_sell = if net_delta >  hedge_band { 1.0 } else { 0.0 };
    let need_buy  = if net_delta < -hedge_band { 1.0 } else { 0.0 };
    let want_any  = max(need_buy, need_sell);

    // Hedge opposite to net_delta to flatten portfolio back toward 0
    let side = if need_buy > 0.5 { 1.0 } else { 2.0 };
    let qty  = clamp(abs(net_delta) * 0.5, 15.0, 250.0);
    let px   = spot_t;

    let bad_qty = if qty > max_qty { 4.0 } else { 0.0 };
    let notional = qty * (spot_t * 0.01);
    let bad_not = if notional > max_notional { 8.0 } else { 0.0 };
    let bad_delta = if abs(net_delta) > max_delta * 2.0 { 2.0 } else { 0.0 };

    let reject_mask = bad_delta + bad_qty + bad_not;
    let fire = if want_any > 0.5 { if reject_mask < 0.5 { 1.0 } else { 0.0 } } else { 0.0 };
    let order_side = if fire > 0.5 { side } else { 0.0 };
    return (order_side, qty, px, reject_mask);
}
)";

// =============================================================================
// Stop 4: Instrument Table (CRC32 Open-Addressed Map, 0 heap allocations)
// =============================================================================

inline constexpr std::size_t kNumInstruments = 8;
inline constexpr std::size_t kMapCapacity = 32;

inline constexpr std::array<l01q::map::FixedBytes<8>, kNumInstruments> kSymbols = {{
    l01q::map::FixedBytes<8>{"NVDA    "},
    l01q::map::FixedBytes<8>{"AAPL    "},
    l01q::map::FixedBytes<8>{"MSFT    "},
    l01q::map::FixedBytes<8>{"META    "},
    l01q::map::FixedBytes<8>{"AMZN    "},
    l01q::map::FixedBytes<8>{"GOOG    "},
    l01q::map::FixedBytes<8>{"TSLA    "},
    l01q::map::FixedBytes<8>{"AMD     "},
}};

inline constexpr std::array<uint32_t, kNumInstruments> kBaseTicks = {{
    14250, 22800, 41500, 58200, 19800, 17400, 25600, 15800
}};

struct SymbolTable {
    l01q::map::Map<l01q::map::FixedBytes<8>, uint32_t, kMapCapacity> map{};

    void init() noexcept {
        for (uint32_t i = 0; i < kNumInstruments; ++i) {
            map.insert(kSymbols[i], i);
        }
    }

    [[gnu::always_inline]] bool lookup(const l01q::map::FixedBytes<8>& sym, uint32_t& out_idx) const noexcept {
        auto res = map.find(sym);
        out_idx = res.rec;
        return res.ok;
    }

    /// Compute exact home slot index for visualization (matches l01q::map::Map hash).
    static std::size_t home_slot(const l01q::map::FixedBytes<8>& sym) noexcept {
        constexpr std::size_t mask = kMapCapacity - 1;
        constexpr unsigned shift = 64U - static_cast<unsigned>(std::countr_zero(kMapCapacity));
        return static_cast<std::size_t>(l01q::map::detail::hash_key(sym) >> shift) & mask;
    }
};

// =============================================================================
// Stop 5: Flat Pool-Allocated L2 Order Book (64B-aligned slots, zero malloc)
// =============================================================================

struct alignas(32) RestingOrder {
    uint64_t order_ref = 0;
    uint32_t price_ticks = 0;
    uint32_t shares = 0;
    uint16_t inst_idx = 0;
    uint8_t  side = 0;      // 'B' or 'S'
    uint8_t  active = 0;
};

struct BookBBO {
    uint32_t inst_idx = 0;
    uint32_t best_bid_ticks = 0;
    uint32_t best_bid_qty = 0;
    uint32_t best_ask_ticks = 0;
    uint32_t best_ask_qty = 0;
    uint64_t rx_tsc = 0;
    uint64_t seq = 0;
};

/// Single-instrument flat price ladder + contiguous order pool (no heap, no std::list).
struct FlatOrderBook {
    static constexpr std::size_t kLevels = 64;     // +/- 32 ticks around base_ticks
    static constexpr std::size_t kPoolSize = 512;

    uint32_t base_ticks = 14250;
    std::array<uint32_t, kLevels> bid_qty{};
    std::array<uint32_t, kLevels> ask_qty{};
    std::array<RestingOrder, kPoolSize> pool{};
    uint32_t pool_cursor = 0;
    uint32_t live_orders = 0;
    uint32_t last_slot_touched = 0;

    void reset(uint32_t base) noexcept {
        base_ticks = base;
        bid_qty.fill(0);
        ask_qty.fill(0);
        for (auto& o : pool) o.active = 0;
        pool_cursor = 0;
        live_orders = 0;
        last_slot_touched = 0;
    }

    [[gnu::always_inline]] int tick_to_lvl(uint32_t ticks) const noexcept {
        const int off = static_cast<int>(ticks) - static_cast<int>(base_ticks) + static_cast<int>(kLevels / 2);
        return (off >= 0 && off < static_cast<int>(kLevels)) ? off : -1;
    }

    [[gnu::always_inline]] uint32_t add_order(uint64_t ref, uint16_t inst, uint8_t side, uint32_t shares, uint32_t ticks) noexcept {
        const int lvl = tick_to_lvl(ticks);
        if (lvl < 0) return 0;
        const uint32_t slot = pool_cursor & (kPoolSize - 1);
        ++pool_cursor;
        auto& o = pool[slot];
        if (o.active) {
            const int old_lvl = tick_to_lvl(o.price_ticks);
            if (old_lvl >= 0) {
                auto& arr = (o.side == 'B') ? bid_qty : ask_qty;
                arr[static_cast<std::size_t>(old_lvl)] = (arr[static_cast<std::size_t>(old_lvl)] > o.shares)
                    ? (arr[static_cast<std::size_t>(old_lvl)] - o.shares) : 0;
            }
            if (live_orders > 0) --live_orders;
        }
        o = RestingOrder{ref, ticks, shares, inst, side, 1};
        if (side == 'B') bid_qty[static_cast<std::size_t>(lvl)] += shares;
        else             ask_qty[static_cast<std::size_t>(lvl)] += shares;
        ++live_orders;
        last_slot_touched = slot;
        return slot;
    }

    [[gnu::always_inline]] bool reduce_order(uint64_t ref, uint32_t qty) noexcept {
        for (uint32_t i = 0; i < kPoolSize; ++i) {
            auto& o = pool[i];
            if (o.active && o.order_ref == ref) {
                const uint32_t dec = std::min(qty, o.shares);
                o.shares -= dec;
                const int lvl = tick_to_lvl(o.price_ticks);
                if (lvl >= 0) {
                    auto& arr = (o.side == 'B') ? bid_qty : ask_qty;
                    arr[static_cast<std::size_t>(lvl)] = (arr[static_cast<std::size_t>(lvl)] > dec)
                        ? (arr[static_cast<std::size_t>(lvl)] - dec) : 0;
                }
                if (o.shares == 0) {
                    o.active = 0;
                    if (live_orders > 0) --live_orders;
                }
                last_slot_touched = i;
                return true;
            }
        }
        return false;
    }

    [[gnu::always_inline]] void snapshot_bbo(uint32_t inst_idx, BookBBO& out) const noexcept {
        out.inst_idx = inst_idx;
        out.best_bid_ticks = 0; out.best_bid_qty = 0;
        out.best_ask_ticks = 0; out.best_ask_qty = 0;
        for (int i = static_cast<int>(kLevels) - 1; i >= 0; --i) {
            if (bid_qty[static_cast<std::size_t>(i)] > 0) {
                out.best_bid_ticks = static_cast<uint32_t>(static_cast<int>(base_ticks) - static_cast<int>(kLevels / 2) + i);
                out.best_bid_qty = bid_qty[static_cast<std::size_t>(i)];
                break;
            }
        }
        for (int i = 0; i < static_cast<int>(kLevels); ++i) {
            if (ask_qty[static_cast<std::size_t>(i)] > 0) {
                out.best_ask_ticks = static_cast<uint32_t>(static_cast<int>(base_ticks) - static_cast<int>(kLevels / 2) + i);
                out.best_ask_qty = ask_qty[static_cast<std::size_t>(i)];
                break;
            }
        }
    }
};

// =============================================================================
// Stop 8: Outbound FIX 4.2 NewOrderSingle (35=D) Encoder with Fused Checksum
// =============================================================================

[[gnu::always_inline]] inline std::size_t encode_fix_new_order(
    std::span<uint8_t> dst,
    uint64_t cl_ord_id,
    const l01q::map::FixedBytes<8>& sym,
    uint8_t side_char, // '1' = Buy, '2' = Sell
    uint32_t qty,
    uint32_t price_ticks) noexcept {
    l01q::bytes::Writer w(dst);
    w.emit_lit("8=FIX.4.2\x01""35=D\x01""11=");
    w.emit_u64(cl_ord_id);
    w.emit_lit("\x01""55=");
    std::size_t slen = 8;
    while (slen > 0 && sym.bytes[slen - 1] == ' ') --slen;
    w.copy_fixed(std::span<const uint8_t>(sym.bytes.data(), slen), 0, slen);
    w.emit_lit("\x01""54=");
    w.emit_u8(side_char);
    w.emit_lit("\x01""38=");
    w.emit_u64(qty);
    w.emit_lit("\x01""44=");
    w.emit_u64(price_ticks / 100);
    w.emit_u8('.');
    w.emit_u64_padded<2>(price_ticks % 100);
    w.emit_lit("\x01""10=");
    const uint32_t csum = w.csum() & 255U;
    w.emit_u64_padded<3>(csum);
    w.emit_u8('\x01');
    return w.offset();
}

} // namespace itch
