#include <l0/l0.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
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
// L0 Kernels for HFT Pipelines (100% consteval-compiled, 0 branches, 0 div)
// =============================================================================

// Unified Single-Shot L0 HFT Strategy Engine:
// Combines Wire Decode + Fair-Value Edge Signal + Inventory-Skewed Sizing + Pre-Trade Risk Gate
// into ONE branchless straight-line L0 function returning `sized_qty` (or 0 if no order).
constexpr auto hft_tick_to_order_kernel = l0::compile<R"(
    fn tick_to_order(
        raw_hdr: u64,
        mkt_px: u64,
        raw_qty: u64,
        fair_px: u64,
        inv_skew_bps: u64,
        max_qty: u64,
        max_notional: u64,
        edge_bps: u64
    ) -> u64 {
        // 1. Wire header decode & BBO filter (msg_type == 2)
        let msg_type  = raw_hdr & 0xF;
        let side      = (raw_hdr >> 4) & 0x3;
        let is_bbo    = if msg_type == 2 { 1 } else { 0 };

        // 2. Fair-value edge signal (magic div / 10_000)
        let req_edge  = (fair_px * edge_bps) / 10_000;
        let buy_sig   = if (mkt_px + req_edge) < fair_px { 1 } else { 0 };
        let sell_sig  = if mkt_px > (fair_px + req_edge) { 1 } else { 0 };
        let signal    = select(side == 0, buy_sig, sell_sig);

        // 3. Inventory-skewed order sizing (magic div / 10_000)
        let scale_bps = clamp(10_000 - inv_skew_bps, 1_000, 10_000);
        let sized_qty = clamp((raw_qty * scale_bps) / 10_000, 10, max_qty);

        // 4. Pre-trade qty & notional risk gate
        let qty_ok    = if sized_qty <= max_qty { 1 } else { 0 };
        let not_ok    = if (sized_qty * mkt_px) <= max_notional { 1 } else { 0 };
        let fire      = (is_bbo & signal) & (qty_ok & not_ok);

        return if fire != 0 { sized_qty } else { 0 };
    }
)">();
static_assert(l0::audit(hft_tick_to_order_kernel).branches == 0);
static_assert(l0::audit(hft_tick_to_order_kernel).idivs == 0);

// Also keep the individual stage kernels for granular benchmarking
constexpr auto wire_decode_kernel = l0::compile<R"(
    fn decode_wire_route(hdr: u64) -> u64 {
        let msg_type = hdr & 0xF;
        let side     = (hdr >> 4) & 0x3;
        let sym_idx  = (hdr >> 12) & 0xF;
        let route    = (sym_idx << 8) | side;
        return if msg_type == 2 { route } else { 0xFFFF };
    }
)">();
static_assert(l0::audit(wire_decode_kernel).branches == 0);
static_assert(l0::audit(wire_decode_kernel).idivs == 0);

// Kernel 2: Branchless Market-Making Edge Signal in L0 (magic div / 10_000)
constexpr auto quote_signal_kernel = l0::compile<R"(
    fn should_trade(mkt_px: u64, fair_px: u64, side: u64, min_edge_bps: u64) -> u64 {
        let req_edge = (fair_px * min_edge_bps) / 10_000;
        let buy_sig  = if (mkt_px + req_edge) < fair_px { 1 } else { 0 };
        let sell_sig = if mkt_px > (fair_px + req_edge) { 1 } else { 0 };
        return select(side == 0, buy_sig, sell_sig);
    }
)">();
static_assert(l0::audit(quote_signal_kernel).branches == 0);
static_assert(l0::audit(quote_signal_kernel).idivs == 0);

// Kernel 3: Branchless Pre-Trade Risk Gate in L0 (qty, notional, signal & map hit)
constexpr auto pretrade_risk_kernel = l0::compile<R"(
    fn risk_gate(signal: u64, map_ok: u64, qty: u64, max_qty: u64, px: u64, max_notional: u64) -> u64 {
        let qty_ok = if qty <= max_qty { 1 } else { 0 };
        let not_ok = if (qty * px) <= max_notional { 1 } else { 0 };
        return (signal & map_ok) & (qty_ok & not_ok);
    }
)">();
static_assert(l0::audit(pretrade_risk_kernel).branches == 0);
static_assert(l0::audit(pretrade_risk_kernel).idivs == 0);

// Kernel 4: Branchless Inventory-Skewed Order Sizing in L0 (magic div / 10_000)
constexpr auto order_size_kernel = l0::compile<R"(
    fn size_order(raw_qty: u64, max_qty: u64, inv_skew_bps: u64) -> u64 {
        // Scale down size by inventory skew (clamped to [1000, 10000] bps = 10%..100%)
        let scale_bps = clamp(10_000 - inv_skew_bps, 1_000, 10_000);
        let scaled    = (raw_qty * scale_bps) / 10_000;
        return clamp(scaled, 10, max_qty);
    }
)">();
static_assert(l0::audit(order_size_kernel).branches == 0);
static_assert(l0::audit(order_size_kernel).idivs == 0);

// =============================================================================
// Auto-Packed Wire / Pipeline Data Structures
// =============================================================================

using WireHeader = l0::bits::BitField<
    uint32_t,
    l0::bits::BitSpec<"msg_type", 4>,
    l0::bits::BitSpec<"side",     2>,
    l0::bits::BitSpec<"venue",    6>,
    l0::bits::BitSpec<"sym_idx",  4>,
    l0::bits::BitSpec<"seq",     16>
>;
static_assert(WireHeader::used_bits == 32);

using MdEvent = l0::PackedStruct<
    l0::Field<"flags",    uint8_t>,
    l0::Field<"price",    uint64_t>,
    l0::Field<"side",     uint8_t>,
    l0::Field<"qty",      uint32_t>,
    l0::Field<"sym_idx",  uint8_t>,
    l0::Field<"venue",    uint8_t>
>;
static_assert(MdEvent::naive_size == 32 && MdEvent::packed_size == 16);

using OrderCmd = l0::PackedStruct<
    l0::Field<"side",     uint8_t>,
    l0::Field<"price",    uint64_t>,
    l0::Field<"sym_idx",  uint8_t>,
    l0::Field<"qty",      uint32_t>,
    l0::Field<"clord_id", uint64_t>
>;
static_assert(OrderCmd::naive_size == 32 && OrderCmd::packed_size == 24);

struct RiskLimit {
    uint64_t max_order_qty;
    uint64_t max_notional;
    uint32_t edge_bps;
};

struct RefPrice {
    uint64_t fair_price;
    uint64_t inv_skew_bps;
};

// Zero-allocation FIX 4.2 NewOrderSingle encoder with fused Tag-10 checksum
inline std::size_t encode_fix_order(
    std::span<uint8_t> out_buf,
    const std::array<char, 4>& sym,
    const OrderCmd& ord) noexcept {
    l0::bytes::Writer w(out_buf);
    w.emit_lit("8=FIX.4.2\x01" "35=D\x01" "11=");
    w.emit_u64(ord.get<"clord_id">());
    w.emit_lit("\x01" "55=");
    w.copy_fixed(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sym.data()), 4), 0, 4);
    w.emit_lit("\x01" "54=");
    w.emit_u8(static_cast<uint8_t>(ord.get<"side">() == 0 ? '1' : '2'));
    w.emit_lit("\x01" "38=");
    w.emit_u64(ord.get<"qty">());
    w.emit_lit("\x01" "44=");
    w.emit_u64(ord.get<"price">());
    w.emit_lit("\x01" "10=");
    const uint32_t csum = w.csum() & 255U;
    w.emit_u64_padded<3>(csum);
    w.emit_u8('\x01');
    return w.offset();
}

int main() {
    std::cout << "========================================================\n"
              << "  L0 HFT Pipeline Examples (4 L0 Kernels, 0 branches)\n"
              << "========================================================\n\n";

    constexpr std::array<l0::map::FixedBytes<4>, 4> kSymbols = {
        l0::map::FixedBytes<4>("AAPL"),
        l0::map::FixedBytes<4>("NVDA"),
        l0::map::FixedBytes<4>("MSFT"),
        l0::map::FixedBytes<4>("META")
    };
    constexpr std::array<std::array<char, 4>, 4> kSymChars = {{
        {'A','A','P','L'}, {'N','V','D','A'}, {'M','S','F','T'}, {'M','E','T','A'}
    }};

    l0::map::Map<l0::map::FixedBytes<4>, RiskLimit, 64> risk_map;
    L0_CHECK(risk_map.insert(kSymbols[0], {1000, 200'000'000, 10}));
    L0_CHECK(risk_map.insert(kSymbols[1], { 800, 200'000'000, 15}));
    L0_CHECK(risk_map.insert(kSymbols[2], { 800, 200'000'000, 10}));
    L0_CHECK(risk_map.insert(kSymbols[3], { 800, 200'000'000, 12}));

    l0::lockfree::SeqLock<RefPrice> fair_sq;
    l0::lockfree::seqlock_tx fair_tx(fair_sq);
    fair_tx.write(RefPrice{100'000, 2'000}); // fair_px=100,000, 20% inventory skew

    // -------------------------------------------------------------------------
    // 3-Stage Pinned Streaming Pipeline Driven by All 4 L0 Kernels
    // -------------------------------------------------------------------------
    {
        l0::lockfree::SpscChannel<MdEvent, 1024>  md_ch;
        l0::lockfree::SpscChannel<OrderCmd, 1024> ord_ch;

        constexpr uint64_t kTotalTicks = 50'000;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> ticks_processed{0};
        std::atomic<uint64_t> orders_encoded{0};
        std::atomic<uint64_t> total_fix_bytes{0};

        // Stage 0 (Core 0): Uses L0 `wire_decode_kernel`
        auto feed_stage = l0::thread::make_stage<"feed_handler", 0, l0::thread::Writes<"md_ch">>(
            [tx = l0::lockfree::spsc_tx(md_ch), sent = uint64_t{0}]() mutable -> bool {
                if (sent >= kTotalTicks) return false;
                WireHeader hdr{};
                hdr.set<"msg_type">(2);
                hdr.set<"side">(static_cast<uint32_t>(sent & 1));
                hdr.set<"venue">(3);
                hdr.set<"sym_idx">(static_cast<uint32_t>(sent & 3));
                hdr.set<"seq">(static_cast<uint32_t>(sent & 0xFFFF));

                // Decode wire header in L0 kernel!
                const uint64_t route = wire_decode_kernel(hdr.raw());
                const uint8_t sym_idx = static_cast<uint8_t>((route >> 8) & 0xF);
                const uint8_t side    = static_cast<uint8_t>(route & 0x3);

                MdEvent ev{};
                ev.set<"side">(side);
                ev.set<"sym_idx">(sym_idx);
                ev.set<"venue">(3);
                ev.set<"qty">(static_cast<uint32_t>(100 + (sent & 63) * 10));
                const uint64_t offset = ((sent & 3) == 0) ? 250ULL : 20ULL;
                const uint64_t px = (side == 0) ? (100'000 - offset) : (100'000 + offset);
                ev.set<"price">(px);

                bool pushed = false;
                l0::lockfree::run_checked_kernel([&](l0::lockfree::spsc_tx<MdEvent, 1024>& t) {
                    pushed = t.stage(ev);
                    return t.commit();
                }, tx);
                if (pushed) ++sent;
                return pushed;
            });

        // Stage 1 (Core 1): Uses L0 `quote_signal_kernel`, `pretrade_risk_kernel`, & `order_size_kernel`
        auto strat_stage = l0::thread::make_stage<"strategy", 1, l0::thread::Writes<"ord_ch">>(
            [rx = l0::lockfree::spsc_rx(md_ch),
             tx = l0::lockfree::spsc_tx(ord_ch),
             sq = l0::lockfree::seqlock_rx(fair_sq),
             &risk_map, &kSymbols, &ticks_processed,
             clord = uint64_t{1}]() mutable -> bool {
                bool did_work = false;
                l0::lockfree::run_checked_kernel([&](l0::lockfree::spsc_rx<MdEvent, 1024>& r,
                                                     l0::lockfree::spsc_tx<OrderCmd, 1024>& t) {
                    if (!t.has_space()) {
                        return l0::lockfree::commit_bundle(r.commit(), t.commit());
                    }
                    auto [ok, ev] = r.try_pop();
                    if (ok) {
                        did_work = true;
                        const auto sym = kSymbols[ev.get<"sym_idx">() & 3];
                        auto [found, lim] = risk_map.find(sym);
                        const RefPrice ref = sq.read();

                        // 1. L0 signal kernel (branchless)
                        const uint64_t sig = quote_signal_kernel(
                            ev.get<"price">(), ref.fair_price, ev.get<"side">(), lim.edge_bps);
                        // 2. L0 order sizing kernel (branchless, inventory-skewed)
                        const uint64_t sized_qty = order_size_kernel(
                            ev.get<"qty">(), lim.max_order_qty, ref.inv_skew_bps);
                        // 3. L0 pre-trade risk gate (branchless)
                        const uint64_t fire = pretrade_risk_kernel(
                            sig, static_cast<uint64_t>(found),
                            sized_qty, lim.max_order_qty,
                            ev.get<"price">(), lim.max_notional);

                        OrderCmd cmd{};
                        cmd.set<"side">(ev.get<"side">());
                        cmd.set<"price">(ev.get<"price">());
                        cmd.set<"sym_idx">(ev.get<"sym_idx">());
                        cmd.set<"qty">(static_cast<uint32_t>(sized_qty));
                        cmd.set<"clord_id">(clord);

                        if (t.stage_if(fire != 0, cmd)) {
                            ++clord;
                        }
                        ticks_processed.fetch_add(1, std::memory_order_release);
                    }
                    return l0::lockfree::commit_bundle(r.commit(), t.commit());
                }, rx, tx);
                return did_work;
            });

        // Stage 2 (Core 2): FIX 4.2 Gateway with fused checksum + SWAR find_byte
        auto gw_stage = l0::thread::make_stage<"fix_gateway", 2, l0::thread::Writes<>>(
            [rx = l0::lockfree::spsc_rx(ord_ch),
             &kSymChars, &ticks_processed, &orders_encoded, &total_fix_bytes, &stop]() mutable -> bool {
                bool did_work = false;
                std::array<uint8_t, 128> fix_buf{};
                l0::lockfree::run_checked_kernel([&](l0::lockfree::spsc_rx<OrderCmd, 1024>& r) {
                    auto [ok, cmd] = r.try_pop();
                    if (ok) {
                        did_work = true;
                        const std::size_t len = encode_fix_order(
                            fix_buf, kSymChars[cmd.get<"sym_idx">() & 3], cmd);
                        const std::size_t first_soh = l0::bytes::find_byte(
                            std::span<const uint8_t>(fix_buf.data(), len), 0, '\x01');
                        L0_CHECK(first_soh == 9);
                        orders_encoded.fetch_add(1, std::memory_order_relaxed);
                        total_fix_bytes.fetch_add(len, std::memory_order_relaxed);
                    }
                    return r.commit();
                }, rx);

                if (!did_work && ticks_processed.load(std::memory_order_acquire) >= kTotalTicks) {
                    stop.store(true, std::memory_order_relaxed);
                }
                return did_work;
            });

        l0::thread::run_pipeline(stop, std::move(feed_stage), std::move(strat_stage), std::move(gw_stage));

        std::cout << "[1] 3-Stage Pinned Pipeline (4 L0 Kernels + SPSC + SeqLock + CRC32 Map + FIX):\n"
                  << "    Ticks processed: " << ticks_processed.load() << '\n'
                  << "    Orders fired:    " << orders_encoded.load()
                  << " (" << total_fix_bytes.load() << " FIX bytes encoded)\n\n";
        L0_CHECK(ticks_processed.load() == kTotalTicks);
        L0_CHECK(orders_encoded.load() == kTotalTicks / 4);
    }

    // -------------------------------------------------------------------------
    // L0 HFT Kernel Benchmarks
    // -------------------------------------------------------------------------
    std::cout << "=== L0 HFT Kernel Micro-Benchmarks ===\n";

    l0::bench("L0 hft_tick_to_order (ALL-IN-1)", [&](std::size_t i) {
        const uint64_t hdr = static_cast<uint64_t>(2U | ((i & 1) << 4) | ((i & 3) << 12));
        return hft_tick_to_order_kernel(hdr, 99'700 + (i & 511), 300, 100'000, 2'000, 1000, 200'000'000, 15);
    });
    l0::bench("L0 wire_decode_kernel", [&](std::size_t i) {
        return wire_decode_kernel(static_cast<uint64_t>(2U | ((i & 3) << 4) | ((i & 3) << 12)));
    });
    l0::bench("L0 quote_signal_kernel", [&](std::size_t i) {
        return quote_signal_kernel(99'700 + (i & 511), 100'000, i & 1, 15);
    });
    l0::bench("L0 order_size_kernel", [&](std::size_t i) {
        return order_size_kernel(100 + (i & 511), 1000, 2'000);
    });
    l0::bench("L0 pretrade_risk_kernel", [&](std::size_t i) {
        return pretrade_risk_kernel(1, 1, 200 + (i & 255), 1000, 100'000, 200'000'000);
    });
    l0::bench("HFT CRC32 RiskMap::find (hit)", [&](std::size_t i) {
        auto [ok, lim] = risk_map.find(kSymbols[i & 3]);
        return ok ? lim.max_order_qty : 0ULL;
    });

    std::array<uint8_t, 128> fix_buf{};
    OrderCmd sample_ord{};
    sample_ord.set<"side">(0);
    sample_ord.set<"price">(100'250);
    sample_ord.set<"sym_idx">(1);
    sample_ord.set<"qty">(500);
    l0::bench("HFT FIX NewOrderSingle + csum", [&](std::size_t i) {
        sample_ord.set<"clord_id">(1'000'000 + i);
        return encode_fix_order(fix_buf, kSymChars[1], sample_ord);
    });

    std::cout << "\n[OK] All 4 L0 HFT kernels & pipeline passed!\n";
    return 0;
}
