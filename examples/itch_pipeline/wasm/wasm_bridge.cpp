// WebAssembly Bridge for the 8-Stop Nasdaq ITCH 5.0 + Options Quant Visualizer
// Shares the exact C++23 ITCH decoder, CRC32 map, flat pool book, consteval L01Q Black-Scholes
// pricer/Greeks, and FIX encoder from ../itch_core.h, plus live-editable .l01q strategy/risk kernels.

#include "../itch_core.h"
#include <l01q/runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define L01Q_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define L01Q_EXPORT extern "C"
#endif

namespace {

itch::SymbolTable g_syms{};
std::array<itch::FlatOrderBook, itch::kNumInstruments> g_books{};
std::array<int64_t, itch::kNumInstruments> g_pos{};
std::array<double, itch::kNumInstruments> g_net_delta{};
std::array<int64_t, itch::kNumInstruments> g_opt_pos{};
std::unique_ptr<l01q::RuntimeProgram> g_risk_prog{};
std::string g_json_buf{};

uint64_t g_seq = 0;
uint64_t g_order_ref_seq = 100001;
uint64_t g_fix_id = 1;
uint64_t g_ring_head = 0;
uint64_t g_ring_tail = 0;
uint64_t g_orders_fired = 0;
uint64_t g_orders_rejected = 0;
uint64_t g_rng = 0xCAFEBABE12345678ULL;

struct VisSlot {
    bool occupied = false;
    std::string sym{};
    uint32_t inst_idx = 0;
};
std::array<VisSlot, itch::kMapCapacity> g_vis_slots{};

uint64_t next_rng() noexcept {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return g_rng;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == 0x01) out += "|";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

std::string trim_sym(const l01q::map::FixedBytes<8>& fb) {
    std::size_t n = 8;
    while (n > 0 && fb.bytes[n - 1] == ' ') --n;
    return std::string(reinterpret_cast<const char*>(fb.bytes.data()), n);
}

void build_vis_slots() {
    for (auto& s : g_vis_slots) s = VisSlot{};
    for (uint32_t i = 0; i < itch::kNumInstruments; ++i) {
        std::size_t idx = itch::SymbolTable::home_slot(itch::kSymbols[i]);
        for (std::size_t p = 0; p < itch::kMapCapacity; ++p) {
            if (!g_vis_slots[idx].occupied) {
                g_vis_slots[idx] = {true, trim_sym(itch::kSymbols[i]), i};
                break;
            }
            idx = (idx + 1) & (itch::kMapCapacity - 1);
        }
    }
}

void seed_books() {
    for (uint32_t inst = 0; inst < itch::kNumInstruments; ++inst) {
        g_books[inst].reset(itch::kBaseTicks[inst]);
        g_pos[inst] = 0;
        g_opt_pos[inst] = 200; // seed slight long call inventory so Gamma Scalper has live Delta
        g_net_delta[inst] = 105.0;
        const uint32_t base = itch::kBaseTicks[inst];
        for (int lvl = 1; lvl <= 6; ++lvl) {
            const uint32_t bq = static_cast<uint32_t>(120 + (next_rng() % 280));
            const uint32_t aq = static_cast<uint32_t>(120 + (next_rng() % 280));
            g_books[inst].add_order(g_order_ref_seq++, static_cast<uint16_t>(inst), 'B', bq, base - static_cast<uint32_t>(lvl));
            g_books[inst].add_order(g_order_ref_seq++, static_cast<uint16_t>(inst), 'S', aq, base + static_cast<uint32_t>(lvl));
        }
    }
}

} // namespace

L01Q_EXPORT const char* itch_default_kernel() {
    return itch::kDefaultRiskStrategySrc;
}

L01Q_EXPORT const char* itch_preset_source(int preset_idx) {
    if (preset_idx == 1) return itch::kOptionsVolArbSrc;
    if (preset_idx == 2) return itch::kOptionsGammaScalpSrc;
    return itch::kDefaultRiskStrategySrc;
}

L01Q_EXPORT const char* itch_compile_risk(const char* src) {
    auto res = l01q::compile_runtime(src ? src : "");
    if (!res) {
        g_json_buf = std::string("{\"ok\":false,\"error\":\"") + json_escape(res.error().message) + "\"}";
        return g_json_buf.c_str();
    }
    const auto& ir = res->ir;
    if (ir.param_count != 8 || ir.ret_count != 4) {
        g_json_buf = "{\"ok\":false,\"error\":\"Expected fn(8 f64 params) -> (f64, f64, f64, f64)\"}";
        return g_json_buf.c_str();
    }
    const auto a = res->audit();
    g_risk_prog = std::make_unique<l01q::RuntimeProgram>(std::move(*res));
    std::ostringstream os;
    os << "{\"ok\":true,\"audit\":{"
       << "\"branches\":" << a.branches
       << ",\"idivs\":" << a.idivs
       << ",\"selects\":" << a.selects
       << ",\"regs\":" << a.regs
       << ",\"instrs\":" << a.instrs
       << "}}";
    g_json_buf = os.str();
    return g_json_buf.c_str();
}

L01Q_EXPORT const char* itch_init() {
    g_syms.init();
    build_vis_slots();
    g_seq = 0;
    g_order_ref_seq = 100001;
    g_fix_id = 1;
    g_ring_head = 0;
    g_ring_tail = 0;
    g_orders_fired = 0;
    g_orders_rejected = 0;
    seed_books();
    return itch_compile_risk(itch::kDefaultRiskStrategySrc);
}

/// Process one ITCH 5.0 wire packet through all 8 stops (+ live L01Q Options Black-Scholes & Greeks).
/// mode: 0 = Equities Book Imbalance, 1 = Options BS Vol Edge + Delta Risk, 2 = Options Delta-Hedge Gamma Scalper
L01Q_EXPORT const char* itch_process_packet(
    int msg_type_idx, int inst_idx, int side_idx, int shares, int tick_offset,
    int mode, double vol_pct, double ttm_days,
    double max_pos, double max_qty, double max_notional) {
    if (!g_risk_prog) itch_init();

    const uint32_t inst = (inst_idx >= 0 && inst_idx < static_cast<int>(itch::kNumInstruments))
        ? static_cast<uint32_t>(inst_idx)
        : static_cast<uint32_t>(next_rng() & 7ULL);

    auto& book = g_books[inst];
    const bool is_bid = (side_idx == 0) ? true : ((side_idx == 1) ? false : ((next_rng() & 1ULL) == 0));
    const uint32_t qty = (shares > 0) ? static_cast<uint32_t>(shares) : static_cast<uint32_t>(80 + (next_rng() % 380));

    int off = tick_offset;
    if (off == -999) {
        const int dist = 1 + static_cast<int>(next_rng() % 4);
        off = is_bid ? -dist : dist;
    }
    const uint32_t target_ticks = static_cast<uint32_t>(
        std::clamp(static_cast<int>(itch::kBaseTicks[inst]) + off, 100, 1000000));

    uint64_t ref = g_order_ref_seq++;
    if (msg_type_idx == 1 || msg_type_idx == 2) {
        for (uint32_t i = 0; i < itch::FlatOrderBook::kPoolSize; ++i) {
            const uint32_t idx = (book.pool_cursor - 1 - i) & (itch::FlatOrderBook::kPoolSize - 1);
            if (book.pool[idx].active) { ref = book.pool[idx].order_ref; break; }
        }
    }

    // Stop 1: Encode genuine Nasdaq ITCH 5.0 big-endian wire packet
    itch::DecodedMsg tx{};
    tx.stock_locate = static_cast<uint16_t>(inst + 1);
    tx.tracking_num = static_cast<uint16_t>((++g_seq) & 0xFFFFULL);
    tx.timestamp_ns = 34200000000000ULL + g_seq * 250ULL;
    tx.order_ref = ref;
    tx.side = is_bid ? 'B' : 'S';
    tx.shares = qty;
    tx.stock = itch::kSymbols[inst];
    tx.price4 = target_ticks * 100U;

    std::array<uint8_t, 36> wire{};
    std::size_t wire_len = 0;
    if (msg_type_idx == 1)      wire_len = itch::encode_cancel_order(wire.data(), tx);
    else if (msg_type_idx == 2) wire_len = itch::encode_exec_order(wire.data(), tx, g_seq);
    else                        wire_len = itch::encode_add_order(wire.data(), tx);

    // Stop 3: UB-free decode + L01Q consteval magic-div price->ticks
    itch::DecodedMsg dec{};
    itch::decode_itch(wire.data(), wire_len, dec);
    const uint64_t decoded_ticks = (dec.msg_type == 'A') ? itch::kPriceToTicks(dec.price4) : 0;

    // Stop 4: CRC32 open-addressed symbol lookup
    const auto sym_key = (dec.msg_type == 'A') ? dec.stock : itch::kSymbols[inst];
    uint32_t found_inst = inst;
    g_syms.lookup(sym_key, found_inst);
    const std::size_t home = itch::SymbolTable::home_slot(sym_key);
    std::size_t probes = 1;
    std::size_t found_slot = home;
    for (std::size_t p = 0; p < itch::kMapCapacity; ++p) {
        const std::size_t s = (home + p) & (itch::kMapCapacity - 1);
        if (g_vis_slots[s].occupied && g_vis_slots[s].inst_idx == found_inst) {
            found_slot = s;
            probes = p + 1;
            break;
        }
    }

    // Stop 5: Flat pool L2 order book update + BBO snapshot
    uint32_t pool_slot = 0;
    if (dec.msg_type == 'A') {
        pool_slot = book.add_order(dec.order_ref, static_cast<uint16_t>(found_inst),
                                   dec.side, dec.shares, static_cast<uint32_t>(decoded_ticks));
    } else {
        book.reduce_order(dec.order_ref, dec.shares);
        pool_slot = book.last_slot_touched;
    }
    itch::BookBBO bbo{};
    book.snapshot_bbo(found_inst, bbo);

    // Stop 7: SPSC Ring handoff (Core 0 release -> Core 1 acquire)
    const uint64_t ring_slot = g_ring_head & 15ULL;
    ++g_ring_head;
    ++g_ring_tail;

    // Quant Pricing: L01Q consteval Black-Scholes Call Pricer + Analytical Greeks (0 branches, 0 idivs)
    const uint32_t mid_ticks = (bbo.best_bid_ticks > 0 && bbo.best_ask_ticks > 0)
        ? ((bbo.best_bid_ticks + bbo.best_ask_ticks) / 2U)
        : itch::kBaseTicks[found_inst];
    const double spot = static_cast<double>(mid_ticks) * 0.01;
    const double strike = static_cast<double>(itch::kBaseTicks[found_inst]) * 0.01;
    const double T = std::max(ttm_days, 1.0) / 365.0;
    const double sigma = std::clamp(vol_pct, 5.0, 200.0) * 0.01;
    auto [fair_px, bs_delta, bs_gamma, bs_vega] = itch::kBlackScholesGreeks(spot, strike, T, 0.045, sigma);

    // Simulated exchange option quote (fair value + realistic +/- $0.35 stale-quote mispricing)
    const double noise_cents = static_cast<double>(static_cast<int64_t>(next_rng() % 71ULL) - 35);
    const double fair_cents = fair_px * 100.0;
    const double mkt_cents = std::max(5.0, std::round(fair_cents + noise_cents));
    const double edge_cents = fair_cents - mkt_cents;

    // Update live portfolio net Delta from underlying spot & option inventory
    g_net_delta[found_inst] = static_cast<double>(g_pos[found_inst]) + static_cast<double>(g_opt_pos[found_inst]) * bs_delta;

    // Stop 8: Live-compiled L01Q Strategy + Pre-Trade Risk + FIX 4.2 encode
    std::array<uint64_t, 8> args{};
    if (mode == 0) {
        args = {{
            std::bit_cast<uint64_t>(static_cast<double>(bbo.best_bid_ticks)),
            std::bit_cast<uint64_t>(static_cast<double>(bbo.best_bid_qty)),
            std::bit_cast<uint64_t>(static_cast<double>(bbo.best_ask_ticks)),
            std::bit_cast<uint64_t>(static_cast<double>(bbo.best_ask_qty)),
            std::bit_cast<uint64_t>(static_cast<double>(g_pos[found_inst])),
            std::bit_cast<uint64_t>(max_pos),
            std::bit_cast<uint64_t>(max_qty),
            std::bit_cast<uint64_t>(max_notional),
        }};
    } else {
        args = {{
            std::bit_cast<uint64_t>(static_cast<double>(mid_ticks)),
            std::bit_cast<uint64_t>(mkt_cents),
            std::bit_cast<uint64_t>(fair_cents),
            std::bit_cast<uint64_t>(bs_delta * 100.0),
            std::bit_cast<uint64_t>(g_net_delta[found_inst]),
            std::bit_cast<uint64_t>(max_pos), // acts as max_delta in Options modes
            std::bit_cast<uint64_t>(max_qty),
            std::bit_cast<uint64_t>(max_notional),
        }};
    }

    const auto out = g_risk_prog->eval(args);
    const int order_side = static_cast<int>(std::llround(out.as_f64(0)));
    const uint32_t order_qty = static_cast<uint32_t>(std::max(0LL, std::llround(out.as_f64(1))));
    const uint32_t order_px = static_cast<uint32_t>(std::max(0LL, std::llround(out.as_f64(2))));
    const int reject_mask = static_cast<int>(std::llround(out.as_f64(3)));

    std::string fix_str;
    uint32_t fix_csum = 0;
    std::size_t fix_len = 0;
    if (order_side == 1 || order_side == 2) {
        std::array<uint8_t, 128> fbuf{};
        fix_len = itch::encode_fix_new_order(
            fbuf, g_fix_id++, sym_key, order_side == 1 ? '1' : '2', order_qty, order_px);
        fix_str.assign(reinterpret_cast<const char*>(fbuf.data()), fix_len);
        if (fix_len >= 4) {
            fix_csum = static_cast<uint32_t>(std::atoi(fix_str.c_str() + fix_len - 4));
        }
        if (mode == 1) {
            g_opt_pos[found_inst] += (order_side == 1) ? static_cast<int64_t>(order_qty) : -static_cast<int64_t>(order_qty);
        } else {
            g_pos[found_inst] += (order_side == 1) ? static_cast<int64_t>(order_qty) : -static_cast<int64_t>(order_qty);
        }
        g_net_delta[found_inst] = static_cast<double>(g_pos[found_inst]) + static_cast<double>(g_opt_pos[found_inst]) * bs_delta;
        ++g_orders_fired;
    } else if (reject_mask > 0) {
        ++g_orders_rejected;
    }

    const auto audit = g_risk_prog->audit();
    constexpr auto bs_audit = l01q::audit(itch::kBlackScholesGreeks);

    std::ostringstream os;
    os << "{";
    os << "\"seq\":" << g_seq << ",\"mode\":" << mode;
    os << ",\"wire_len\":" << wire_len << ",\"wire_hex\":[";
    for (std::size_t i = 0; i < wire_len; ++i) {
        if (i) os << ",";
        os << static_cast<int>(wire[i]);
    }
    os << "]";
    os << ",\"decoded\":{"
       << "\"type\":\"" << static_cast<char>(dec.msg_type) << "\""
       << ",\"locate\":" << dec.stock_locate
       << ",\"tracking\":" << dec.tracking_num
       << ",\"ts_ns\":" << dec.timestamp_ns
       << ",\"order_ref\":" << dec.order_ref
       << ",\"side\":\"" << static_cast<char>(dec.side) << "\""
       << ",\"shares\":" << dec.shares
       << ",\"stock\":\"" << trim_sym(sym_key) << "\""
       << ",\"price4\":" << dec.price4
       << ",\"ticks\":" << decoded_ticks
       << "}";

    os << ",\"map\":{"
       << "\"home\":" << home << ",\"slot\":" << found_slot
       << ",\"probes\":" << probes << ",\"inst_idx\":" << found_inst << ",\"slots\":[";
    for (std::size_t i = 0; i < itch::kMapCapacity; ++i) {
        if (i) os << ",";
        os << "{\"occ\":" << (g_vis_slots[i].occupied ? 1 : 0)
           << ",\"sym\":\"" << g_vis_slots[i].sym << "\""
           << ",\"idx\":" << g_vis_slots[i].inst_idx << "}";
    }
    os << "]}";

    os << ",\"book\":{"
       << "\"inst\":\"" << trim_sym(sym_key) << "\""
       << ",\"live\":" << book.live_orders
       << ",\"pool_slot\":" << pool_slot
       << ",\"bbo\":{\"bid_t\":" << bbo.best_bid_ticks << ",\"bid_q\":" << bbo.best_bid_qty
       << ",\"ask_t\":" << bbo.best_ask_ticks << ",\"ask_q\":" << bbo.best_ask_qty << "}"
       << ",\"bids\":[";
    int bc = 0;
    for (int i = static_cast<int>(itch::FlatOrderBook::kLevels) - 1; i >= 0 && bc < 6; --i) {
        if (book.bid_qty[static_cast<std::size_t>(i)] > 0) {
            if (bc++) os << ",";
            const int tk = static_cast<int>(book.base_ticks) - static_cast<int>(itch::FlatOrderBook::kLevels / 2) + i;
            os << "[" << tk << "," << book.bid_qty[static_cast<std::size_t>(i)] << "]";
        }
    }
    os << "],\"asks\":[";
    int ac = 0;
    for (int i = 0; i < static_cast<int>(itch::FlatOrderBook::kLevels) && ac < 6; ++i) {
        if (book.ask_qty[static_cast<std::size_t>(i)] > 0) {
            if (ac++) os << ",";
            const int tk = static_cast<int>(book.base_ticks) - static_cast<int>(itch::FlatOrderBook::kLevels / 2) + i;
            os << "[" << tk << "," << book.ask_qty[static_cast<std::size_t>(i)] << "]";
        }
    }
    os << "],\"pool\":[";
    for (std::size_t i = 0; i < 64; ++i) {
        if (i) os << ",";
        const auto& o = book.pool[i];
        os << (o.active ? (o.side == 'B' ? 1 : 2) : 0);
    }
    os << "]}";

    os << ",\"ring\":{\"head\":" << g_ring_head << ",\"tail\":" << g_ring_tail << ",\"slot\":" << ring_slot << "}";

    os << ",\"opt\":{"
       << "\"spot\":" << spot << ",\"strike\":" << strike
       << ",\"fair\":" << fair_px << ",\"mkt\":" << (mkt_cents * 0.01)
       << ",\"edge\":" << (edge_cents * 0.01)
       << ",\"delta\":" << bs_delta << ",\"gamma\":" << bs_gamma << ",\"vega\":" << bs_vega
       << ",\"net_delta\":" << g_net_delta[found_inst]
       << ",\"opt_pos\":" << g_opt_pos[found_inst]
       << ",\"bs_branches\":" << bs_audit.branches
       << ",\"bs_idivs\":" << bs_audit.idivs
       << "}";

    os << ",\"risk\":{"
       << "\"side\":" << order_side << ",\"qty\":" << order_qty << ",\"px\":" << order_px
       << ",\"reject_mask\":" << reject_mask
       << ",\"pos\":" << g_pos[found_inst]
       << ",\"fired_total\":" << g_orders_fired << ",\"rej_total\":" << g_orders_rejected
       << ",\"fix\":\"" << json_escape(fix_str) << "\""
       << ",\"fix_len\":" << fix_len << ",\"fix_csum\":" << fix_csum
       << "}";

    os << ",\"audit\":{"
       << "\"branches\":" << audit.branches << ",\"idivs\":" << audit.idivs
       << ",\"selects\":" << audit.selects << ",\"regs\":" << audit.regs << ",\"instrs\":" << audit.instrs
       << "}";
    os << "}";

    g_json_buf = os.str();
    return g_json_buf.c_str();
}
