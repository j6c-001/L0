#include <l0/l0.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#define L0_CHECK(cond)                                                              \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "L0_CHECK failed at line " << __LINE__ << ": " #cond "\n"; \
            std::abort();                                                           \
        }                                                                           \
    } while (false)

// =============================================================================
// 100% L0-Authored HFT Strategy Kernel:
//   - bitfield WireTick & OrderWire (compile-time width overflow checked, BMI bextr)
//   - spsc_rx.try_pop() & spsc_tx.stage_if() with compile-time static commit() check
//   - seqlock_rx.read() & map.find() (branchless zero-page miss safety)
//   - magic-number division (/ 10_000) & 0 branches
// =============================================================================
constexpr auto hft_strategy = l0::compile<R"(
    bitfield WireTick : u64 {
        msg_type: 4,
        side:     2,
        sym_idx:  4,
        qty:     14,
        price:   40
    }

    bitfield OrderWire : u64 {
        side:     2,
        sym_idx:  4,
        qty:     14,
        price:   40
    }

    fn strategy(rx: spsc_rx, tx: spsc_tx, sq: seqlock_rx, lim: map) -> u64 {
        let ok, raw_tick = rx.try_pop();
        let tick = WireTick(raw_tick);

        let fair          = sq.read();
        let hit, edge_bps = lim.find(tick.sym_idx);

        // Branchless edge & signal evaluation (magic div / 10_000, zero hardware div)
        let is_bbo   = if tick.msg_type == 2 { 1 } else { 0 };
        let req_edge = (fair * edge_bps) / 10_000;
        let buy_sig  = if (tick.price + req_edge) < fair { 1 } else { 0 };
        let sell_sig = if tick.price > (fair + req_edge) { 1 } else { 0 };
        let sig      = select(tick.side == 0, buy_sig, sell_sig);
        let fire     = ok & hit & is_bbo & sig;

        // Pack outbound order directly into a bitfield in L0
        let mut ord = OrderWire(0);
        ord.side    = tick.side;
        ord.sym_idx = tick.sym_idx;
        ord.qty     = clamp(tick.qty, 10, 500);
        ord.price   = tick.price;

        // Branchless conditional stage + mandatory compile-time-verified commits!
        // (Deleting rx.commit() or tx.commit() below fails C++23 compilation!)
        tx.stage_if(fire, ord);
        rx.commit();
        tx.commit();
        return ok;
    }
)">();

static_assert(l0::audit(hft_strategy).branches == 0, "strategy must be 100% branchless");
static_assert(l0::audit(hft_strategy).idivs == 0, "strategy must have zero hardware div");

// Helper L0 kernel to pack a test WireTick
constexpr auto pack_wire_tick = l0::compile<R"(
    bitfield WireTick : u64 {
        msg_type: 4,
        side:     2,
        sym_idx:  4,
        qty:     14,
        price:   40
    }

    fn make_tick(msg_type: u64, side: u64, sym_idx: u64, qty: u64, price: u64) -> u64 {
        let mut t = WireTick(0);
        t.msg_type = msg_type;
        t.side     = side;
        t.sym_idx  = sym_idx;
        t.qty      = qty;
        t.price    = price;
        return t;
    }
)">();

int main() {
    std::cout << "========================================================\n"
              << "  Pure-L0 HFT Strategy (bitfield + spsc + seqlock + map)\n"
              << "========================================================\n\n";

    l0::dump_ir(hft_strategy);
    std::cout << '\n';

    // Host channels & reference data
    l0::lockfree::SpscChannel<uint64_t, 1024> md_ch;
    l0::lockfree::SpscChannel<uint64_t, 1024> ord_ch;
    l0::lockfree::SeqLock<uint64_t> fair_sq;
    l0::lockfree::seqlock_tx(fair_sq).write(100'000ULL);

    l0::map::Map<uint64_t, uint64_t, 64> edge_map;
    L0_CHECK(edge_map.insert(0, 10)); // sym 0: 10 bps
    L0_CHECK(edge_map.insert(1, 15)); // sym 1: 15 bps
    L0_CHECK(edge_map.insert(2, 12)); // sym 2: 12 bps
    L0_CHECK(edge_map.insert(3, 20)); // sym 3: 20 bps

    // Run 3-stage pinned pipeline with Stage 1 executing the 100% L0 `hft_strategy`!
    constexpr uint64_t kTicks = 40'000;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> processed{0};
    std::atomic<uint64_t> orders_out{0};

    auto feed = l0::thread::make_stage<"feed", 0, l0::thread::Writes<"md_ch">>(
        [tx = l0::lockfree::spsc_tx(md_ch), sent = uint64_t{0}]() mutable -> bool {
            if (sent >= kTicks) return false;
            const uint64_t side   = sent & 1;
            const uint64_t sym    = sent & 3;
            const uint64_t offset = ((sent & 3) == 0) ? 300ULL : 20ULL; // 1 in 4 triggers trade
            const uint64_t px     = (side == 0) ? (100'000 - offset) : (100'000 + offset);
            const uint64_t wire   = pack_wire_tick(2, side, sym, 250, px);
            if (tx.stage(wire)) {
                (void)tx.commit();
                ++sent;
                return true;
            }
            return false;
        });

    auto strat = l0::thread::make_stage<"strategy", 1, l0::thread::Writes<"ord_ch">>(
        [rx = l0::lockfree::spsc_rx(md_ch),
         tx = l0::lockfree::spsc_tx(ord_ch),
         sq = l0::lockfree::seqlock_rx(fair_sq),
         &edge_map, &processed]() mutable -> bool {
            if (!tx.has_space()) return false;
            // ONE line: invoke the entire L0 strategy kernel!
            const uint64_t did_pop = hft_strategy(rx, tx, sq, edge_map);
            if (did_pop != 0) {
                processed.fetch_add(1, std::memory_order_release);
                return true;
            }
            return false;
        });

    auto sink = l0::thread::make_stage<"gateway", 2, l0::thread::Writes<>>(
        [rx = l0::lockfree::spsc_rx(ord_ch), &processed, &orders_out, &stop]() mutable -> bool {
            auto [ok, ord_wire] = rx.try_pop();
            if (ok) {
                (void)rx.commit();
                L0_CHECK(ord_wire != 0);
                orders_out.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (processed.load(std::memory_order_acquire) >= kTicks) {
                stop.store(true, std::memory_order_relaxed);
            }
            return false;
        });

    l0::thread::run_pipeline(stop, std::move(feed), std::move(strat), std::move(sink));

    std::cout << "=== Pure-L0 Pipeline Run ===\n"
              << "  Ticks processed: " << processed.load() << '\n'
              << "  Orders fired:    " << orders_out.load() << "\n\n";
    L0_CHECK(processed.load() == kTicks);
    L0_CHECK(orders_out.load() == kTicks / 4);

    // Benchmark the entire pure-L0 strategy kernel (pop + bitfield + seqlock + map + magic-div + stage_if + 2x commit)
    l0::lockfree::SpscChannel<uint64_t, 64> b_in;
    l0::lockfree::SpscChannel<uint64_t, 64> b_out;
    l0::lockfree::spsc_tx b_in_tx(b_in);
    l0::lockfree::spsc_rx b_in_rx(b_in);
    l0::lockfree::spsc_tx b_out_tx(b_out);
    l0::lockfree::spsc_rx b_out_rx(b_out);
    l0::lockfree::seqlock_rx b_sq_rx(fair_sq);

    std::cout << "=== Pure-L0 Strategy Benchmark ===\n";
    l0::bench("Pure-L0 hft_strategy (full)", [&](std::size_t i) {
        const uint64_t wire = pack_wire_tick(2, i & 1, i & 3, 250, 99'500);
        b_in_tx.stage(wire);
        (void)b_in_tx.commit();
        const uint64_t ok = hft_strategy(b_in_rx, b_out_tx, b_sq_rx, edge_map);
        auto [got, ord] = b_out_rx.try_pop();
        (void)b_out_rx.commit();
        return ok + ord + static_cast<uint64_t>(got);
    });

    std::cout << "\n[OK] Pure-L0 HFT strategy passed!\n";
    return 0;
}
