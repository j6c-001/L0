// Native High-Throughput Benchmark: L01Q 64-Cell SWAR Bitboard vs Naive Scalar Game of Life
#include "life_core.h"
#include <l01q/bench.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <vector>

namespace {

constexpr std::size_t kW = 512, kH = 256;
constexpr std::size_t kCells = kW * kH;
constexpr int kGens = 2000;

void step_naive(const std::vector<uint8_t>& cur, std::vector<uint8_t>& nxt) noexcept {
    for (std::size_t y = 0; y < kH; ++y) {
        const std::size_t yu = (y == 0) ? (kH - 1) : (y - 1);
        const std::size_t yd = (y + 1 == kH) ? 0 : (y + 1);
        for (std::size_t x = 0; x < kW; ++x) {
            const std::size_t xl = (x == 0) ? (kW - 1) : (x - 1);
            const std::size_t xr = (x + 1 == kW) ? 0 : (x + 1);
            const int n = cur[yu * kW + xl] + cur[yu * kW + x] + cur[yu * kW + xr] +
                          cur[y  * kW + xl]                    + cur[y  * kW + xr] +
                          cur[yd * kW + xl] + cur[yd * kW + x] + cur[yd * kW + xr];
            const uint8_t alive = cur[y * kW + x];
            nxt[y * kW + x] = (n == 3 || (alive && n == 2)) ? 1 : 0;
        }
    }
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "  L01Q 64-Cell SWAR Bitboard Game of Life (" << kW << "x" << kH << " = " << kCells << " cells)\n";
    std::cout << "  Audit kConway64: branches=" << l01q::audit(life::kConway64).branches
              << " idivs=" << l01q::audit(life::kConway64).idivs
              << " instrs=" << l01q::audit(life::kConway64).instrs << "\n";
    std::cout << "====================================================================\n";

    life::BitGrid<kW, kH> grid;
    grid.randomize(42, 30);

    // Mirror exact initial state into naive byte grid to verify bit-exact equivalence!
    std::vector<uint8_t> n_cur(kCells), n_nxt(kCells);
    for (std::size_t y = 0; y < kH; ++y)
        for (std::size_t x = 0; x < kW; ++x)
            n_cur[y * kW + x] = grid.get_cell(x, y) ? 1 : 0;

    // Verify 10 generations match bit-for-bit
    for (int g = 0; g < 10; ++g) {
        grid.step_l0_swar<life::kConway64>();
        step_naive(n_cur, n_nxt);
        n_cur.swap(n_nxt);
    }
    for (std::size_t y = 0; y < kH; ++y) {
        for (std::size_t x = 0; x < kW; ++x) {
            if ((grid.get_cell(x, y) ? 1 : 0) != n_cur[y * kW + x]) {
                std::cerr << "MISMATCH at (" << x << "," << y << ")\n";
                return 1;
            }
        }
    }
    std::cout << "[OK] 10-generation bit-exact match against naive scalar reference!\n\n";

    // Benchmark L01Q 64-bit SWAR
    const auto t0 = std::chrono::steady_clock::now();
    for (int g = 0; g < kGens; ++g) grid.step_l0_swar<life::kConway64>();
    const auto t1 = std::chrono::steady_clock::now();
    const double l01q_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double l01q_bcells = (static_cast<double>(kCells) * kGens) / (l01q_ms * 1e6);

    // Benchmark Naive scalar (fewer gens since it's much slower)
    constexpr int kNaiveGens = 200;
    const auto t2 = std::chrono::steady_clock::now();
    for (int g = 0; g < kNaiveGens; ++g) { step_naive(n_cur, n_nxt); n_cur.swap(n_nxt); }
    const auto t3 = std::chrono::steady_clock::now();
    const double nv_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double nv_bcells = (static_cast<double>(kCells) * kNaiveGens) / (nv_ms * 1e6);

    std::printf("  L01Q 64-bit SWAR (0 br) : %6.3f ms/gen | %6.2f Bcells/sec (%6.0f Mcells/sec)\n",
                l01q_ms / kGens, l01q_bcells, l01q_bcells * 1000.0);
    std::printf("  Naive Scalar C++      : %6.3f ms/gen | %6.2f Bcells/sec (%6.0f Mcells/sec)\n",
                nv_ms / kNaiveGens, nv_bcells, nv_bcells * 1000.0);
    std::printf("  Speedup               : %6.1fx faster!\n", l01q_bcells / nv_bcells);
    std::printf("  Live cells after %d gens: %llu\n", kGens, (unsigned long long)grid.popcount());
    return 0;
}
