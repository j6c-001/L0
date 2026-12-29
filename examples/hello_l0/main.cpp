#include <l0/l0.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>

// Minimal standalone L0 example:
// Compile a branchless, division-free kernel at consteval time and invoke it.
constexpr auto spread_bps_kernel = l0::compile<R"(
    fn spread_bps(bid: u64, ask: u64) -> u64 {
        let valid = ask >= bid;
        let diff  = if valid { ask - bid } else { 0 };
        let mid   = (bid + ask) >> 1;
        return if mid > 0 { (diff * 10_000) / 100 } else { 0 };
    }
)">();

static_assert(l0::audit(spread_bps_kernel).branches == 0);
static_assert(l0::audit(spread_bps_kernel).idivs == 0);

int main() {
    const uint64_t bid = 100;
    const uint64_t ask = 102;
    const uint64_t out = spread_bps_kernel(bid, ask);

    if (out != 200) {
        std::cerr << "Unexpected result: " << out << "\n";
        return EXIT_FAILURE;
    }

    std::cout << "hello_l0 OK: spread_bps(" << bid << ", " << ask << ") = " << out << "\n";
    return EXIT_SUCCESS;
}
