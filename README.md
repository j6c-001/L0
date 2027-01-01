# L01Q

Header-only C++23 compiler and low-latency toolkit. You write small kernels in a tiny straight-line language inside a C++ string literal, and `l01q::compile<"...">()` lowers them at `consteval` time to branchless scalar, 8-wide AVX2 (`SimdF32`), 4-wide AVX2 (`SimdF64`), 4-wide ARM64 NEON / Apple Silicon (`SimdF32` + FMA), or 4-wide WebAssembly SIMD128. No JIT, no LLVM dependency, no runtime compiler binary.

If you just want to poke at it in a browser first, the WebAssembly builds are live here:
https://j6c-001.github.io/L01Q/

That page has the interactive L01Q Studio, the live [Formal Throughput Benchmarks](https://j6c-001.github.io/L01Q/benchmarks/) suite (WASM SIMD128 + Native AVX2 PMU reference), the [128-Bone Crowd Animation](https://j6c-001.github.io/L01Q/crowd_anim/) 3D visualizer (SIMD128 Dual-Quat FK + Prefix-LOD + FABRIK IK), plus real-time demos compiled with Emscripten + WASM SIMD128 (ITCH Pipeline, Game of Life, Audio Viz, Fractal Viz, Trench Runner 3D SDF raymarcher, and Horde Survivor).

## Why I built it

Hand-tuned low-latency code is hard to write and even harder to read later. Once you turn simple business logic or pricing math into raw intrinsics, bit hacks, magic multipliers, and branchless masks, nobody wants to touch it.

L01Q tries to fix that with a small, familiar, easy-to-read language that drops straight into existing C++ for instant cycle gains. One header, no build-system gymnastics, no external codegen step: you write plain high-level code inside a C++ string literal, enforce zero branches and zero integer divides at compile time with `static_assert`, inspect the exact IR, emit standalone C++ if you ever want out, and get full SIMD vectorization without hand-writing 400 lines of intrinsics.

```cpp
#include <l01q/l01q.h>

constexpr auto fee = l01q::compile<R"(
    fn calc_fee(notional: u64, is_vip: u64) -> u64 {
        let bps = if is_vip != 0 { 7 } else { 25 };
        let q = (notional * bps) / 10000;
        let r = (notional * bps) % 10000;
        let rounded = q + if r >= 5000 { 1 } else { 0 };
        return clamp(rounded, 1, 50000);
    }
)">();

static_assert(l01q::audit(fee).branches == 0 && l01q::audit(fee).idivs == 0);

// Call it like a normal C++ function (18.7 cyc vs 36.0 cyc naive C++):
uint64_t cost = fee(notional, is_vip);
```

Constant divides turn into 128-bit magic multiplies. `if/else` turns into branchless `select`. `unroll for` unrolls at compile time. For batch workloads, `l01q::run_soa<l01q::SimdF32>` / `l01q::run_contiguous<l01q::SimdF64>` runs the exact same IR across SIMD lanes with optional out-of-line cold fallbacks and L1d-chunked 2D bicubic LUT prefetching.

## Verifiable and debuggable

Most embedded DSLs are black boxes once they get fast. L01Q keeps the whole pipeline inspectable:
- `l01q::audit(prog)` runs at compile time so you can `static_assert` branch counts, integer divides, register counts, and unroll depth right in CI.
- `l01q::dump_ir(prog)` prints every lowered instruction with source line/column and magic-div constants.
- `l01q::record_trace(prog, args...)` steps through the kernel instruction by instruction, recording register values and diffs between steps so you can see exactly where a calculation went sideways.
- `l01q::emit_cpp(prog)` dumps standalone C++23 for any kernel as an eject button if you ever want to inspect or take the generated code out of L01Q.

## Compile-time hardware targeting

L01Q picks SIMD width, FMA, BMI, and backend (`AVX2`, `ARM64 NEON` / Apple Silicon, `WASM SIMD128`, or scalar) from compiler target flags (`-march=native`, `-march=sapphirerapids`, `-mavx2 -mfma`, `-mcpu=apple-m1`, `-msimd128`), so user kernels stay free of `#ifdef`s and there is no runtime CPUID dispatch on the hot path. You do not have to build on the target machine — passing the right `-march=` flag on a CI box produces the exact binary for that fleet. The honest trade-off: if you need one generic prebuilt binary for unknown consumer CPUs, you either target a baseline ISA or add a thin runtime dispatch layer outside L01Q.

## Numbers

For the full 14-benchmark comparison suite (Pure Math, Finance & Quant, SIMD & DSP, and Systems) with live hardware PMU (`IPC` / `branch_misses`) and interactive browser runner, see [`examples/benchmarks/`](examples/benchmarks/) or run it live at https://j6c-001.github.io/L01Q/benchmarks/.

Measured on an Intel Core i7-8809G @ 3.10 GHz, Ubuntu, `g++ 15.2.0` (`-O3 -march=native -std=c++23`):

```
L01Q fee_calc (branchless + magic div)   p50  18.71 cyc   p99  42.23 cyc    6.74 ns/op   (1.93x vs naive C++)
L01Q hft_tick_to_order (all-in-1)        p50   4.09 cyc   p99  13.70 cyc    1.41 ns/op   707 Mops/s
L01Q wire_decode_kernel                  p50   2.72 cyc   p99  14.20 cyc    0.96 ns/op  1043 Mops/s
L01Q quote_signal_kernel                 p50   3.70 cyc   p99  17.35 cyc    1.31 ns/op   762 Mops/s
L01Q pretrade_risk_kernel                p50   0.76 cyc   p99  14.30 cyc    0.35 ns/op  2854 Mops/s
CRC32 open-addressed RiskMap::find     p50   5.45 cyc   p99  19.36 cyc    1.97 ns/op   507 Mops/s
FIX NewOrderSingle + checksum          p50 101.41 cyc   p99 188.90 cyc   37.56 ns/op    26 Mops/s
```

2-core pinned SPSC ring (core 0 <-> core 1, 32-byte tick messages):

```
1-way ping-pong (100k RTTs)   p50 174.5 cyc (~70 ns)   p99 253 cyc   p99.9 436 cyc
Burst throughput (5M msgs)    440.9 M msg/sec (2.27 ns/msg)
```

Trench Runner in WebAssembly (18-step unrolled 3D SDF raymarcher):
was ~1000 ms/frame (1 FPS) before adding a `v128_t` WASM SIMD128 backend and killing musl software `fma()` calls; now ~10.9 ms/frame (~91 FPS in Node.js) with zero change to native AVX2 codegen.

## What is in `include/l01q/`

Core compiler and execution:
- `l0.h`, `lexer.h`, `ir.h`, `compiler.h`, `magic_div.h`, `branchless.h` — `consteval` frontend, IR, audit/static checks, C++ emitter (`l01q::emit_cpp`), and scalar execution
- `runtime.h` — self-contained runtime compiler/evaluator for live-editable `.l01q` files (no shelling out to `g++`)
- `exec_simd_f.h`, `exec_simd_f32.h`, `exec_simd_u64.h`, `batch.h`, `batch_f64.h`, `batch_indexed.h` — AVX2 (`SimdF32`, `SimdF64`) and WASM SIMD128 (`SimdF32`) SoA/AoS batch drivers
- `quant.h`, `quant_extra.h`, `quant_f32.h`, `quant_f64.h`, `quant_mc.h`, `lut2d.h` — polynomial `fast_exp`/`fast_log`/`fast_sin`/`fast_cos`/`fast_norm_cdf`, Monte Carlo helpers, and 2D bicubic LUTs with software prefetching

Low-latency systems primitives:
- `ring.h`, `lockfree.h`, `thread.h` — cache-line-padded SPSC ring (4 overflow policies, pow2 and non-pow2), seqlock, core pinning
- `map.h`, `packed_struct.h`, `bytes.h`, `bits.h`, `cal.h` — CRC32 open-addressed map, auto-packed structs, wire/FIX byte helpers, O(1) popcnt business-day calendar
- `bench.h`, `debug.h`, `hw.h` — interleaved RDTSC/PMU A/B harness, step-by-step IR trace/diff

## Build and run

Needs a C++23 compiler (GCC 15 or Clang with C++23). Native builds compile clean with `-Wall -Wextra -Wpedantic`.

```bash
cmake -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j
./build-release/L01Q
```

To rebuild the static WebAssembly demos in `docs/` (needs Emscripten `em++`):

```bash
./scripts/build_all_wasm.sh docs
```

More details on the native OpenGL games, audio visualizer, BVH skeletal animation crowd demo, and REPL are in [examples/README.md](examples/README.md). For the full list of built-in functions, SIMD batch APIs, and systems primitives, see [REFERENCE.md](REFERENCE.md) (and [SPEC.md](SPEC.md) for the formal grammar).

## Notes on rough edges I hit

- GCC 15 ICEs on deeply nested generic fold lambdas in `batch.h` and warns `-Wignored-attributes` on raw `__m256d` in `std::array`, so SIMD registers are wrapped in thin structs and fold helpers are kept flat.
- Clang 20 on `wasm32` has an NTTP struct-padding codegen bug when taking the address of `I.imm` inside `std::bit_cast<double>(I.imm)` on a template parameter object; lifting `I.imm` into a `constexpr` local avoids it.
- Calling `std::fma` unconditionally in scalar math headers tanks non-FMA targets (like WASM) into software libm calls; `fma_fast` uses `std::fma` only when hardware FMA is actually enabled.
