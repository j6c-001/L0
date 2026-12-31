# L01Q — Design Vision & Notes

## Motivation
The broader idea is to explore whether different languages are easier to optimize under the hood. After using Forth on #10, **L01Q** is a tiny `consteval` language embedded inside C++23 with lessons learned from low-level performance work baked directly into the language design.

C++ makes it way too easy to hang yourself — L01Q removes the footguns by construction while compiling straight down to tight, predictable machine code.

## Core Design Pillars

1. **Compiles inside C++23 with no external toolchain**
   - Pure C++23 `consteval` compilation inside the host C++ build (no external compiler driver, LLVM dependency, or codegen step).
   - Compiles to straight-line assembly with predictable, inspectable output.

2. **No raw pointers or heap allocation**
   - All memory is statically sized, value-oriented, or backed by fixed-capacity regions/rings.
   - Eliminates aliasing hazards, dangling pointers, and allocator jitter by construction.

3. **Branchless by default**
   - Conditional logic lowers to branchless operations (`cmov` / masks / arithmetic select) by default to avoid branch misprediction penalties on hot paths.

4. **Auto-packed structs**
   - Struct fields are automatically laid out/sorted to eliminate unintended padding and minimize cache footprint (with explicit alignment/packing guarantees).

5. **Magic-number division**
   - Division and modulo by compile-time constants (or precomputed divisors) are lowered at `consteval` time to multiply-shift sequences (Granlund–Montgomery / Lemire-style magic numbers), avoiding expensive `div`/`idiv` instructions.

6. **Lock-free rings with automatic cache-line padding**
   - First-class lock-free ring buffers (e.g., SPSC) with `alignas(64)` / `std::hardware_destructive_interference_size` padding between producer and consumer state handled automatically to prevent false sharing.

7. **Built-in debugging and benchmarking**
   - First-class diagnostics, IR/instruction inspection, step/trace debugging, and cycle-accurate / low-overhead micro-benchmarking baked right into the language/runtime.

## Optional Modules

### Module: `l01q::LockFree`
- **Types**: `spsc_rx`, `spsc_tx`, `seqlock_rx`, `seqlock_tx` (64B-padded, cached shadow indices, acquire/release managed automatically).
- **Ops**: `let ok, v = rx.try_pop()`, `tx.stage(v)`, `tx.stage_if(c, v)`, `tx.commit()`, `rx.commit()`, `sq.read()`, `sq.write(v)`.
- **Static Check**: Every `spsc_tx`/`spsc_rx` used in a kernel must call `commit()` or compilation fails.

### Module: `l01q::Map`
- **Types**: `map<K, Rec>` (64B-aligned flat open-addressing table; Fibonacci hash for ints, hardware CRC32 for fixed bytes).
- **Ops**: `let ok, r = m.find(k)` (branchless-safe: on miss, `r` binds to a zero page so `r.field` never traps).

### Module: `l01q::Bits`
- **Def**: `bitfield Name : u32|u64 { field: width_bits ... }` (compile-time width overflow check; lowers to shift/mask or x86 BMI `bextr`).
- **Ops**: `bf.field` (read), `bf.field = val` (masked write).

### Module: `l01q::Quant`
- **Types**: `simd_rng` (lane-independent jumped `xoshiro256++` streams).
- **Ops**: `rng.next_norm()`, `fast_exp(x)`, `fast_log(x)`, `fast_sqrt(x)` (Estrin FMA polynomials, SIMD-widened automatically).

### Module: `l01q::Cal`
- **Types**: `calendar` (1-bit/day holiday bitset, ~4.5KB/century, L1d-resident), `date` (serial `u32` days since 1970-01-01).
- **Ops**: `cal.is_biz(d)`, `cal.biz_days(d1, d2)` (O(1) prefix-sum + `popcnt`), `cal.next_biz(d)` (`tzcnt`), `cal.mod_following(d)`, `dcf_act360(d1, d2)`.

### Module: `l01q::Bytes`
- **Types**: `writer(mut_view, offset, csum = init)` (fuses running byte sum into writes).
- **Ops**: `w.copy_fixed(src, off, len)`, `w.emit_lit("...")`, `w.emit_u8(x)`, `w.emit_u64(x)`, `w.emit_u64_padded<N>(x)`, `find_byte(v, pos, byte)`.

### Module: `l01q::Thread`
- **Streaming**: `chan c: spsc<T, N> | seqlock<T>`, `stage name on core(N) spin { run kernel(...) }` (compile-time single-writer check, core pinning, auto `_mm_pause()`).
- **Batch**: `parallel(cores = N) for i in 0..end reduce(+: acc) { ... }` (pre-pinned worker team, zero mutexes, cache-line-isolated accumulators).

## Tooling Headers

| Header | Purpose | Key APIs |
| --- | --- | --- |
| `debug.h` (`l01q_debug.h`) | Line/col stepping, time-travel snapshots, C++ eject button | `l01q::trace(k, args...)`, `l01q::record_trace(k, args...)`, `l01q::dump_ir(k)`, `l01q::emit_cpp(k)` |
| `bench.h` (`l01q_bench.h`) | Compile-time audits, serialized RDTSC, interleaved A/B, PMU | `static_assert(l01q::audit(k).branches == 0)`, `l01q::bench(...)`, `l01q::compare(...)`, `l01q::PmuCounters` |
