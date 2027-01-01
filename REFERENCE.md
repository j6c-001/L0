# L01Q API & Intrinsics Reference

Complete reference for L01Q's built-in DSL functions, C++23 host APIs, SIMD batch drivers, debugging/audit tools, and low-latency systems primitives.

For the formal grammar and lowering guarantees, see [SPEC.md](SPEC.md). For architecture rationale, see [DESIGN.md](DESIGN.md).

---

## 1. L01Q Language Built-in Functions

Every built-in function lowers to branchless straight-line IR (verified via `l01q::audit(k)`).

### 1.1 Branchless Core & Bitwise
| Function | Signature | Description |
| --- | --- | --- |
| `select(c, a, b)` | `(bool/u64, T, T) -> T` | Returns `a` if `c != 0`, else `b`. Lowers to bitwise mask / SIMD blend (`0` branches). |
| `min(a, b)` | `(T, T) -> T` | Branchless minimum. |
| `max(a, b)` | `(T, T) -> T` | Branchless maximum. |
| `clamp(x, lo, hi)` | `(T, T, T) -> T` | Clamps `x` to `[lo, hi]` (`min(max(x, lo), hi)`). |
| `abs(x)` | `(T) -> T` | Two's-complement abs (`i64`/`i32`) or IEEE-754 sign-bit clear (`f64`). |
| `andnot(mask, x)` | `(T, T) -> T` | Bitwise `(~mask) & x` (`vpandn` on AVX2, `vbic` on ARM64 NEON). |

### 1.2 Math & Quant Intrinsics (`f64` / `SimdF32` / `SimdF64`)
All math intrinsics use branchless Estrin/Horner polynomials or hardware SIMD instructions with **zero `libm` calls**. Legacy `fast_*` aliases (e.g., `fast_exp`, `fast_sin`) are accepted identically.

| Function | Legacy Alias | Signature | Description |
| --- | --- | --- | --- |
| `exp(x)` | `fast_exp(x)` | `(f64) -> f64` | $e^x$, clamped safely for float32/64 range |
| `exp_small(x)` | `fast_exp_small(x)` | `(f64) -> f64` | Fast $e^x$ for small $|x|$ |
| `exp_neg_small(x)` | `fast_exp_neg_small(x)` | `(f64) -> f64` | Fast $e^{-x}$ for small $x \ge 0$ |
| `expm1(x)` | `fast_expm1(x)` | `(f64) -> f64` | Accurate $e^x - 1$ near $0$ |
| `log(x)` | `fast_log(x)` | `(f64) -> f64` | Natural logarithm $\ln(x)$ ($x > 0$) |
| `sqrt(x)` | `fast_sqrt(x)` | `(f64) -> f64` | Hardware SIMD square root $\sqrt{x}$ |
| `rcp(x)` | `fast_rcp(x)` | `(f64) -> f64` | Reciprocal $1/x$ |
| `rsqrt(x)` | `fast_rsqrt(x)` | `(f64) -> f64` | Reciprocal square root $1/\sqrt{x}$ |
| `qroot(x)` | `fast_qroot(x)` | `(f64) -> f64` | Fourth root $x^{1/4}$ |
| `sin(x)` | `fast_sin(x)` | `(f64) -> f64` | Quadrant-reduced $\sin(x)$ |
| `cos(x)` | `fast_cos(x)` | `(f64) -> f64` | Quadrant-reduced $\cos(x)$ |
| `acos(x)` | `fast_acos(x)` | `(f64) -> f64` | $\arccos(x)$ on $[-1, 1]$ |
| `atan2(y, x)` | `fast_atan2(y, x)` | `(f64, f64) -> f64` | Full-quadrant $\operatorname{atan2}(y, x)$ |
| `erfc(x)` | `fast_erfc(x)` | `(f64) -> f64` | Complementary error function $\operatorname{erfc}(x)$ |
| `norm_cdf(x)` | `fast_norm_cdf(x)` | `(f64) -> f64` | Standard normal CDF $\Phi(x)$ |

### 1.3 Compile-Time Vector Helpers
| Function | Signature | Description |
| --- | --- | --- |
| `vec3(x, y, z)` | `(f64, f64, f64)` | 3D vector value (field access `.x`, `.y`, `.z`) |
| `vec4(x, y, z, w)` | `(f64, f64, f64, f64)` | 4D vector value (field access `.x`, `.y`, `.z`, `.w`) |
| `dot(a, b)` | `(vec3/4, vec3/4) -> f64` | Dot product |
| `cross(a, b)` | `(vec3, vec3) -> vec3` | 3D cross product |

### 1.4 Type Conversions & Range Guards
| Function | Signature | Description |
| --- | --- | --- |
| `f64(x)` | `(int/bool) -> f64` | Convert integer/bool to IEEE-754 `f64` |
| `u64(x)` | `(f64/int) -> u64` | Convert float/int to unsigned 64-bit integer |
| `as_bool(x)` | `(T) -> bool` | Normalize/reinterpret as `bool` |
| `out_of_pos_range(x, hi)` | `(f64, const f64) -> bool` | True if $x < 0$, $x > \text{hi}$, or NaN |
| `out_of_exp_range(x, lo, hi)` | `(f64, const, const) -> bool` | Fast biased-exponent range check |

### 1.5 Control Flow & Compile-Time Unrolling
- **`if cond { a } else { b }`**: Expression-only, requires `else`, evaluates both arms and emits `Op::Select`.
- **`unroll for i in start..end { ... }`**: Compile-time constant bounds (`0 <= end - start <= 64`). `i` is a `consteval` `u64` inside each iteration.
- **Tuple returns**: `-> (u64, u64)` / `-> (f64, ...)` (up to 4 values in `consteval` `Program::operator()`, up to 8 values in `RuntimeProgram`).
- **Guards & cold fallbacks** (compiled batch kernels): `guard <cond>;`, `batch_guard <cond>;`, `fallback { ... }`.

### 1.6 Handle Methods (Host Interop)
| Handle Type | Methods | Header |
| --- | --- | --- |
| `lut2d` | `let val, ok = lut.eval(u, v);` / `lut.eval(u, v, d)` | `<l01q/lut2d.h>` |
| `map` | `let ok, rec = m.find(key);` | `<l01q/map.h>` |
| `spsc_rx` | `rx.try_pop()`, `rx.commit()` | `<l01q/lockfree.h>` |
| `spsc_tx` | `tx.stage(v)`, `tx.stage_if(c, v)`, `tx.commit()` | `<l01q/lockfree.h>` |
| `seqlock_rx` / `seqlock_tx` | `rx.read()`, `tx.write(v)` | `<l01q/lockfree.h>` |
| Quant MC | `gbm_moments(...)`, `mc_gbm(...)` | `<l01q/quant_mc.h>` |

---

## 2. C++23 Compilation & Execution APIs

### 2.1 `consteval` Compilation (`<l01q/l01q.h>`)
```cpp
constexpr auto k = l01q::compile<R"(
    fn spread_bps(bid: u64, ask: u64) -> u64 {
        return ((ask - bid) * 10000) / bid;
    }
)">();

static_assert(l01q::audit(k).branches == 0 && l01q::audit(k).idivs == 0);
uint64_t bps = k(100, 102); // also constexpr-callable in static_assert!
```
- `l01q::compile<FixedString>()` — compiles at `consteval` time to `l01q::Program<IR>`.
- `l01q::audit(prog)` — returns `consteval` `AuditReport { instrs, regs, branches, idivs, magic_divs, selects, const_folds, unrolled_iters }`.
- `prog.run_batch(out_span, in_spans...)` — auto-SIMD `u64` batch execution.

### 2.2 Self-Contained Runtime Compilation (`<l01q/runtime.h>`)
For live-editable `.l01q` files (zero external compiler / `dlopen` dependency):
```cpp
auto res = l01q::compile_runtime(source_string);
if (!res) { /* res.error().line, res.error().col, res.error().message */ }
auto out = res->eval({arg0, arg1}); // or eval_tuple(...)
```

### 2.3 SIMD SoA Batch Execution (`<l01q/batch.h>`)
Runs the exact same compiled kernel across:
- **8-wide AVX2 + FMA** (`SimdF32`) / **4-wide AVX2 + FMA** (`SimdF64`) on x86-64
- **4-wide ARM64 NEON + FMA** (`SimdF32`) on Apple Silicon (M1–M4) & ARM64 Linux
- **4-wide WebAssembly SIMD128** (`SimdF32`) in browsers/Node.js
- **Scalar fallback** on baseline targets

```cpp
l01q::run_soa<l01q::SimdF32>(
    kernel, count,
    l01q::soa_fields(l01q::soa_in<"x">(x_ptr), l01q::soa_in<"y">(y_ptr)),
    l01q::soa_fields(l01q::soa_out<"out">(out_ptr)),
    uniform_arg0 /* optional uniform scalars */
);
```
Optional 2nd template parameter `Streams` (e.g. `l01q::run_soa<l01q::SimdF32, 2>(...)`) interleaves multiple SIMD register banks per instruction to hide FMA latency.

### 2.4 Debugging, Tracing & C++ Eject Button (`<l01q/debug.h>`)
- `l01q::dump_ir(prog, os)` — prints lowered straight-line IR with `[pc | L<line>:<col>]` and magic-div constants.
- `l01q::trace(prog, os, args...)` — live step-by-step execution trace.
- `l01q::record_trace(prog, args...)` — time-travel `TraceHistory` with `at()`, `rewind()`, `forward()`, `print_diff()`.
- `l01q::emit_cpp(prog, &os)` — emits standalone C++23 source with zero L01Q dependency.

---

## 3. Low-Latency Systems Primitives (`include/l01q/`)

| Module | Header | Key APIs |
| --- | --- | --- |
| **SPSC Ring** | `<l01q/ring.h>` | `l01q::Ring<T, Cfg>`, presets `RingPreset::UltraLowLatency`, `Balanced`, `MaxThroughput`, `CrossCCX`, `SameCCX`; `try_push`, `try_pop`, zero-copy bulk `claim_batch`/`publish`, `peek_batch`/`consume`, 4 overflow policies (`Reject`, `SpinWait`, `DropNewest`, `OverwriteOldest`). |
| **Hash Map** | `<l01q/map.h>` | `l01q::map::Map<K, Rec, Cap>`, `FixedBytes<N>`, hardware CRC32 (SSE4.2 on x86-64, `__crc32cd` on ARM64, FNV-1a fallback), branchless-safe `find(k)` binding misses to a zero page. |
| **Threading** | `<l01q/thread.h>` | `l01q::thread::pin_current_thread(core)`, `make_stage`, `run_pipeline`, `WorkerTeam<Cores>::parallel_reduce`. |
| **Lock-Free** | `<l01q/lockfree.h>` | `SpscChannel<T, N>`, `SeqLock<T>`, `run_checked_kernel`. |
| **BitFields** | `<l01q/bits.h>` | `BitField<u32|u64, BitSpec<"name", Width>...>` with compile-time overflow check and BMI `bextr`. |
| **Packed Structs** | `<l01q/packed_struct.h>` | `PackedStruct<Field<"name", T>...>` auto-sorted by descending alignment. |
| **Wire / FIX Bytes** | `<l01q/bytes.h>` | `Writer` with fused checksum (`copy_fixed`, `emit_lit`, `emit_u64`, `emit_u64_padded<N>`), SWAR `find_byte`. |
| **Business Calendar** | `<l01q/cal.h>` | L1d-resident 1-bit/day `Calendar<>`, O(1) `popcnt` `biz_days`, `tzcnt` `next_biz`, `lzcnt` `prev_biz`, `dcf_act360`. |
| **2D Bicubic LUT** | `<l01q/lut2d.h>` | `BicubicTable2D<NumU, NumV>` self-verifying Chebyshev bicubic table with hugepage support & AVX2 prefetching. |
| **Benchmarking** | `<l01q/bench.h>` | `do_not_optimize`, `rdtsc_start`/`rdtsc_end` (x86 `rdtsc`/`rdtscp`, ARM64 `cntvct_el0`), `bench`, interleaved `compare`, Linux `PmuCounters` (`IPC`, `branch_misses`). |
| **Hardware Probe** | `<l01q/hw.h>` | `VEC_BYTES`, `LANES_U64`, `LANES_U32`, `LANES_F64`, `LANES_F32`, `HAS_MASK_OPS`. |
