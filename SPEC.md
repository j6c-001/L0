# L01Q Language Specification

**L01Q** is a minimal, deterministic, `consteval`-compiled systems language embedded inside C++23. It compiles at C++ compile time—with no external toolchain—into straight-line, branchless native machine code.

For the full user-facing API & intrinsics cheat-sheet, see [REFERENCE.md](REFERENCE.md).

---

## 1. Core Language Guarantees

Every valid L01Q program satisfies the following invariants by construction:

1. **No raw pointers or heap allocation** — all state lives in bounded virtual registers or statically sized value types.
2. **Branchless by default** — conditional expressions (`if/else`, `select`, `min`, `max`, `clamp`, `abs`) lower to conditional moves / predication, never control-flow jumps.
3. **Zero hardware integer division** — all `/` and `%` divisors must be compile-time constants; they lower at `consteval` time to bit shifts/masks (for powers of 2) or Granlund–Montgomery magic-number multiply-shift sequences.
4. **Zero runtime loops** — only bounded `unroll for` loops with compile-time constant bounds are permitted, and they unroll completely into straight-line IR.
5. **Compile-time auditable** — every compiled kernel exposes `l01q::audit(k)` usable in `static_assert`.

---

## 2. Lexical Structure

### 2.1 Whitespace & Comments
- Whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`) separates tokens.
- Line comments begin with `//` and run to the end of the line.
- Every token tracks 1-indexed `(line, col)` source coordinates for IR dumps, stepping traces, and generated C++ comments.

### 2.2 Keywords
```
fn   let   mut   return   if   else   unroll   for   in   true   false
```

### 2.3 Identifiers
```ebnf
ident ::= ( 'a'..'z' | 'A'..'Z' | '_' ) ( 'a'..'z' | 'A'..'Z' | '0'..'9' | '_' )*
```
Maximum identifier length in compile-time symbol tables: 32 bytes.

### 2.4 Integer & Boolean Literals
- **Decimal**: `0`, `42`, `10_000` (`_` visual separators allowed anywhere after the first digit).
- **Hexadecimal**: `0xFF`, `0x9e37_79b9_7f4a_7c15`.
- **Binary**: `0b1010_0101`.
- **Booleans**: `true` (`1`), `false` (`0`).

### 2.5 Operators & Delimiters
- Arithmetic: `+`, `-`, `*`, `/`, `%`
- Bitwise: `&`, `|`, `^`, `~`, `<<`, `>>`
- Logical: `!`
- Comparison: `==`, `!=`, `<`, `<=`, `>`, `>=`
- Delimiters: `(`, `)`, `{`, `}`, `:`, `;`, `,`, `=`, `->`, `..`

---

## 3. Type System

| Type | Width | Signedness | Notes |
| --- | --- | --- | --- |
| `u64` | 64-bit | Unsigned | Default integer literal and return type |
| `i64` | 64-bit | Signed | Two's complement signed comparisons & `abs` |
| `u32` | 32-bit | Unsigned | 32-bit unsigned semantics |
| `i32` | 32-bit | Signed | 32-bit signed semantics |
| `bool` | 1-bit logical (`0` or `1`) | Unsigned | Produced by comparisons and `!` |
| `f64` | 64-bit | IEEE-754 | Floating-point literals (`1.5`, `1e-16`), arithmetic, comparisons, and quant intrinsics |

All values reside in 64-bit virtual registers at execution time.

### Host Struct Interop
- **Auto-packed structs**: `l01q::PackedStruct<l01q::Field<"name", T>...>` sorts fields at `consteval` by descending alignment and size, exposing `naive_size`, `packed_size`, `bytes_saved`, and `get<"name">()` / `set<"name">(v)`.
- **Host object flattening**: Any C++ struct defining `l01q_fields()` returning a `std::tuple` is flattened with zero overhead via `l01q::flatten_arg` / `l01q::flatten_all`.

---

## 4. Grammar (EBNF)

```ebnf
program     ::= "fn" ident "(" param_list? ")" ( "->" type )? block

param_list  ::= param ( "," param )*
param       ::= ident ":" type
type        ::= "u64" | "i64" | "u32" | "i32" | "bool"

block       ::= "{" stmt* "}"

stmt        ::= let_stmt
              | assign_stmt
              | unroll_stmt
              | return_stmt

let_stmt    ::= "let" "mut"? ident ( ":" type )? "=" expr ";"
assign_stmt ::= ident "=" expr ";"
unroll_stmt ::= "unroll" "for" ident "in" expr ".." expr block
return_stmt ::= "return" expr ";"

expr        ::= bitor_expr
bitor_expr  ::= bitxor_expr ( "|" bitxor_expr )*
bitxor_expr ::= bitand_expr ( "^" bitand_expr )*
bitand_expr ::= cmp_expr ( "&" cmp_expr )*
cmp_expr    ::= shift_expr ( ( "==" | "!=" | "<" | "<=" | ">" | ">=" ) shift_expr )*
shift_expr  ::= add_expr ( ( "<<" | ">>" ) add_expr )*
add_expr    ::= mul_expr ( ( "+" | "-" ) mul_expr )*
mul_expr    ::= unary_expr ( ( "*" | "/" | "%" ) unary_expr )*
unary_expr  ::= ( "-" | "~" | "!" ) unary_expr | primary

primary     ::= if_expr
              | int_lit
              | "true" | "false"
              | "(" expr ")"
              | intrinsic_call
              | ident

if_expr     ::= "if" expr "{" expr "}" "else" "{" expr "}"
intrinsic_call ::= ident "(" expr ( "," expr )* ")"
```

### Operator Precedence (Lowest to Highest)
1. `|` (bitwise OR)
2. `^` (bitwise XOR)
3. `&` (bitwise AND)
4. `==`, `!=`, `<`, `<=`, `>`, `>=` (comparisons)
5. `<<`, `>>` (shifts, masked by `& 63`)
6. `+`, `-` (additive)
7. `*`, `/`, `%` (multiplicative)
8. Unary `-`, `~`, `!`
9. Primary (`if/else`, literals, `(expr)`, intrinsics, identifiers)

---

## 5. Semantics & Compile-Time Lowering

### 5.1 Bindings & Mutability
- `let x = expr;` creates an **immutable** binding. Reassigning `x` is a compile-time error. If `expr` is a compile-time constant, `x` propagates its constant value for folding and magic-division lowering.
- `let mut x = expr;` allocates a mutable register slot that may be updated with `x = new_expr;`.

### 5.2 Branchless Conditionals & Built-in Intrinsics
- `if cond { a } else { b }` evaluates both branches and lowers to `Op::Select` (or folds at compile time if `cond` is a constant). An `else` branch is required.
- Built-in intrinsics (all branchless):
  - `select(cond, a, b)` — returns `a` if `cond != 0`, else `b`.
  - `min(a, b)` — minimum of `a` and `b`.
  - `max(a, b)` — maximum of `a` and `b`.
  - `clamp(x, lo, hi)` — lowers to `min(max(x, lo), hi)`.
  - `abs(x)` — branchless two's-complement absolute value (`(x ^ mask) - mask`), or IEEE-754 sign-bit clear for `f64`.
  - Math & quant intrinsics (`f64`, branchless SIMD polynomials, zero `libm` calls — optional `fast_*` aliases also accepted):
    `exp`, `exp2`, `exp_small`, `exp_neg_small`, `expm1`, `log`, `log2`, `pow`, `sqrt`, `rcp`, `rsqrt`, `qroot`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `tanh`, `erfc`, `norm_cdf`, `floor`, `ceil`, `round`, `trunc`, `fract`, `lerp`/`mix`, `smoothstep`, `fma`, `sign`, `copysign`.
  - Integer bit-manipulation & widening math (`u64`): `clz`, `ctz`, `popcnt`, `rotl`, `rotr`, `bswap`, `mul_hi`, `andnot`.
  - Vector, matrix, quaternion & animation helpers (compile-time expanded): `vec2`, `vec3`, `vec4`, `dot`, `cross`, `length`, `distance`, `normalize`, `reflect`, `project`, `refract`, `outer`, `mat2`, `mat3`, `mat4`, `mul`, `transpose`, `trace`, `det`, `inverse`, `rot2`, `rot_x`, `rot_y`, `rot_z`, `translate`, `scale`, `shear2`, `shear3`, `trs`, `look_at`, `perspective`, `ortho`, `qmul`, `qconj`, `qrot`, `qaxis`, `qeuler`, `nlerp`, `slerp`, `qmat3`, `qmat4`, `qtwist`, `dq`, `dq_from_rt`, `dq_mul`, `dq_norm`, `dq_transform`, `dq_blend`.
  - Conversions & range guards: `f64(x)`, `u64(x)`, `as_bool(x)`, `out_of_pos_range(x, hi)`, `out_of_exp_range(x, lo, hi)`.

### 5.3 Magic-Number Division & Modulo
- In `a / d` and `a % d`:
  - `d` **must** be a compile-time constant expression (including expressions derived from `unroll for` induction variables). Non-constant divisors fail compilation.
  - `d == 0` fails compilation.
  - If `d` is a power of 2: lowers to `Op::ShrImm` (`/`) or `Op::AndImm` (`%`).
  - Otherwise: precomputes Granlund–Montgomery `MagicDiv64` (`multiplier`, `shift`, `add_indicator`) at `consteval` time and emits `Op::MagicDivU64` / `Op::MagicModU64`.
- Direct C++ helpers are also provided: `l01q::fast_div<D>(n)`, `l01q::fast_mod<D>(n)`, `l01q::fast_div32<D>(n)`, `l01q::fast_mod32<D>(n)`.

### 5.4 Bounded Unrolling (`unroll for`)
- `unroll for i in start..end { ... }` requires compile-time constant `start` and `end` with `0 <= end - start <= 64`.
- The compiler replays the loop body for each integer `i` in `[start, end)`, binding `i` as a compile-time constant immutable `u64` inside each iteration's scope.

### 5.5 Compile-Time Source Composition
L01Q source literals use `l01q::FixedString<N>` and support `+` concatenation at `consteval` time:
```cpp
constexpr l01q::FixedString kHead = "fn add_div3(a: u64, b: u64) -> u64 { ";
constexpr l01q::FixedString kBody = "let s = a + b; return s / 3; }";
constexpr auto prog = l01q::compile<kHead + kBody>();
```

---

## 6. IR & Straight-Line Execution Model

- **Limits**: `kMaxParams = 8`, `kMaxRegs = 128`, `kMaxInsts = 256`.
- **Opcodes (`l01q::Op`)**:
  `Nop`, `LoadImm`, `Mov`, `Add`, `Sub`, `Mul`, `MagicDivU64`, `MagicModU64`, `ShrImm`, `AndImm`, `BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr`, `Neg`, `BitNot`, `LogNot`, `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`, `Select`, `Min`, `Max`, `Abs`, `Ret`.
- **Execution**: `l01q::compile<Source>()` returns `l01q::Program<IR>` where `IR` is a structural NTTP. Calling `prog(args...)` expands a flat `std::index_sequence<0..IR.inst_count-1>` fold over `std::array<uint64_t, IR.reg_count>`, allowing the host C++23 compiler to scalar-replace all virtual registers into hardware registers and emit straight-line assembly.
- Compiled `Program<IR>` objects are `constexpr`-callable (usable inside `static_assert`).

---

## 7. Static Audits & Hardware Probing

- **`l01q::audit(prog)`** returns a `consteval` `l01q::AuditReport`:
  `{ instrs, regs, branches, idivs, magic_divs, selects, const_folds, unrolled_iters }`.
  ```cpp
  static_assert(l01q::audit(prog).branches == 0);
  static_assert(l01q::audit(prog).idivs == 0);
  ```
- **`l01q::hw`** probes target SIMD capabilities at compile time without `#ifdef`s in user code:
  - `l01q::hw::VEC_BYTES` (`64` AVX-512, `32` AVX2, `16` ARM NEON, `8` scalar fallback)
  - `l01q::hw::LANES_U64`, `LANES_U32`, `LANES_F64`, `LANES_F32` (automatically derived from `VEC_BYTES`)
  - `l01q::hw::HAS_MASK_OPS` (`true` on AVX-512, `false` otherwise)
- **Invisible Auto-SIMD Batch Execution**:
  - Any compiled `Program<IR>` supports `prog.run_batch(out_span, in_spans...)`, which widens the straight-line IR across `hw::LANES_U64` lanes in an `alignas(hw::VEC_BYTES)` SoA register file and automatically handles scalar tail elements with zero SIMD syntax in L01Q source.

---

## 8. Optional Modules

| Module | Header | Key Types & Operations |
| --- | --- | --- |
| `l01q::LockFree` | `include/l01q/lockfree.h` | `SpscChannel<T, N>`, `spsc_tx` (`stage`, `stage_if`, `commit`), `spsc_rx` (`try_pop`, `commit`), `SeqLock<T>`, `seqlock_tx` (`write`), `seqlock_rx` (`read`). `run_checked_kernel` enforces at compile time that every `spsc_tx`/`spsc_rx` calls `commit()`. |
| `l01q::Map` | `include/l01q/map.h` | 64B-aligned open-addressing `Map<K, Rec, Capacity>` with Fibonacci hash (ints) and hardware CRC32 (`FixedBytes<N>`). `find(k)` returns `{ok, const Rec&}` bound to a zero page on miss (branchless-safe). |
| `l01q::Bits` | `include/l01q/bits.h` | `BitField<uint32_t\|uint64_t, BitSpec<"name", Width>...>` with compile-time bit-width overflow check, BMI `bextr` reads, and masked writes. |
| `l01q::Quant` | `include/l01q/quant.h` | `SimdVec<Lanes>`, jumped `xoshiro256++` `simd_rng<Lanes>` (`next_u64`, `next_uniform`, `next_norm`), Estrin FMA `fast_exp`, `fast_log`, `fast_sqrt`. |
| `l01q::Cal` | `include/l01q/cal.h` | Serial `date` (`u32` days since 1970-01-01), `make_date`, `to_ymd`, L1d-resident 1-bit/day `Calendar<>` (~4.6 KB/century), `is_biz`, O(1) `popcnt` `biz_days`, `tzcnt` `next_biz`, `lzcnt` `prev_biz`, `mod_following`, `dcf_act360`. |
| `l01q::Bytes` | `include/l01q/bytes.h` | `Writer(mut_view, offset, csum)` fusing running byte checksum into `copy_fixed`, `emit_lit`, `emit_u8`, `emit_u64`, `emit_u64_padded<N>` (magic div10), plus SWAR 64-bit `find_byte`. |
| `l01q::Thread` | `include/l01q/thread.h` | Streaming `make_stage<"name", core, Writes<...>>` + `run_pipeline` (compile-time single-writer check, Linux core pinning, `_mm_pause()`). Batch `WorkerTeam<Cores>::parallel_reduce` (pre-pinned, zero mutexes, 64B-isolated accumulators). |
| `l01q::skel` | `include/l01q/skeleton.h` | Topological FK (`Mat4f`, `Mat3x4f`, `DualQuatf`, `eval_fk_mat4/mat3x4/dq`, SIMD crowd `eval_fk_dq_crowd_lod<SimdF32>`), FABRIK IK (`solve_fabrik`, `solve_fabrik_crowd<SimdF32>`), and PBD/Verlet crowd ragdoll (`step_ragdoll_crowd<SimdF32>`). |
| `l01q::skin` | `include/l01q/skinning.h` | CPU 4-bone LBS (`skin_lbs_4bone`) & DQS (`skin_dqs_4bone`), L01Q SIMD 2-bone DQS (`skin_dqs_2bone_soa<SimdF32>`), and GPU `RGBA32F` Dual-Quaternion palette packer (`pack_dq_palette_rgba32f`). |

---

## 9. Built-in Debugging & Benchmarking

### Debugging (`include/l01q/debug.h`)
- `l01q::dump_ir(prog, os)` — disassembles compiled IR with `[pc | L<line>:<col>]` and static audit stats.
- `l01q::trace(prog, [os,] args...)` — step-by-step execution trace with per-instruction register output.
- `l01q::record_trace(prog, args...)` — records time-travel `TraceHistory` snapshots (`at`, `rewind`, `forward`, `print_diff`).
- `l01q::emit_cpp(prog, &os)` — C++ eject button generating standalone straight-line C++23 source.

### Benchmarking (`include/l01q/bench.h`)
- `l01q::rdtsc_start()` / `l01q::rdtsc_end()` — serialized cycle counters (`lfence; rdtsc` / `rdtscp; lfence` on x86-64, `cntvct_el0` on ARM64).
- `l01q::bench(name, fn)` — reports `p50`, `p75`, `p99`, `p99.9` cycles, `ns/op`, and `Mops/s`.
- `l01q::compare(nameA, fnA, nameB, fnB)` — interleaved AB/BA comparison cancelling turbo/thermal drift with p50 speedup.
- `l01q::PmuCounters` — optional Linux `perf_event_open` hardware counters (`cycles`, `instructions`, `IPC`, `branches`, `branch_misses`) with graceful fallback.

---

## 10. Integration & Modularity

- For minimal compile times, include `#include <l01q/core.h>` plus only the specific domain headers you need (`<l01q/batch.h>`, `<l01q/ring.h>`, `<l01q/debug.h>`, `<l01q/runtime.h>`, etc.).
- For convenience, `#include <l01q/l01q.h>` includes `<l01q/core.h>` and all optional domain/systems modules.
- To strip built-in compiler modules (and reduce `consteval`/WASM stack usage), define `L01Q_NO_ANIM`, `L01Q_NO_LINALG` (implies `L01Q_NO_ANIM`), or `L01Q_MINIMAL` before including L01Q headers.

```cmake
add_subdirectory(/path/to/LO ${CMAKE_BINARY_DIR}/l01q_build)
target_link_libraries(my_target PRIVATE l01q::l0)
target_compile_options(my_target PRIVATE -O3 -march=native)
```
