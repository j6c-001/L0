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
| `clz(x)` | `(u64) -> u64` | Count leading zeros (`lzcnt` / ARM `clz`). |
| `ctz(x)` | `(u64) -> u64` | Count trailing zeros (`tzcnt` / ARM `rbit+clz`). |
| `popcnt(x)` | `(u64) -> u64` | Population count / Hamming weight (`popcnt`). |
| `rotl(x, k)` | `(u64, u64) -> u64` | 64-bit rotate left (`k & 63`). |
| `rotr(x, k)` | `(u64, u64) -> u64` | 64-bit rotate right (`k & 63`). |
| `bswap(x)` | `(u64) -> u64` | Byte-swap endianness (`bswap` / `rev`). |
| `mul_hi(a, b)` | `(u64, u64) -> u64` | Upper 64 bits of 128-bit unsigned product `a * b` (for Montgomery math). |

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
| `exp2(x)` | `fast_exp2(x)` | `(f64) -> f64` | Base-2 exponential $2^x$ |
| `log2(x)` | `fast_log2(x)` | `(f64) -> f64` | Base-2 logarithm $\log_2(x)$ |
| `pow(x, y)` | `fast_pow(x, y)` | `(f64, f64) -> f64` | Power $x^y = e^{y \ln x}$ ($x > 0$) |
| `tan(x)` | `fast_tan(x)` | `(f64) -> f64` | Tangent $\sin(x)/\cos(x)$ |
| `asin(x)` | `fast_asin(x)` | `(f64) -> f64` | Arcsine $\frac{\pi}{2} - \arccos(x)$ |
| `atan(x)` | `fast_atan(x)` | `(f64) -> f64` | Arctangent $\operatorname{atan2}(x, 1)$ |
| `tanh(x)` | `fast_tanh(x)` | `(f64) -> f64` | Branchless clamped Padé $[5/4]$ $\tanh(x)$ (zero overflow) |
| `floor(x)` | — | `(f64) -> f64` | Hardware SIMD floor $\lfloor x \rfloor$ |
| `ceil(x)` | — | `(f64) -> f64` | Hardware SIMD ceiling $\lceil x \rceil$ |
| `round(x)` | — | `(f64) -> f64` | Hardware SIMD round-to-nearest-even |
| `trunc(x)` | — | `(f64) -> f64` | Hardware SIMD truncate toward zero |
| `fract(x)` | — | `(f64) -> f64` | Fractional part $x - \lfloor x \rfloor$ |
| `lerp(a, b, t)` | `mix(a, b, t)` | `(f64, f64, f64) -> f64` | Linear interpolation $a + (b - a) t$ |
| `smoothstep(e0, e1, x)` | — | `(f64, f64, f64) -> f64` | Hermite smooth interpolation on $[e_0, e_1]$ |
| `fma(a, b, c)` | — | `(f64, f64, f64) -> f64` | Fused multiply-add $a \cdot b + c$ |
| `sign(x)` | — | `(T) -> T` | Branchless sign (`-1`, `0`, or `+1`) |
| `copysign(x, y)` | — | `(f64, f64) -> f64` | Magnitude of `x` with sign of `y` |

### 1.3 Compile-Time Vector Helpers
| Function | Signature | Description |
| --- | --- | --- |
| `vec2(x, y)` | `(f64, f64)` | 2D vector value (field access `.x`, `.y`) |
| `vec3(x, y, z)` | `(f64, f64, f64)` | 3D vector value (field access `.x`, `.y`, `.z`) |
| `vec4(x, y, z, w)` | `(f64, f64, f64, f64)` | 4D vector value (field access `.x`, `.y`, `.z`, `.w`) |
| `dot(a, b)` | `(vecN, vecN) -> f64` | Dot product (`vec2`, `vec3`, or `vec4`) |
| `cross(a, b)` | `(vec3, vec3) -> vec3` | 3D cross product |
| `length(v)` | `(vecN) -> f64` | Euclidean norm $\sqrt{\text{dot}(v, v)}$ |
| `distance(a, b)` | `(vecN, vecN) -> f64` | Euclidean distance $\|a - b\|$ |
| `normalize(v)` | `(vecN) -> vecN` | Unit vector $v / \max(\|v\|, 10^{-15})$ |
| `reflect(i, n)` | `(vecN, vecN) -> vecN` | Reflection $i - 2 \cdot \text{dot}(i, n) \cdot n$ |
| `project(a, b)` | `(vecN, vecN) -> vecN` | Vector projection of `a` onto `b` |
| `refract(i, n, eta)` | `(vecN, vecN, f64) -> vecN` | Snell's law refraction (zero on total internal reflection) |
| `outer(a, b)` | `(vecN, vecN) -> matN` | Outer product $a b^T$ |

### 1.4 Fixed-Size Matrices (`mat2`, `mat3`, `mat4`), Quaternions & Animation Transforms
All matrices, quaternions, and dual quaternions expand completely at compile time into flat virtual registers (zero new IR opcodes; full AVX2 / ARM64 NEON / WASM SIMD128 vectorization). Matrix layout is row-major with `.m00`..`.m33` element access and `.r0`..`.r3` row-vector access (chainable as `m.r1.z`). Dual quaternions expose `.real` and `.dual` (`vec4`, chainable as `d.real.w`).

| Function | Signature | Description |
| --- | --- | --- |
| `mat2(...)` / `mat3(...)` / `mat4(...)` | `(dim*dim f64)` or `(dim vecN)` | Construct matrix from row-major scalars or row vectors |
| `mul(M, v)` | `(matN, vecN) -> vecN` | Matrix-vector product |
| `mul(A, B)` | `(matN, matN) -> matN` | Matrix-matrix product |
| `transpose(M)` | `(matN) -> matN` | Compile-time register transpose (`0` instructions emitted!) |
| `trace(M)` | `(matN) -> f64` | Diagonal sum |
| `det(M)` | `(matN) -> f64` | Exact branchless determinant (`mat2`, `mat3`, `mat4`) |
| `inverse(M)` | `(matN) -> matN` | Analytical branchless inverse (`mat2`, `mat3`, `mat4`) |
| `rot2(angle)` | `(f64) -> mat2` | 2D rotation matrix |
| `rot_x(a)` / `rot_y(a)` / `rot_z(a)` | `(f64) -> mat3` | 3D axis rotation matrices |
| `translate(v3)` / `translate(tx, ty, tz)` | `-> mat4` | 3D translation matrix |
| `scale(s)` / `scale(sx, sy)` / `scale(sx, sy, sz)` / `scale(v)` | `-> mat2` or `mat4` | Uniform or non-uniform scale matrix |
| `shear2(sx, sy)` | `(f64, f64) -> mat2` | 2D shear / skew matrix `[[1, sx], [sy, 1]]` |
| `shear3(xy, xz, yx, yz, zx, zy)` | `(6 x f64) -> mat3` | 3D shear / skew matrix |
| `trs(t, q, s)` | `(vec3, vec4, vec3) -> mat4` | Direct Translation-Rotation-Scale composition $T(t) R(q) S(s)$ |
| `look_at(eye, target, up)` | `(vec3, vec3, vec3) -> mat4` | Right-handed camera view matrix |
| `perspective(fov_y, aspect, near, far)` | `(4 x f64) -> mat4` | Right-handed perspective projection (`[-1, 1]` NDC) |
| `ortho(l, r, b, t, near, far)` | `(6 x f64) -> mat4` | Right-handed orthographic projection (`[-1, 1]` NDC) |
| `qmul(a, b)` | `(vec4, vec4) -> vec4` | Hamilton quaternion product `(x, y, z, w)` |
| `qconj(q)` | `(vec4) -> vec4` | Quaternion conjugate `(-x, -y, -z, w)` |
| `qrot(q, v)` | `(vec4, vec3) -> vec3` | Rotate `vec3` by unit quaternion |
| `qaxis(axis, angle)` | `(vec3, f64) -> vec4` | Unit quaternion from axis (auto-normalized) and angle |
| `qeuler(rx, ry, rz)` | `(f64, f64, f64) -> vec4` | Unit quaternion from Euler angles ($q_z q_y q_x$) |
| `nlerp(q1, q2, t)` | `(vec4, vec4, f64) -> vec4` | Branchless shortest-path normalized quaternion blend |
| `slerp(q1, q2, t)` | `(vec4, vec4, f64) -> vec4` | Exact constant-velocity spherical linear interpolation |
| `qmat3(q)` / `qmat4(q)` | `(vec4) -> mat3` / `mat4` | Convert unit quaternion to rotation matrix |
| `qtwist(q, axis)` | `(vec4, vec3) -> vec4` | Swing-twist decomposition: extract twist quaternion around `axis` |
| `dq(real, dual)` | `(vec4, vec4) -> dq` | Construct dual quaternion from real & dual `vec4` parts |
| `dq_from_rt(q, t)` | `(vec4, vec3) -> dq` | Construct unit dual quaternion from rotation quat & translation |
| `dq_mul(a, b)` | `(dq, dq) -> dq` | Dual quaternion rigid transform composition |
| `dq_norm(d)` | `(dq) -> dq` | Normalize & orthogonalize dual quaternion |
| `dq_transform(d, p)` | `(dq, vec3) -> vec3` | Transform 3D point by unit dual quaternion |
| `dq_blend(a, b, t)` | `(dq, dq, f64) -> dq` | Shortest-arc Dual Quaternion Linear Blending (DLB) |

### 1.5 Type Conversions & Range Guards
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
| **Skeletal FK, IK & Ragdoll** | `<l01q/skeleton.h>` | Topological FK (`Mat4f`, `Mat3x4f`, `DualQuatf`, `eval_fk_mat4/mat3x4/dq`, `eval_fk_dq_crowd_lod<SimdF32>`), FABRIK IK (`solve_fabrik`, `solve_fabrik_crowd<SimdF32>`), and PBD/Verlet crowd ragdoll (`step_ragdoll_crowd<SimdF32>`). |
| **Mesh Skinning** | `<l01q/skinning.h>` | Indexed 4-bone CPU LBS (`skin_lbs_4bone`) & DQS (`skin_dqs_4bone`), zero-branch L01Q SIMD 2-bone DQS (`skin_dqs_2bone_soa<SimdF32>`), and GPU `RGBA32F` palette packer (`pack_dq_palette_rgba32f`). |
| **Benchmarking** | `<l01q/bench.h>` | `do_not_optimize`, `rdtsc_start`/`rdtsc_end` (x86 `rdtsc`/`rdtscp`, ARM64 `cntvct_el0`), `bench`, interleaved `compare`, Linux `PmuCounters` (`IPC`, `branch_misses`). |
| **Hardware Probe** | `<l01q/hw.h>` | `VEC_BYTES`, `LANES_U64`, `LANES_U32`, `LANES_F64`, `LANES_F32`, `HAS_MASK_OPS`. |

### 3.1 Skeletal Forward Kinematics, FABRIK IK & PBD Ragdoll Use Cases (`<l01q/skeleton.h>`)
All FK routines require a **topologically sorted** parent index array (`parents[i] < i`, root bones have `parents[i] == -1`; verify with `l01q::skel::is_topologically_sorted(parents)`):

- **Single hero character with scale/skew** → `eval_fk_mat3x4` (48 B/bone, 36 FMAs — 25% less bandwidth and ~44% less math than `eval_fk_mat4`) + `compute_skin_mat3x4(world, inv_bind, skin)` for GPU bone palettes.
- **Single hero character (rigid bones / Dual Quaternion Skinning)** → `eval_fk_dq` (32 B/bone — a 128-bone skeleton fits in 4 KB L1d cache and feeds directly into candy-wrapper-free DQS).
- **Single-chain IK (1 hero character / few chains)** → `solve_fabrik(joints, bone_lengths, target, iterations = 4)`. Zero allocations, NaN-safe, ~30–50 ns per 5-bone chain (packing SoA isn't worth it for a single NPC).
- **Shared-rig crowds (e.g., 1 player at index `0` + 100 NPCs at `1..100`)** →
  - **Crowd FK**: `eval_fk_dq_crowd<l01q::SimdF32>(local_soa, world_soa, parents, num_chars)` — runs a `consteval` L01Q `dq_mul` kernel across **8 characters at once on AVX2** (4 on ARM64 NEON / WASM SIMD128) with zero parent-child stalls.
  - **Crowd LOD + Update-Rate Optimization (URO)**: order the rig by LOD tier first while preserving `parent[i] < i` (e.g. bones `0..15` = LOD2 torso/limbs, `16..39` = LOD1 hands/feet, `40..63` = LOD0 fingers/face; validate with `is_lod_prefix_valid(parents, lod_counts)`). Then call `eval_fk_dq_crowd_lod<l01q::SimdF32>(local_soa, world_soa, parents, lod_bone_count, slice_chars, char_offset)` on each LOD bucket — distant LOD2 characters evaluate 75% fewer bones, skip IK, and can optionally update only a slice (`char_offset`, `slice_chars`) per frame.
  - **Crowd FABRIK IK**: `solve_fabrik_crowd<l01q::SimdF32>(joints_soa, num_joints, bone_lengths, targets_soa, num_chars, iterations = 4)` — every character in the SIMD batch has its **own independent IK target, root position, and pose** (only chain length and iteration count are shared). Ideal for terrain foot placement, two-handed rifle aiming, and procedural tentacles/limbs across crowds.
  - **Crowd PBD / Verlet Ragdoll**: `step_ragdoll_crowd<l01q::SimdF32>(ragdoll_soa, num_particles, constraints, num_chars, dt, gravity, damp, ground_damp, iterations)` — runs two zero-branch `consteval` L01Q SIMD kernels (`verlet_step` + `dist_constraint`) for explosive crowd knockbacks, death ragdolls, capes, and ropes bouncing over terrain heightfields.

```cpp
// Example: 101 humanoids (player = 0, NPCs = 1..100) solving independent right-leg foot targets
l01q::skel::solve_fabrik_crowd<l01q::SimdF32>(
    right_leg_joints_soa, /*num_joints=*/3, leg_lengths,
    foot_targets_soa, /*num_chars=*/101, /*iterations=*/4);
```

---

## 4. Modularity, Slim Headers & Feature Opt-Outs

Unused templates and `consteval` built-ins emit **0 bytes** in native C++ binaries. To also minimize **compile times**, **header coupling**, and **runtime-compiler WASM size**, L01Q separates its core from optional domain modules:

### 4.1 Slim Core vs. Batteries-Included Umbrella
- **`#include <l01q/core.h>`** — pulls in only the `consteval` compiler, IR, magic-div, branchless helpers, and hardware probe. Skips `ring.h`, `batch*.h`, `debug.h`, `lut2d.h`, `map.h`, `cal.h`, `lockfree.h`, `quant.h`, and `thread.h`. Include any of those individually only when needed.
- **`#include <l01q/l01q.h>`** — batteries-included umbrella for quickstarts and demos.

### 4.2 Compiler Built-in Opt-Out Macros
Built-in modules (`builtins_linalg.h` and `builtins_anim.h`) are auto-discovered by `<l01q/compiler.h>` and can be stripped at compile time by defining macros before including L01Q (or via `-D` compiler flags):

| Macro | Effect |
| --- | --- |
| `L01Q_NO_ANIM` | Omits `<l01q/builtins_anim.h>` (`translate`, `scale`, `shear2/3`, `trs`, `look_at`, `perspective`, `ortho`, `q*`, `nlerp`, `slerp`, `dq*`). |
| `L01Q_NO_LINALG` | Omits `<l01q/builtins_linalg.h>` (`vec2..4`, `mat2..4`, `mul`, `det`, `inverse`, `rot*`), implies `L01Q_NO_ANIM`, and strips `elem_regs[16]` from `ExprVal`/`VarEntry` (saving ~4.6 KB of `consteval`/WASM stack per `Compiler` frame). |
| `L01Q_MINIMAL` | Shorthand for `L01Q_NO_LINALG` + `L01Q_NO_ANIM` (scalar/bitwise/math-only compiler). |

```cpp
#define L01Q_MINIMAL          // optional: strip linalg + animation built-ins
#include <l01q/core.h>        // slim core only (no ring/map/cal/lut2d/debug)
#include <l01q/batch.h>       // add only the domain modules you use
```
