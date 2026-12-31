# L0 + C++23 Solution for Dave's Garage Primes (`PlummersSoftwareLLC/Primes`)

Faithful (`faithful=yes`) Sieve of Eratosthenes implementations powered by [L0](https://github.com/j6c-001/L0) `consteval`-compiled, zero-branch, zero-`idiv` kernels.

## Algorithms Included

1. **`l0_base`** (`algorithm=base,faithful=yes,bits=1`, 1 thread)
   - Odds-only 1-bit packed sieve (`62.5 KB` for $N = 1,000,000$).
   - Uses L0's `kIsqrt` (branchless 32-step `u64` integer sqrt) and `kOddBit` (pure shift/mask index kernel) + `std::popcount`.
2. **`l0_wheel`** (`algorithm=wheel,faithful=yes,bits=1`, 1 thread)
   - Mod-30 (2-3-5) 8-spoke wheel packing `{1, 7, 11, 13, 17, 19, 23, 29}` into 1 byte per 30 integers (`33.3 KB` total — L1d-resident for $N = 1,000,000$).
   - Uses L0's `kMod30Pos` (128-bit Granlund–Montgomery magic divide/mod 30, 0 branches, 0 hardware `idiv`) + 8-spoke unrolled inner marking loop.
3. **`l0_wheel_mt`** (`algorithm=wheel,faithful=yes,bits=1`, multi-threaded)
   - Runs independent faithful `PrimeSieveWheel` instances across pinned cores via `l0::thread::pin_current_thread`.

## Build & Run

```bash
# Via CMake (from L0 repo root)
cmake --build build-release --target daves_garage_primes -j
./build-release/examples/daves_garage_primes/daves_garage_primes

# Or standalone Docker build (PlummersSoftwareLLC/Primes submission format)
docker build -t prime-l0 examples/daves_garage_primes/
docker run --rm prime-l0
```

## Submitting to `PlummersSoftwareLLC/Primes`

Copy `PrimeL0.cpp`, `Dockerfile`, and this `README.md` into `PrimeCPP/solution_X/` (or `PrimeL0/solution_1/`) in a fork of `PlummersSoftwareLLC/Primes` and open a PR.
