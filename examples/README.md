# L01Q Examples & Games

Each directory under `examples/` is a standalone CMake project that consumes the `l01q::l0` target.

## Included Projects

| Project | Path | Description |
| --- | --- | --- |
| **Hello L01Q** | `examples/hello_l01q/` | Minimal `consteval`-compiled branchless kernel example |
| **Formal Throughput Benchmarks** | `examples/benchmarks/` | 14-workload comparison suite (Pure Math, Quant, SIMD/DSP, Systems) with interleaved AB/BA RDTSC, Linux PMU (`--pmu`), `--json`/`--markdown`/`--csv`, and [live WASM UI](https://j6c-001.github.io/L01Q/benchmarks/) |
| **L01Q REPL** | `examples/l01q_repl/` | Interactive REPL with `:load`, `:examples`, `:ir`, `:audit`, `:trace`, `:cpp` + bundled `.l01q` kernels |
| **BVH Skeletal Animation** | `examples/anim_bvh/` | BVH parser/cooker, smallest-three `u64` bitfield quaternion compression, 8-wide AVX2 `SimdF32` NLERP & Crowd FK + `anim_viewer` |
| **Live Audio Visualizer** | `examples/audio_viz/` | 64-band L01Q AVX2 Goertzel spectrum analyzer + 5 hot-reloadable `.l01q` visualizer kernels (edit & save live!) |
| **Horde Survivor** | `examples/games/horde_survivor/` | 24k–64k enemy arena with L01Q AVX2 steering, homing bolts, particles, and live L01Q-vs-Scalar FPS toggle |
| **CPU Trench Runner** | `examples/games/trench_runner/` | 18-step unrolled 3D SDF software raymarcher running 8 pixels/instruction in L01Q AVX2 `SimdF32` |
| **Skeleton Siege** | `examples/games/skeleton_siege/` | Closed 3D arena with L01Q parallel nav-field re-routing, destructible barricades, 5 animation states, 2-bone Arm IK, 4 armed NPC archetypes, and exploding 3D skeletons |
| **Boids Symphony** | `examples/games/boids_symphony/` | Up to 128k multi-core L01Q AVX2 3D boids across 10 species with L01Q 8-band Goertzel audio DSP, per-species trajectories & audio modulation, autonomous flying camera, and Shift-toggled slider UI |

## Building

```bash
cmake -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
```

## Third-Party Assets & Online Sources (Credits)

We gratefully acknowledge the following public datasets and open-source resources used in the examples:

### Motion Capture (`.bvh` files)
- **Carnegie Mellon University Graphics Lab Motion Capture Database**
  - Source: <http://mocap.cs.cmu.edu/>
  - BVH conversion mirror: **`una-dinosauria/cmu-mocap`** (<https://github.com/una-dinosauria/cmu-mocap>)
  - Clips used in `examples/anim_bvh/assets/` and `examples/games/skeleton_siege/assets/`:
    - `cmu_02_01_walk.bvh` (Subject 02, Trial 01 — Walk)
    - `cmu_09_01_run.bvh` (Subject 09, Trial 01 — Run)
    - `cmu_16_01_jump.bvh` (Subject 16, Trial 01 — Jump)
    - `cmu_17_02_heavy.bvh` (Subject 17, Trial 02 — Expressive/Heavy Walk, trimmed to 360 frames)
    - `cmu_80_01_idle.bvh` (Subject 80, Trial 01 — Standing Idle, trimmed to 240 frames)
  - *CMU mocap data is free for all uses including commercial (credit: mocap.cs.cmu.edu, funded in part by NSF EIA-0196217).*

### Sample Audio Tracks (`.mp3` files)
- **SoundHelix** algorithmic music examples by Thomas Schürger
  - Source: <https://www.soundhelix.com/audio-examples>
  - Tracks used in `examples/games/boids_symphony/assets/` (trimmed to 75s loops):
    - `01_synth_pulse.mp3` (`SoundHelix-Song-1.mp3`)
    - `02_electro_drive.mp3` (`SoundHelix-Song-3.mp3`)
    - `03_cosmic_arp.mp3` (`SoundHelix-Song-8.mp3`)
    - `04_neon_horizon.mp3` (`SoundHelix-Song-4.mp3`)
    - `05_cyber_groove.mp3` (`SoundHelix-Song-6.mp3`)
    - `06_orbital_drift.mp3` (`SoundHelix-Song-10.mp3`)

### System Libraries & Tools
- **GLFW3** (<https://www.glfw.org/>) — Windowing & input
- **OpenGL** — Real-time 3D rendering
- **FFmpeg** (<https://ffmpeg.org/>) & **PulseAudio / PipeWire (`paplay`)** — Real-time audio decoding & playback
