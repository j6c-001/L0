#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCS="${1:-${REPO_ROOT}/docs}"

COMMON_FLAGS=(
    -O3 -msimd128 -std=c++23 -fwasm-exceptions -fconstexpr-steps=16777216
    -I"${REPO_ROOT}/include"
    -s MODULARIZE=1
    -s ALLOW_MEMORY_GROWTH=1
    -s STACK_SIZE=1048576
    -s ENVIRONMENT='web,node'
)

echo "=== [1/5] L01Q Studio ==="
"${REPO_ROOT}/examples/l01q_studio/wasm/build_wasm.sh" "${DOCS}"

echo "=== [2/5] Audio Viz ==="
mkdir -p "${DOCS}/audio_viz"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/audio_viz/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createAudioViz" \
    -s EXPORTED_FUNCTIONS='["_viz_compile","_viz_step","_malloc","_free"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPF32"]' \
    -o "${DOCS}/audio_viz/audio_viz.js"
cp "${REPO_ROOT}/examples/audio_viz/wasm/index.html" "${DOCS}/audio_viz/index.html"

echo "=== [3/5] Fractal Viz ==="
mkdir -p "${DOCS}/fractal_viz"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/fractal_viz/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createFractalViz" \
    -s EXPORTED_FUNCTIONS='["_frac_compile_palette","_frac_compile_custom","_frac_resize","_frac_compute","_frac_colorize"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPU8"]' \
    -o "${DOCS}/fractal_viz/fractal_viz.js"
cp "${REPO_ROOT}/examples/fractal_viz/wasm/index.html" "${DOCS}/fractal_viz/index.html"

echo "=== [4/5] Trench Runner ==="
mkdir -p "${DOCS}/trench_runner"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/games/trench_runner/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createTrenchRunner" \
    -s EXPORTED_FUNCTIONS='["_trench_reset","_trench_step","_trench_width","_trench_height","_trench_dead","_trench_dist","_trench_speed"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPU8"]' \
    -o "${DOCS}/trench_runner/trench_runner.js"
cp "${REPO_ROOT}/examples/games/trench_runner/wasm/index.html" "${DOCS}/trench_runner/index.html"

echo "=== [5/6] Horde Survivor ==="
mkdir -p "${DOCS}/horde_survivor"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/games/horde_survivor/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createHordeSurvivor" \
    -s EXPORTED_FUNCTIONS='["_horde_reset","_horde_step","_horde_n_enemies","_horde_kills","_horde_hp","_horde_hx","_horde_hy","_horde_ex","_horde_ey","_horde_bx","_horde_by","_horde_blife","_horde_px","_horde_py","_horde_plife"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPF32"]' \
    -o "${DOCS}/horde_survivor/horde_survivor.js"
cp "${REPO_ROOT}/examples/games/horde_survivor/wasm/index.html" "${DOCS}/horde_survivor/index.html"

echo "=== [6/7] ITCH 5.0 Pipeline ==="
mkdir -p "${DOCS}/itch_pipeline"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/itch_pipeline/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createItchPipeline" \
    -s EXPORTED_FUNCTIONS='["_itch_init","_itch_default_kernel","_itch_preset_source","_itch_compile_risk","_itch_process_packet"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall"]' \
    -o "${DOCS}/itch_pipeline/itch_pipeline.js"
cp "${REPO_ROOT}/examples/itch_pipeline/wasm/index.html" "${DOCS}/itch_pipeline/index.html"

echo "=== [7/8] Game of Life (64-bit SWAR) ==="
mkdir -p "${DOCS}/game_of_life"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/game_of_life/wasm/wasm_bridge.cpp" \
    -s EXPORT_NAME="createGameOfLife" \
    -s EXPORTED_FUNCTIONS='["_life_width","_life_height","_life_generation","_life_popcount","_life_default_rule","_life_clear","_life_seed_preset","_life_stamp","_life_compile_rule","_life_step_and_render"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPU8"]' \
    -o "${DOCS}/game_of_life/game_of_life.js"
cp "${REPO_ROOT}/examples/game_of_life/wasm/index.html" "${DOCS}/game_of_life/index.html"

echo "=== [8/8] Formal Throughput Benchmarks ==="
mkdir -p "${DOCS}/benchmarks"
em++ "${COMMON_FLAGS[@]}" \
    "${REPO_ROOT}/examples/benchmarks/wasm/wasm_bridge.cpp" \
    "${REPO_ROOT}/examples/benchmarks/baseline_fastmath.cpp" \
    -s EXPORT_NAME="createL01QBenchmarks" \
    -s EXPORTED_FUNCTIONS='["_bench_count","_bench_registry_json","_bench_run_json","_bench_inspect_json","_bench_roofline_json"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall"]' \
    -o "${DOCS}/benchmarks/l01q_benchmarks.js"
cp "${REPO_ROOT}/examples/benchmarks/wasm/index.html" "${DOCS}/benchmarks/index.html"

echo "=== Summary ==="
du -sh "${DOCS}" "${DOCS}"/*
