#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/docs/crowd_anim}"

mkdir -p "${OUT_DIR}"

if ! command -v em++ >/dev/null 2>&1; then
    for candidate in "$HOME/emsdk/emsdk_env.sh" "/opt/emsdk/emsdk_env.sh"; do
        if [[ -f "$candidate" ]]; then
            # shellcheck disable=SC1090
            source "$candidate" >/dev/null 2>&1
            break
        fi
    done
fi

echo "[1/2] Compiling L01Q Crowd Animation 128-Bone WASM SIMD128..."
em++ -O3 -msimd128 -std=c++23 -fwasm-exceptions -fconstexpr-steps=16777216 \
    -Wall -Wextra -Wpedantic \
    -I"${ROOT_DIR}/include" \
    "${SCRIPT_DIR}/crowd_wasm.cpp" \
    -s MODULARIZE=1 \
    -s EXPORT_NAME="createCrowdAnimModule" \
    -s ENVIRONMENT='web,node' \
    -s STACK_SIZE=1048576 \
    -s ALLOW_MEMORY_GROWTH=1 \
    -s EXPORTED_FUNCTIONS='["_crowd_init","_crowd_trigger_ragdoll","_crowd_throw_grenade","_crowd_step","_crowd_positions_ptr","_crowd_rifles_ptr","_crowd_hand_targets_ptr","_crowd_aiming_ptr","_crowd_aim_target_ptr","_crowd_hero_pos_ptr","_crowd_grenade_ptr","_crowd_parents_ptr","_crowd_lods_ptr","_crowd_stats_json","_crowd_run_benchmark"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","HEAPF32","HEAP32","HEAPU8"]' \
    -o "${OUT_DIR}/crowd_anim.js"

echo "[2/2] Copying static index.html..."
cp "${SCRIPT_DIR}/index.html" "${OUT_DIR}/index.html"
ls -lh "${OUT_DIR}/"
echo "Done! Crowd Anim WASM bundle ready in: ${OUT_DIR}"
