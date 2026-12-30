#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/docs}"

mkdir -p "${OUT_DIR}"

echo "[1/3] Compiling L0 runtime to WebAssembly..."
em++ -O3 -msimd128 -std=c++23 -fwasm-exceptions \
    -I"${REPO_ROOT}/include" \
    "${SCRIPT_DIR}/wasm_bridge.cpp" \
    -s MODULARIZE=1 \
    -s EXPORT_NAME="createL0Studio" \
    -s EXPORTED_FUNCTIONS='["_l0_compile","_l0_eval"]' \
    -s EXPORTED_RUNTIME_METHODS='["ccall","UTF8ToString"]' \
    -s ALLOW_MEMORY_GROWTH=1 \
    -s STACK_SIZE=1048576 \
    -s ENVIRONMENT='web,node' \
    -o "${OUT_DIR}/l0_studio.js"

echo "[2/3] Generating static examples.json..."
python3 "${SCRIPT_DIR}/gen_examples.py" "${REPO_ROOT}" "${OUT_DIR}/examples.json"

echo "[3/3] Copying static index.html..."
cp "${SCRIPT_DIR}/index.html" "${OUT_DIR}/index.html"

ls -lh "${OUT_DIR}/index.html" "${OUT_DIR}/l0_studio.js" "${OUT_DIR}/l0_studio.wasm" "${OUT_DIR}/examples.json"
echo "Done! Static L0 Studio WASM bundle ready in: ${OUT_DIR}"
