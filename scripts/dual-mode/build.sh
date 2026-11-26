#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd)
out="${BUILD_DIR:-$src/build-dual}"
cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF "$@"
cmake --build "$out" --parallel "${BUILD_JOBS:-4}" --target llama-server test-dual-mode test-d1a-encoding test-d1a-trace
