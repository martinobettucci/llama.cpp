#!/usr/bin/env bash
set -euo pipefail
binary=${1:?Usage: serve-resident.sh SERVER BUNDLE [llama-server options]}
bundle=${2:?Missing GGUF bundle directory}
shift 2
export LLAMA_ARG_PORT=${LLAMA_ARG_PORT:-8080}
model=${DUAL_MODE_MODEL:-$bundle/gemma-4-E2B-it-Q4_M1.gguf}
config=${DUAL_MODE_CONFIG:-$bundle/decision-config.json}
exec "$binary" -m "$model" --alias gemma \
    --decision-adapter "$bundle/adapter-f32.gguf" --decision-head "$bundle/head-f32.gguf" \
    --decision-config "$config" --device CUDA0 -ngl 99 \
    --sleep-idle-seconds -1 --host 127.0.0.1 --metrics \
    -np 64 -c 32768 -b 512 -ub 128 -t 2 --threads-batch 2 --threads-http 72 \
    --jinja --reasoning off "$@"
