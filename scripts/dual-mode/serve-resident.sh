#!/usr/bin/env bash
set -euo pipefail
binary=${1:?Usage: serve-resident.sh SERVER BUNDLE [--size E2B|E4B] [llama-server options]}
bundle=${2:?Missing GGUF bundle directory}
shift 2
export LLAMA_ARG_PORT=${LLAMA_ARG_PORT:-8080}
size=E2B
if [[ ${1:-} == --size ]]; then
    size=${2:?--size requires E2B or E4B}
    shift 2
fi
case "$size" in
    E2B) default_model=gemma-Q4_K_M-refit.gguf; slots=64; context=32768 ;;
    E4B) default_model=gemma-4-E4B-it-Q4_K_M.gguf; slots=2; context=16384 ;;
    *) echo "Unknown size: $size (expected E2B or E4B)" >&2; exit 2 ;;
esac
model=${DUAL_MODE_MODEL:-$bundle/$default_model}
config=${DUAL_MODE_CONFIG:-$bundle/decision-config.json}
python3 - "$config" "$size" <<'PYPROFILE'
import json, sys
from pathlib import Path
actual = json.loads(Path(sys.argv[1]).read_text())["base_model"]
if actual != f"google/gemma-4-{sys.argv[2]}-it":
    sys.exit(f"Requested {sys.argv[2]} with incompatible decision configuration for {actual}")
PYPROFILE
exec "$binary" -m "$model" --alias gemma \
    --decision-adapter "$bundle/adapter-f32.gguf" --decision-head "$bundle/head-f32.gguf" \
    --decision-config "$config" --device CUDA0 -ngl 99 \
    --sleep-idle-seconds -1 --host 127.0.0.1 --metrics \
    -np "$slots" -c "$context" -b 512 -ub 128 -t 2 --threads-batch 2 --threads-http 72 \
    --jinja --reasoning off "$@"
