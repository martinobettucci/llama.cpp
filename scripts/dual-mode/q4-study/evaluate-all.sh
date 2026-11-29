#!/usr/bin/env bash
# From the workspace root: ./run-limited.sh bash engine/scripts/dual-mode/q4-study/evaluate-all.sh OUT NAME=MODEL[@CONFIG[@ADAPTER_DIR]] ...
# Runs the Torch D1A BF16 reference once per split (cached in OUT), then each native backbone on both splits.
set -euo pipefail
out=$(realpath -m "${1:?Usage: evaluate-all.sh OUT NAME=MODEL[@CONFIG[@ADAPTER_DIR]] ...}")
shift
root=$PWD
py="$root/.venv/bin/python"
scripts=engine/scripts/dual-mode
bin=${DUAL_MODE_BIN:-build-cuda-sync/bin}
bench=benchmarks/s1-bench
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LD_LIBRARY_PATH="$root/tools-local/cuda-12.4/lib"
mkdir -p "$out"
run() { printf '%s %s\n' "$(date -Iseconds)" "$(printf '%q ' "$@")" >> "$out/commands.log"; "$@"; }
read -ra splits <<< "${SPLITS:-development test}"
for split in "${splits[@]}"; do
    [[ $split == development || $split == test ]] || { echo "Unknown split $split" >&2; exit 2; }
    if [[ ! -e $out/reference-$split.jsonl ]]; then
        run "$py" "$scripts/reference.py" models/gemma models/d1a "$bench/$split.jsonl" --device cuda --cpu-ple \
            --output "$out/reference-$split.jsonl.part"
        mv "$out/reference-$split.jsonl.part" "$out/reference-$split.jsonl"
    fi
done
for spec in "$@"; do
    name=${spec%%=*}
    IFS=@ read -r model config adapters <<< "${spec#*=}"
    for split in "${splits[@]}"; do
        dest="$out/$name/$split"
        [[ -s $dest/run.json && -s $dest/metrics.json ]] && continue
        mkdir -p "$out/$name"
        run "$py" "$scripts/evaluate.py" "$bin/test-dual-mode" "$model" "${adapters:-models/d1a}" "$bench/$split.jsonl" "$dest" \
            --device CUDA0 --threads 2 --ctx 16384 --reference "$out/reference-$split.jsonl" ${config:+--config "$config"}
    done
done
date -Iseconds > "$out/finished-$(date +%s)"
