#!/usr/bin/env bash
# From the prepared workspace: ./run-limited.sh bash engine/scripts/dual-mode/qualify-cuda.sh NEW_DIRECTORY
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
out=$(realpath -m "$1")
mkdir "$out"
root=$PWD
py="$root/.venv/bin/python"
scripts=engine/scripts/dual-mode
bin=${DUAL_MODE_BIN:-build-cuda-ada/bin}
baseline_dir=${DUAL_MODE_BASELINE:-build-baseline-cuda}
baseline=$baseline_dir/build/bin/test-dual-mode
bundle=models/d1a
q8=models/gemma/gemma-4-E2B-it-Q8_0.gguf
wsp=models/gemma/gemma-Q4_K_M-refit.gguf
m1=models/gemma/gemma-4-E2B-it-Q4_M1.gguf
bf16=models/gemma/gemma-4-E2B-it-BF16.gguf
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export LD_LIBRARY_PATH="$root/tools-local/cuda-12.4/lib"
cases="$out/cases.jsonl"
ref="$out/reference.jsonl"

run() {
    printf '%s ' "$(date -Iseconds)" >> "$out/commands.log"
    printf '%q ' "$@" >> "$out/commands.log"
    printf '\n' >> "$out/commands.log"
    "$@"
}

run "$py" "$scripts/make-cases.py" reference "$cases"
case_digest=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cases_sha256"])' "$scripts/reference-sources.json")
printf '%s  %s\n' "$case_digest" "$cases" | run sha256sum --check
run "$py" "$scripts/reference.py" models/gemma "$bundle" "$cases" --device cuda --cpu-ple \
    --trace "$out/reference-trace" --output "$ref"
for quant in BF16 Q8_0 Q6_K Q5_K_M Q4_K_M Q4_WSP Q4_M1; do
    model="models/gemma/gemma-4-E2B-it-$quant.gguf"
    if [[ $quant == Q4_WSP ]]; then model=$wsp; fi
    run "$py" "$scripts/evaluate.py" "$bin/test-dual-mode" "$model" \
        "$bundle" "$cases" "$out/$quant" --device CUDA0 --threads 2 --reference "$ref"
done
run "$py" "$scripts/evaluate.py" "$bin/test-dual-mode" models/ple-google-bf16/gemma-4-E2B-it-Q4_K_M-ple-BF16.gguf \
    "$bundle" "$cases" "$out/ple-bf16" --config models/ple-google-bf16/decision-config.json \
    --device CUDA0 --threads 2 --reference "$ref"
for suite in cases long-options; do
    run "$py" "$scripts/evaluate.py" "$bin/test-dual-mode" "$q8" "$bundle" "engine/tests/dual-mode-$suite.jsonl" \
        "$out/curated-$suite" --device CUDA0 --threads 2
done
run "$py" "$scripts/encoding-fixtures.py" models/gemma "$cases" engine/tests/dual-mode-cases.jsonl \
    engine/tests/dual-mode-encoding-cases.jsonl > "$out/rows.jsonl"
run "$bin/test-d1a-encoding" "$q8" "$bundle/head-f32.gguf" "$out/rows.jsonl" > "$out/encoding.json"
run "$bin/test-d1a-trace" "$out/rows.jsonl" "$out/native-trace" "$bundle/head-f32.gguf" \
    -m "$bf16" --lora "$bundle/adapter-f32.gguf" -c 256 -b 128 -ub 128 -np 1 \
    -t 2 --threads-batch 2 --device CUDA0 -ngl 99
run "$py" "$scripts/compare-trace.py" "$out/native-trace" "$bundle" --reference "$out/reference-trace" \
    > "$out/trace-parity.json"

run env PYTHONPATH="$root/reference/d1a/clients/python" "$py" "$scripts/check-http.py" \
    "$bin/llama-server" "$q8" "$bundle" "$out/http" --d1a-sdk --stream-concurrency --llm-only
# Q8 is the parity reference; Q4 M1 is the default backbone of the distribution.
run env PYTHONPATH="$root/reference/d1a/clients/python" "$py" "$scripts/check-http.py" \
    "$bin/llama-server" "$m1" "$bundle" "$out/Q4_M1-http" --d1a-sdk --stream-concurrency --llm-only
for model in "$q8" "$m1"; do
    stress="$out/stress.jsonl"
    if [[ $model == "$m1" ]]; then stress="$out/Q4_M1-stress.jsonl"; fi
    run "$bin/test-dual-mode" --stress 8 -m "$model" --decision-adapter "$bundle/adapter-f32.gguf" \
        --decision-head "$bundle/head-f32.gguf" --decision-config "$bundle/decision-config.json" \
        -c 2048 -np 2 -b 256 -ub 128 -t 2 --threads-batch 2 --device CUDA0 -ngl 99 --jinja --reasoning off \
        > "$stress"
done
run "$py" "$scripts/make-media-cases.py" "$out/clips.jsonl"
for suite in images clips; do
    media="$out/clips.jsonl"
    if [[ $suite == images ]]; then media=engine/tests/dual-mode-image-cases.jsonl; fi
    run "$py" "$scripts/evaluate.py" "$bin/test-dual-mode" "$q8" "$bundle" "$media" "$out/$suite" \
        --mmproj models/gemma/mmproj-F16.gguf --device CUDA0 --threads 2
done

# The pristine binary on this host uses the separately installed GGML from the pinned source.
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$root/$baseline_dir/ggml/lib"
run "$py" "$scripts/compare-generative.py" "$baseline" "$bin/test-dual-mode" "$q8" "$bundle" "$out/chat"
for scenario in A B C D E F; do
    run "$py" "$scripts/memory-matrix.py" "$baseline" "$bin/test-dual-mode" models "$cases" "$out/memory" \
        --reference-python "$py" --gpu-layers 12 --scenario "$scenario"
done
run "$py" "$scripts/qualification-results.py" "$out" > "$out/summary.json"
date -Iseconds > "$out/finished"
