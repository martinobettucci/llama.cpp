#!/usr/bin/env bash
# Run from the prepared workspace with ./run-limited.sh bash engine/scripts/dual-mode/q4-study/embedding-recovery.sh NEW_DIR
set -euo pipefail
out=${1:?Provide a new experiment directory}
resume=${2:-}
if [[ $resume != --resume ]]; then mkdir "$out"; fi
py=.venv/bin/python
export HF_HUB_OFFLINE=1 LD_LIBRARY_PATH="$PWD/tools-local/cuda-12.4/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
bin=build-cuda-sync/bin
base=models/gemma/gemma-4-E2B-it-BF16.gguf
stock=release-m1-cuda/gemma-4-E2B-it-Q4_K_M.gguf
m1=release-m1-cuda/gemma-4-E2B-it-Q4_M1.gguf
model="$out/gemma-M1-token-Q5_K.gguf"
imatrix=tools-local/downloads/unsloth-imatrix/imatrix_unsloth.gguf
if [[ $resume != --resume ]]; then
"$py" -I engine/scripts/dual-mode/q4-study/plan.py "$stock" ple=q3_k attn=q8_0 ffn=q6_k q6=q8_0 tok=q5_k --write "$out/types.txt" > "$out/plan.txt"
"$py" -I - "$out/types.txt" <<'PY'
from pathlib import Path
import sys
original = Path("engine/scripts/dual-mode/q4-m1.types").read_text()
token = r"^token_embd\.weight$=q4_k"
if original.count(token) != 1 or Path(sys.argv[1]).read_text() != original.replace(token, token.replace("q4_k", "q5_k")):
    raise ValueError("plan must differ only in the tied token embedding")
PY
"$bin/llama-quantize" --imatrix "$imatrix" --tensor-type-file "$out/types.txt" "$base" "$model.part" Q4_K_M 2 > "$out/quantize.log" 2>&1
"$py" -I - "$model" "$stock" "$m1" "$out/decision-config.json" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
model, stock, m1, out = map(Path, sys.argv[1:])
part = Path(str(model) + ".part")
if part.stat().st_size != m1.stat().st_size + 50_331_648 or part.stat().st_size > stock.stat().st_size:
    raise ValueError("quantizer output has unexpected file size")
with part.open("rb") as stream:
    sha = hashlib.file_digest(stream, "sha256").hexdigest()
spec = json.loads(Path("release-m1-cuda/decision-config.json").read_text())
spec["backbone_sha256"][sha] = model.name
out.write_text(json.dumps(spec, indent=2) + "\n")
part.rename(model)
PY
else
    "$py" -I - "$model" "$out/decision-config.json" <<'PYRESUME'
import hashlib
import json
import sys
from pathlib import Path
model, config = map(Path, sys.argv[1:])
with model.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if json.loads(config.read_text())["backbone_sha256"].get(digest) != model.name:
    raise ValueError("candidate checksum mismatch")
PYRESUME
fi
for split in development test; do
    cases="benchmarks/s1-bench/$split.jsonl"
    chunks=8
    if [[ $split == test ]]; then chunks=16; fi
    if [[ ! -s $out/$split/run.json ]]; then
        "$py" engine/scripts/dual-mode/evaluate.py "$bin/test-dual-mode" "$model" release-m1-cuda "$cases" "$out/$split" \
        --device CUDA0 --threads 2 --ctx 16384 --config "$out/decision-config.json" --reference "benchmarks/s1-results/reference-$split.jsonl"
    fi
    "$py" -I engine/scripts/dual-mode/q4-study/gen_kl.py "$bin/llama-perplexity" "$cases" "$chunks" "$out/generation-$split" \
        "BF16=$base" "M1=$m1" "M1-token-Q5_K=$model"
done
# The project's warm, matched 12-trial chat benchmark, with two blocks per model in ABBA order.
mkdir -p "$out/timing"
for run in 1-M1 2-candidate 3-candidate 4-M1; do
    weights=$m1
    if [[ $run == *-candidate ]]; then weights=$model; fi
    "$bin/test-dual-mode" --bench-chat 12 -m "$weights" --decision-adapter release-m1-cuda/adapter-f32.gguf \
        --decision-head release-m1-cuda/head-f32.gguf --decision-config "$out/decision-config.json" \
        -c 2048 -np 2 -b 256 -ub 128 -t 2 --threads-batch 2 --device CUDA0 -ngl 99 --no-warmup --jinja --reasoning off \
        > "$out/timing/$run.jsonl" 2> "$out/timing/$run.log"
done
"$py" -I engine/scripts/dual-mode/chat-metrics.py --upstream "$out/timing/1-M1.jsonl" "$out/timing/4-M1.jsonl" \
    --hybrid "$out/timing/2-candidate.jsonl" "$out/timing/3-candidate.jsonl" > "$out/timing/comparison.json.part"
mv "$out/timing/comparison.json.part" "$out/timing/comparison.json"
