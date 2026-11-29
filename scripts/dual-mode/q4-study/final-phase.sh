#!/usr/bin/env bash
# From the workspace root, after the selection is journaled: ./run-limited.sh bash engine/scripts/dual-mode/q4-study/final-phase.sh SELECTED
set -euo pipefail
sel=${1:?Usage: final-phase.sh SELECTED_VARIANT}
root=$PWD
py="$root/.venv/bin/python"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LD_LIBRARY_PATH="$root/tools-local/cuda-12.4/lib"
g=models/gemma
v=models/q4v2
cfg=$v/decision-config.json
base=$v/gemma-Q4-$sel.gguf
run_dir=benchmarks/q4v2-distill2/run-$sel-f32
bundle=$v/d1a-distilled-$sel-f32
pool=benchmarks/q4v2-distill2
if [[ ! -e $pool/teacher.jsonl ]]; then
    "$py" engine/scripts/dual-mode/reference.py models/gemma models/d1a $pool/distill.jsonl --device cuda --cpu-ple \
        --output $pool/teacher.jsonl.part
    mv $pool/teacher.jsonl.part $pool/teacher.jsonl
fi
if [[ ! -e $run_dir/selected.json ]]; then
    if [[ -e $run_dir ]]; then
        archive=$(mktemp -d "$pool/interrupted-$sel-XXXXXXXX")
        mv "$run_dir" "$archive/"
    fi
    "$py" -I engine/scripts/dual-mode/q4-study/distill.py train "$base" $pool/teacher.jsonl $pool/distill.jsonl \
        benchmarks/s1-results/reference-development.jsonl benchmarks/s1-bench/development.jsonl "$run_dir" --max-tokens 6000 --lr "${LR:-1e-5}" --evals 8
fi
if [[ ! -e $bundle/decision-config.json ]]; then
    mkdir -p "$bundle"
    "$py" engine/convert_lora_to_gguf.py --base models/gemma --outtype f32 --outfile "$bundle/adapter-f32.gguf" "$run_dir/adapter"
    cp models/d1a/head-f32.gguf "$bundle/head-f32.gguf"
    "$py" -I - "$cfg" "$bundle" <<'PY'
import hashlib, json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text())
bundle = Path(sys.argv[2])
with (bundle / "adapter-f32.gguf").open("rb") as s:
    spec["adapter_sha256"] = hashlib.file_digest(s, "sha256").hexdigest()
spec["decision_model"] = spec["decision_model"] + " (adapter distilled on the Q4 backbone from the BF16 D1A outputs)"
(bundle / "decision-config.json").write_text(json.dumps(spec, indent=2) + "\n")
PY
fi
specs=(BF16=$g/gemma-4-E2B-it-BF16.gguf Q8_0=$g/gemma-4-E2B-it-Q8_0.gguf Q4_K_M=$g/gemma-4-E2B-it-Q4_K_M.gguf Q4_WSP=$g/gemma-Q4_K_M-refit.gguf)
for f in $v/gemma-Q4-*.gguf; do n=$(basename "$f" .gguf); specs+=("${n#gemma-Q4-}=$f@$cfg"); done
specs+=("$sel+F32-DISTILLED=$base@$bundle/decision-config.json@$bundle")
SPLITS="development test" bash engine/scripts/dual-mode/q4-study/evaluate-all.sh benchmarks/s1-results "${specs[@]}"
gen=(BF16=$g/gemma-4-E2B-it-BF16.gguf Q8_0=$g/gemma-4-E2B-it-Q8_0.gguf Q4_K_M=$g/gemma-4-E2B-it-Q4_K_M.gguf Q4_WSP=$g/gemma-Q4_K_M-refit.gguf)
for f in $v/gemma-Q4-*.gguf; do n=$(basename "$f" .gguf); gen+=("${n#gemma-Q4-}=$f"); done
"$py" -I engine/scripts/dual-mode/q4-study/gen_kl.py build-cuda-sync/bin/llama-perplexity benchmarks/s1-bench/test.jsonl 16 benchmarks/q4v2-gen-test "${gen[@]}"
# The distilled bundle shares its backbone's chat path (D1A is off for chat), so its chat KL is that backbone's row.
mkdir -p benchmarks/q4v2-report-f32
for split in development test; do
    "$py" -I engine/scripts/dual-mode/q4-study/report.py benchmarks/s1-results $split benchmarks/q4v2-report-f32/$split \
        --gen benchmarks/q4v2-gen-$split/summary.json --sizes benchmarks/q4v2-variants/sizes.json
done
date -Iseconds > benchmarks/q4v2-report-f32/finished
