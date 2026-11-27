#!/usr/bin/env bash
# From the workspace root: ./run-limited.sh bash engine/scripts/dual-mode/q4-study/select-phase.sh
# Development split only: decisions and chat KL of every backbone, the distillation teacher, and the mapping proof.
set -euo pipefail
root=$PWD
py="$root/.venv/bin/python"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LD_LIBRARY_PATH="$root/tools-local/cuda-12.4/lib"
g=models/gemma
v=models/q4v2
cfg=$v/decision-config.json
"$py" -I - "$cfg" <<'PY'
import hashlib, json, sys
from pathlib import Path
spec = json.loads(Path("models/d1a/decision-config.json").read_text())
for f in sorted(Path("models/q4v2").glob("gemma-Q4-*.gguf")):
    with f.open("rb") as s:
        spec["backbone_sha256"][hashlib.file_digest(s, "sha256").hexdigest()] = f.name
Path(sys.argv[1]).write_text(json.dumps(spec, indent=2) + "\n")
PY
specs=()
for f in $v/gemma-Q4-*.gguf; do n=$(basename "$f" .gguf); specs+=("${n#gemma-Q4-}=$f@$cfg"); done
SPLITS=development bash engine/scripts/dual-mode/q4-study/evaluate-all.sh benchmarks/s1-results "${specs[@]}"
gen=(BF16=$g/gemma-4-E2B-it-BF16.gguf Q8_0=$g/gemma-4-E2B-it-Q8_0.gguf Q4_K_M=$g/gemma-4-E2B-it-Q4_K_M.gguf Q4_WSP=$g/gemma-Q4_K_M-refit.gguf)
for f in $v/gemma-Q4-*.gguf; do n=$(basename "$f" .gguf); gen+=("${n#gemma-Q4-}=$f"); done
[[ -e benchmarks/q4v2-gen-development/summary.json ]] || \
    "$py" -I engine/scripts/dual-mode/q4-study/gen_kl.py build-cuda-sync/bin/llama-perplexity benchmarks/s1-bench/development.jsonl 8 \
        benchmarks/q4v2-gen-development "${gen[@]}"
[[ -e benchmarks/q4v2-distill/mapping-bf16.json ]] || { mkdir -p benchmarks/q4v2-distill
    "$py" -I engine/scripts/dual-mode/q4-study/distill.py check $g/gemma-4-E2B-it-BF16.gguf benchmarks/q4v2-distill/mapping-bf16.json; }
if [[ ! -e benchmarks/q4v2-distill/teacher.jsonl ]]; then
    "$py" engine/scripts/dual-mode/reference.py models/gemma models/d1a benchmarks/s1-bench/distill.jsonl --device cuda --cpu-ple \
        --output benchmarks/q4v2-distill/teacher.jsonl.part
    mv benchmarks/q4v2-distill/teacher.jsonl.part benchmarks/q4v2-distill/teacher.jsonl
fi
"$py" -I engine/scripts/dual-mode/q4-study/report.py benchmarks/s1-results development benchmarks/q4v2-select/development \
    --gen benchmarks/q4v2-gen-development/summary.json --sizes benchmarks/q4v2-variants/sizes.json
