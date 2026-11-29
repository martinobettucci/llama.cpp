#!/usr/bin/env bash
# From the workspace root: ./run-limited.sh bash engine/scripts/dual-mode/q4-study/make-variants.sh
# Same-size Q4 variants from the Google BF16 GGUF with Unsloth's imatrix, plus the fixed-code weighted refit (WSP v1.1).
set -euo pipefail
root=$PWD
py="$root/.venv/bin/python"
dest=models/q4v2
log=benchmarks/q4v2-variants
mkdir -p "$dest" "$log"
rev=0314792d7f1f7e229411f620751375812bb9faf2
stock=models/gemma/gemma-4-E2B-it-Q4_K_M.gguf
bf16=models/gemma/gemma-4-E2B-it-BF16.gguf
budget=$(stat -c %s "$stock")
imx=tools-local/downloads/unsloth-imatrix/imatrix_unsloth.gguf
cuda="$root/tools-local/cuda-12.4"
export LD_LIBRARY_PATH="$cuda/lib" OPENBLAS_NUM_THREADS=1
run() { printf '%s %s\n' "$(date -Iseconds)" "$(printf '%q ' "$@")" >> "$log/commands.log"; "$@"; }

if [[ ! -e $imx ]]; then
    mkdir -p "$(dirname "$imx")"
    run curl -fsSL --retry 3 -D "$imx.headers" -o "$imx.part" \
        "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/$rev/imatrix_unsloth.gguf_file"
    etag=$(grep -i '^x-linked-etag:' "$imx.headers" | tail -1 | tr -d '\r"' | awk '{print $2}')
    echo "$etag  $imx.part" | sha256sum --check
    mv "$imx.part" "$imx"
fi
run env PATH="$root/tools-local/cmake/cmake/data/bin:$PATH" cmake --build build-cuda-sync --parallel 2 --target llama-quantize llama-perplexity

q=build-cuda-sync/bin/llama-quantize
variant() {  # NAME [GROUP=TYPE ...]
    local name=$1; shift
    local out=$dest/gemma-Q4-$name.gguf
    [[ -e $out ]] && return
    run "$py" -I engine/scripts/dual-mode/q4-study/plan.py "$stock" "$@" --write "$log/$name.types" > "$log/$name.plan"
    run "$q" --imatrix "$imx" --tensor-type-file "$log/$name.types" "$bf16" "$out.part" Q4_K_M 2 > "$log/$name.log" 2>&1
    mv "$out.part" "$out"
}
variant R0
variant M1 ple=q3_k attn=q8_0 ffn=q6_k q6=q8_0
variant M2 ple=q4_k attn=q5_k ffn=q5_k
variant M3 ple=q3_k attn=q6_k ffn=q6_k q6=q6_k
if [[ ! -e $dest/gemma-Q4-AUTO.gguf ]]; then
    run "$q" --imatrix "$imx" --target-size "$budget" --state-file "$log/AUTO.bpw_state" "$bf16" "$dest/gemma-Q4-AUTO.gguf.part" Q4_K_M 2 \
        > "$log/AUTO.log" 2>&1
    mv "$dest/gemma-Q4-AUTO.gguf.part" "$dest/gemma-Q4-AUTO.gguf"
fi
if [[ ! -e $dest/gemma-Q4-WSP11.gguf ]]; then
    if [[ -e $dest/gemma-Q4-WSP11.gguf.part || -e $log/WSP11.json.part ]]; then
        saved=$(mktemp -d "$log/interrupted-WSP11-XXXXXXXX")
        for part in "$dest/gemma-Q4-WSP11.gguf.part" "$log/WSP11.json.part"; do
            [[ ! -e $part ]] || mv "$part" "$saved/"
        done
    fi
    run "$py" -I engine/scripts/dual-mode/q4-study/refit_weighted.py "$stock" "$bf16" "$imx" \
        "$dest/gemma-Q4-WSP11.gguf.part" "$log/WSP11.json.part" > "$log/WSP11.log"
    mv "$log/WSP11.json.part" "$log/WSP11.json"
    mv "$dest/gemma-Q4-WSP11.gguf.part" "$dest/gemma-Q4-WSP11.gguf"
fi
"$py" -I - "$dest" "$budget" "$log/sizes.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
d, budget, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
rows = {}
for f in sorted(d.glob("gemma-Q4-*.gguf")):
    with f.open("rb") as s:
        rows[f.name] = dict(bytes=f.stat().st_size, within_budget=f.stat().st_size <= budget, sha256=hashlib.file_digest(s, "sha256").hexdigest())
out.write_text(json.dumps(dict(budget=budget, variants=rows), indent=2) + "\n")
print(json.dumps(rows, indent=1))
PY
