#!/usr/bin/env bash
# From the prepared workspace: ./run-limited.sh bash engine/scripts/dual-mode/make-q4-m1.sh BUILD_BIN_DIR
# Build the optional Q4 M1 backbone from Google's BF16 GGUF with Unsloth's importance matrix and the pinned tensor types of
# q4-m1.types: per-layer table Q3_K, attention Q8_0, FFN Q6_K, stock Q6_K tensors Q8_0, all other tensors as in Unsloth's Q4_K_M.
# The file is no larger than Unsloth's Q4_K_M (3 106 738 272 bytes).
set -euo pipefail
export LD_LIBRARY_PATH="$PWD/tools-local/cuda-12.4/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bin=${1:?Usage: make-q4-m1.sh BUILD_BIN_DIR}
here=$(dirname "$0")
rev=0314792d7f1f7e229411f620751375812bb9faf2
bf16=models/gemma/gemma-4-E2B-it-BF16.gguf
imx=tools-local/downloads/unsloth-imatrix/imatrix_unsloth.gguf
out=models/gemma/gemma-4-E2B-it-Q4_M1.gguf
if [[ ! -e $imx ]]; then
    mkdir -p "$(dirname "$imx")"
    curl -fsSL --retry 3 -D "$imx.headers" -o "$imx.part" \
        "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/$rev/imatrix_unsloth.gguf_file"
    etag=$(grep -i '^x-linked-etag:' "$imx.headers" | tail -1 | tr -d '\r"' | awk '{print $2}')
    echo "$etag  $imx.part" | sha256sum --check
    mv "$imx.part" "$imx"
fi
"$bin/llama-quantize" --imatrix "$imx" --tensor-type-file "$here/q4-m1.types" "$bf16" "$out.part" Q4_K_M 2
mv "$out.part" "$out"
sha256sum "$out"
