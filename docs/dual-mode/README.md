# Gemma 4 E2B-it and E4B-it with D1A decisions

Choose one Gemma size at startup. The server loads one backbone, the matching D1A LoRA and a four-tensor pointer head. Chat and completions use the original Gemma text decoder. A decision runs a causal prefill and scores each option at its closing delimiter. The API accepts several questions about the same state. On the project workstation, prefix each workload with the workspace's `./run-limited.sh` and run it from the workspace root.

With an unpacked release, start one of the following commands from the fork root. Replace the last directory with the local path to that size's bundle. To switch sizes, stop the running server and then start the other profile. Both listen on loopback port 8080.

```sh
scripts/dual-mode/serve-resident.sh build-dual/bin/llama-server ./bundle-e2b --size E2B
```

```sh
scripts/dual-mode/serve-resident.sh build-dual/bin/llama-server ./bundle-e4b --size E4B
```

E2B defaults to Q4 WSP and retains its 64 short slots of 512 tokens. For long E2B conversations or documents, append `-np 2 -c 16384` to use the two 8192-token slots exercised in the long-context cache test. E4B defaults to Q4_K_M and two slots of 8192 tokens each. To serve media, append `--mmproj` with the path to `mmproj-F16.gguf` from the selected bundle.

The [E2B and E4B qualification](dual-size-qualification.md) reports case counts, quality by suite, probability calibration, latency and fidelity to the original unmerged E4B model.

For the E4B Q8 option, set `DUAL_MODE_MODEL="$PWD/bundle-e4b/gemma-4-E4B-it-Q8_0.gguf"` in the server environment and use the same E4B launcher and adapter files. When using the workspace limiter, pass this variable after `./run-limited.sh env`.

Chat and decisions each retain their reusable prefixes across requests. Send the full conversation to `/v1/chat/completions` or the state and current questions to `/v1/systemone`. The scheduler chooses the slot. Chat reports the reused token count in `usage.prompt_tokens_details.cached_tokens`. On decisions, send `"return_cache_stats": true` to see both reused and recomputed token counts. Each API key has its own cache. Clients sharing a key can isolate sessions with a stable `cache_salt`. The [cache documentation](architecture.md) describes memory limits, sliding windows and eviction.

## Build and prepare the weights

From the fork root, use a C++17 compiler, CMake and Python 3.12 for conversion. The server itself runs entirely in C++. The build script accepts llama.cpp CMake options. CPU and NVIDIA CUDA have been exercised on the development workstation.

```sh
./scripts/dual-mode/build.sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python scripts/dual-mode/prepare.py ./models --quant Q4_K_M
python scripts/dual-mode/prepare.py ./models --quant BF16
PYTHONPATH=gguf-py python scripts/dual-mode/refit-q4.py models/gemma/gemma-4-E2B-it-Q4_K_M.gguf \
  models/gemma/gemma-4-E2B-it-BF16.gguf models/gemma/gemma-Q4_K_M-refit.gguf models/gemma/refit.json
```

The local default is Q4 WSP, `gemma-Q4_K_M-refit.gguf`. Q4 M1 is available as an alternative. `make-q4-m1.sh` requantizes the BF16 GGUF with Unsloth's importance matrix and the pinned tensor types of `q4-m1.types`: per-layer embedding table Q3_K, attention Q8_0, FFN Q6_K, the other tensors as in Unsloth's Q4_K_M. The file is 68 MiB smaller than Unsloth's Q4_K_M and reproduces byte for byte: SHA-256 `bedd5e2e1636ab439c53848f3ea1fd32942f41d5838a0cb6d72feb74f7d43149`, listed in `decision-config.json`. It puts 1918 MiB of weights on the GPU instead of 1408 MiB, and keeps 1178 MiB instead of 1756 MiB in host memory. On the 1521-question System One benchmark it matches Q8_0 accuracy and closes about 91 % of the Q4_K_M → Q8_0 gap in decision KL and 80 % in chat KL; see [the Q4 study](q4-study.md). The refit and M1 recipes use BF16 during preparation. Serving uses the prepared GGUF. The stock `gemma-4-E2B-it-Q4_K_M.gguf`, the earlier Q4 WSP refit `gemma-Q4_K_M-refit.gguf` (`refit-q4.py`) and `gemma-4-E2B-it-Q8_0.gguf` work with the same adapter, head and configuration. Q8_0 is the numerical parity reference.

## Start and call the server

```sh
build-dual/bin/llama-server \
  -m models/gemma/gemma-Q4_K_M-refit.gguf --alias gemma \
  --decision-adapter models/d1a/adapter-f32.gguf \
  --decision-head models/d1a/head-f32.gguf \
  --decision-config models/d1a/decision-config.json \
  -c 8192 -np 2 -b 256 -ub 128 --host 127.0.0.1 --port 8080

curl -sS http://127.0.0.1:8080/v1/models
curl -sS -H 'Content-Type: application/json' --data-binary @examples/dual-mode/request.json \
  http://127.0.0.1:8080/v1/systemone
python examples/dual-mode/client.py
```

For LLM-only serving, supply the model path and omit the three decision options. The example uses two scheduler slots. Their context windows must each accommodate the state and the longest individual question. The scheduler retains option-ending rows across logical batches. It supports up to 255 options per question within the slot context.

## Reproduce the scheduler exercise

```sh
build-dual/bin/test-dual-mode -m models/gemma/gemma-4-E2B-it-Q4_K_M.gguf \
  --decision-adapter models/d1a/adapter-f32.gguf --decision-head models/d1a/head-f32.gguf \
  -c 1024 -np 2 -b 128 -ub 128 -t 4 --threads-batch 4 -ngl 0 --no-warmup
```

The test calls the same route handlers and scheduler used by the HTTP listener. It checks all three question types, isolated and grouped results, mixed requests, normalized probabilities, zero generated tokens and the addresses of the backing tensors. It reports backend allocation sizes. HTTP transport can be checked separately using the client above.

The protocol represents score criteria as an ordered JSON array. Results use zero-based level keys and report their probability-weighted mean. Noul returns the probability of the affirmative option. Choice returns the most probable key and the TypeSafe confidence computed from the distribution.

## Resident server and parallel HTTP replay

The launcher starts one loopback server on port 8080 with the Q4 WSP backbone of the bundle directory, `gemma-Q4_K_M-refit.gguf`. Set `DUAL_MODE_MODEL` to select Q4 M1, the stock Q4_K_M or the Q8_0 file. It keeps the two modes loaded across idle periods with `--sleep-idle-seconds -1`. Its text load-test settings allocate 64 slots with 512 context tokens per slot. Choose the context size for your prompts and available VRAM. End the process to release the GPU.

```sh
scripts/dual-mode/serve-resident.sh build-dual/bin/llama-server /path/to/bundle
python3 scripts/dual-mode/resident-load.py build-dual/bin/llama-server /path/to/bundle /path/to/new-results
```

Run the commands separately. The second starts and stops its own server on a free port and needs NVIDIA's `nvidia-smi`. Each of 24 cells has four synchronized waves by default. Clients establish independent HTTP connections before sending their requests together. Load levels are 2, 4, 8, 16, 32 and 64, with 25%, 50%, 75% or 100% chat. At two clients the quarter fractions are exact across successive waves. The two short chat prompts stream 32 tokens. The two decision fixtures use a single yes/no question with an isolated reference probability. The benchmark records raw requests, client-observed time to first content, completion latency, successful requests per second of burst time, active slots from the server log, and GPU memory per server PID between bursts. This measures short bursts on a warm text server. To repeat with Gemma's large per-layer token embedding table explicitly assigned to CUDA, pass `--gpu-ple` to the benchmark, or append `-ot '^per_layer_token_embd\.weight$=CUDA0'` to the server launcher.

## Running on a GPU

For NVIDIA CUDA, build on a host with a working NVIDIA driver and CUDA toolkit. For Vulkan, install the Vulkan development headers and loader, SPIRV-Headers and the GLSL compiler. Use a separate build directory per backend.

```sh
BUILD_DIR="$PWD/build-cuda" ./scripts/dual-mode/build.sh -DGGML_CUDA=ON
build-cuda/bin/llama-server --list-devices

BUILD_DIR="$PWD/build-vulkan" ./scripts/dual-mode/build.sh -DGGML_VULKAN=ON
build-vulkan/bin/llama-server --list-devices
```

Select the identifier shown for the physical card. For example, add `--device CUDA0 -ngl 99` to the server command above when CUDA0 is the intended NVIDIA device. The backbone and its LoRA use llama.cpp's backend placement. The small F32 pointer readout runs on the CPU after the selected hidden rows reach host memory. Request the CPU explicitly with `-ngl 0` for a CPU baseline.

For a hardware-qualified evaluation, use the evaluator below. It records the actual device and its allocated backbone bytes and requires nonzero weight allocation on the requested GPU. Omit `--reference` to compute native-only results.

```sh
python scripts/dual-mode/evaluate.py build-cuda/bin/test-dual-mode \
  models/gemma/gemma-4-E2B-it-Q4_K_M.gguf models/d1a cases.jsonl results-cuda \
  --device CUDA0 --reference d1a-original.jsonl
```

## Numerical and concurrency checks

On the RTX 4070 Laptop both Q4 profiles reused 246 of 261 tokens for a new decision question after chat. The [paired cold and warm measurements](prefix-cache.md) include long documents, changed media, separate API keys, streaming and eviction.

To reproduce the interleaved cache test, use an unpacked bundle and a fresh output directory. The test starts loopback servers in sequence, issues real HTTP requests and saves input, reused and processed token counts for each request. Use `--size E2B` with its bundle to run the same workload on E2B.

```sh
python scripts/dual-mode/check-kv.py build-dual/bin/llama-server ./bundle-e4b ./kv-e4b \
  --size E4B --calibrate --eviction --check-principals
```

For the long-document and memory measurements, run the following commands in sequence. The first takes the development JSONL used by the evaluation, measures the states with the running server's tokenizer, and selects the longest within the 6000-token benchmark limit. The second compares a single slot with and without host snapshots on identical requests.

```sh
python scripts/dual-mode/check-long-kv.py build-dual/bin/llama-server ./bundle-e4b development.jsonl ./kv-long-e4b --size E4B
python scripts/dual-mode/check-kv-memory.py build-dual/bin/llama-server ./bundle-e4b ./kv-memory-e4b --size E4B
```

The following commands use the workspace's model and case paths. Set `fork` to the unpacked llama.cpp source directory. The reference scripts import the original D1A package and its locked Torch dependencies. Use the revision in the source manifest. The native and reference traces compare the first case in the files. Pick a single-question case whose entire row fits one microbatch.

```sh
fork=engine
python "$fork/scripts/dual-mode/encoding-fixtures.py" models/gemma benchmarks/cases.jsonl >reference-rows.jsonl
build/bin/test-d1a-encoding models/gemma/gemma-4-E2B-it-Q4_K_M.gguf models/d1a/head-f32.gguf reference-rows.jsonl
build/bin/test-d1a-trace reference-rows.jsonl native-trace models/d1a/head-f32.gguf \
  -m models/gemma/gemma-4-E2B-it-Q4_K_M.gguf --lora models/d1a/adapter-f32.gguf \
  -c 256 -b 128 -ub 128 -np 1 -t 4 --threads-batch 4 -ngl 0
python "$fork/scripts/dual-mode/reference.py" models/gemma models/d1a benchmarks/cases.jsonl \
  --device auto --trace reference-trace >d1a-original.jsonl
python "$fork/scripts/dual-mode/compare-trace.py" native-trace models/d1a --reference reference-trace
```

The trace contains the residual at each of the 35 decoder layers, final normalized hidden states at all readout positions, raw pointer scores and the calibrated answer. The comparator also replays the source F32 head on the exact native final states. The default first-divergence threshold is 1% relative L2. Use `--relative-threshold` to change it. Pass `--two-contexts` before the fixture path to attach an independent chat context to the same model and measure its additional KV and compute buffers.

The native scheduler test accepts `--bench-chat 12` or `--stress 8` before model options. For the chat-contract and timing trials add `--jinja --reasoning off`. These trials exercise legacy completions, structured JSON, tool calls and streaming. Stress trials cancel a live stream and compare simultaneous chat and binary decisions with their isolated controls. The `/props` response includes the actual decision adapter backend buffer bytes and the pointer head's GGML arena size. Linux process PSS measurements are available through `profile-memory.py`.

## Quantization and packaging

The F32 adapter and head can stay fixed while the backbone varies. Use `prepare.py --quant` for the BF16, Q8_0, Q6_K, Q5_K_M and Q4_K_M distributions. To reproduce the tested mixed model, run `replace-ple.py models/gemma models/ple-google-bf16 --safetensors models/gemma/model.safetensors`. This copies the verified Q4_K_M source and substitutes its per-layer table with the original BF16 tensor from the Google training checkpoint. It verifies every output tensor and writes the derived hash and its two parent hashes to a local configuration. Pass that configuration explicitly when benchmarking the mixed model.

`package.py WORKSPACE NEW_DIRECTORY` creates a local release directory with the Q4 WSP backbone by default. Select another default with `--quant`, and add alternatives with `--also Q4_K_M Q8_0`; this gives the layout of the published distribution. The directory holds the verified GGUF files, decision configuration, source archive, attribution and SHA-256 sums. The source archive uses a clean committed fork and includes build instructions. The source lock and detailed evidence are listed in the workspace README.

## Prepare the original runtime and suites from a fresh workspace

Run these commands from the workspace containing the unpacked fork in `engine/`. The first command downloads the full BF16 Google training revision and five pinned Git checkouts into new directories. The BF16 safetensors file is 10,246,621,918 bytes. Git, Python with huggingface_hub, and uv are required for this workflow. `prepare.py` also supplies the original D1A adapter and F32 head weights. The immutable model and dataset source revisions are recorded in `scripts/dual-mode/reference-sources.json`.

```sh
python engine/scripts/dual-mode/fetch-reference.py .
python engine/scripts/dual-mode/prepare.py models --quant Q4_K_M
uv sync --project reference/d1a --frozen
mkdir -p benchmarks
python engine/scripts/dual-mode/make-cases.py reference benchmarks/cases.jsonl
reference/d1a/.venv/bin/python engine/scripts/dual-mode/reference.py \
  models/gemma models/d1a benchmarks/cases.jsonl --device cpu --trace benchmarks/original-trace \
  >benchmarks/original.jsonl
```

On a CUDA-enabled PyTorch installation, pass `--device cuda` to require the NVIDIA GPU for the original runtime. Add `--cpu-ple` on an 8 GB card to leave the large per-layer lookup table on the CPU. The original table computes its scaled rows on the CPU and those selected rows move to the CUDA transformer. Each reference output row records the device and placement mode. Use `--output FILE` to write to a new JSONL file. The trace and suite comparison commands above also work with this placement.

The transport test starts a local server on an available loopback port, exercises model discovery, deterministic chat before and after a decision, all three typed questions, and a legacy completion. It records the replies and stops the child server. From the workspace root:

```sh
./run-limited.sh env LD_LIBRARY_PATH=tools-local/cuda-12.4/lib python3 engine/scripts/dual-mode/check-http.py \
  build-cuda-ada/bin/llama-server models/gemma/gemma-4-E2B-it-Q4_K_M.gguf models/d1a benchmarks/new-http-run
```

## Compare candidate runtimes

Use the locked 108-case file, the same physical GPU and a new output path for each replay. The workspace has a dedicated PyTorch environment for Strands. Fetch the additional public source readers, then fetch the published checkpoint files by their locked Hub revisions. The downloader verifies existing files and resumes partial downloads. The following commands use the ClassOne and Jeff readers that produced the comparison table.

```sh
s=engine/scripts/dual-mode
./run-limited.sh .venv/bin/python "$s/fetch-reference.py" . --candidate-sources
for repo in devops-thiago/classone-gemma4-e2b jeff-legacy/Jeff-Gemma4-E2B; do
  files=(config.json model.safetensors.index.json tokenizer_config.json tokenizer.json chat_template.jinja)
  case "$repo" in
    devops-thiago/*) files+=(classone_heads.pt gemma4_e2b_codebook_v1.json) ;;
    jeff-legacy/*) files+=(decision_config.json) ;;
  esac
  args=()
  for f in "${files[@]}"; do args+=(--fetch-file "$f"); done
  ./run-limited.sh .venv/bin/python "$s/check-downloads.py" . --repo "$repo" --fetch-weights "${args[@]}"
done
```

Run these commands in Bash from the workspace root. Each `--trace-passes` record includes the device, batch size and sequence length seen at the first text decoder layer. The measurements in the candidate comparison used BF16 with the per-layer embedding table on the host.

```sh
cases=benchmarks/cases.jsonl
out=benchmarks/candidate-replay
mkdir "$out"
replay() {
  local py=$1 src=$2 runtime=$3 checkpoint=$4
  shift 4
  ./run-limited.sh env HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$src" \
    "$py" "$s/candidate-reference.py" "$runtime" "$checkpoint" "$cases" "$@" \
    --device cuda --cpu-ple --trace-passes --output "$out/$runtime.jsonl" || return
  ./run-limited.sh .venv/bin/python "$s/metrics.py" "$cases" "$out/$runtime.jsonl" > "$out/$runtime-metrics.json"
}
replay .venv/bin/python "$PWD/reference/classone/src" classone models/audit/devops-thiago--classone-gemma4-e2b
replay .venv/bin/python "$PWD/reference/jeff-v1/src" jeff models/audit/jeff-legacy--Jeff-Gemma4-E2B
```

With the corresponding local checkpoints, the same function accepts `chon` (source directory `reference/chon`, checkpoint `models/chon`, extra arguments `--backbone models/gemma`), `jevling` (Transformers in the project venv) and both Strands readers (`.venv-strands/bin/python`, source directory `reference/strands-decider/src`). Only Strands v1 requires `--backbone models/gemma`. Both Strands APIs count one output token per typed answer. Their original usage and probabilities are preserved in the results. The per-suite metrics align ClassOne's one-based ordinal probability keys with the zero-based case labels.

## Shared image, audio and video input

Fetch the optional F16 Gemma projector with `prepare.py models --mmproj` and add `--mmproj models/gemma/mmproj-F16.gguf` to the server command. The supplied decision configuration records its SHA-256. The text-only deployment loads the backbone, adapter and head alone. For a distributable package containing the projector, invoke `package.py WORKSPACE NEW_DIRECTORY --mmproj`.

The original D1A media form uses `POST /v1/systemone/media` with one `media` object. Its `type` field accepts `image`, `audio` or `video`, and `data` holds the base64-encoded file. The optional `state` can add a text caption. The regular decision route also accepts this form and its existing `images` array of data URLs. Video decoding uses the upstream mtmd video support and FFmpeg.

The small image cases are in `tests/dual-mode-image-cases.jsonl`. Create reproducible spoken-word and video inputs using `python scripts/dual-mode/make-media-cases.py clip-cases.jsonl` with an FFmpeg build that includes Flite. Pass either case file as the fourth positional argument of `evaluate.py` and supply `--mmproj models/gemma/mmproj-F16.gguf` for the projector. On the RTX 4070 Laptop, Q8_0 answered all four image, two audio and two video cases correctly, with zero output tokens. The CPU smoke used two slots, 4096 context tokens, batch and microbatch sizes of 512, and `--no-mmproj-offload`.

## Inspect server capabilities and validation

With the D1A bundle loaded, `GET /props` returns `decision_weights` with architecture, adapter buffer bytes, head arena bytes and calibration temperature. The metrics endpoint exposes decode calls and generated tokens when started with `--metrics`. The loopback check reads the counters immediately before and after a strict decision.

Run `check-http.py SERVER MODEL BUNDLE NEW_DIRECTORY --d1a-sdk --stream-concurrency --llm-only` in the prepared workspace with the D1A client on `PYTHONPATH`. It checks the three decision types, rejects an empty question map, an unknown type, malformed scoring levels and 256 options, then replays the valid request. After the hybrid server stops, the same executable starts with only the Gemma weights. The test checks its deterministic chat reply, absence of decision allocations and HTTP 501 when a decision is requested. Both local servers terminate before the command exits.

## Weights and measured concurrency

The [model distribution on Hugging Face](https://huggingface.co/P2Enjoy/gemma-4-E2B-it-D1A-GGUF) pairs the Gemma backbone with the D1A adapter and pointer head. The resident launcher accepts the bundle directory and starts its Q4 WSP backbone. To select another backbone, set `DUAL_MODE_MODEL`. Set `DUAL_MODE_CONFIG` only for a backbone that `decision-config.json` does not list.

The [Q8 benchmark](resident-q8.md) and [edited Q4 benchmark](resident-q4.md) cover 2 through 64 simultaneous clients with both embedding placements. [Q4 editing and quality results](q4-weight-edit.md) describe the fixed-size weight edit and its comparison to the original Q4.
