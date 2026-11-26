# Gemma 4 E2B-it with D1A decisions

The hybrid server loads a Gemma 4 E2B-it GGUF, a D1A LoRA and a four-tensor pointer head. Chat and completions use the original Gemma text decoder. A decision runs a causal prefill and scores each option at its closing delimiter. The API accepts several questions about the same state.

## Build and prepare the weights

From the fork root, use a C++17 compiler, CMake and Python 3.12 for conversion. The server itself runs entirely in C++. The build script accepts llama.cpp CMake options. CPU is the backend exercised during development.

```sh
./scripts/dual-mode/build.sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python scripts/dual-mode/prepare.py ./models --quant Q4_K_M
```

## Start and call the server

```sh
build-dual/bin/llama-server \
  -m models/gemma/gemma-4-E2B-it-Q4_K_M.gguf --alias gemma \
  --decision-adapter models/d1a/adapter-f32.gguf \
  --decision-head models/d1a/head-f32.gguf \
  --decision-config models/d1a/decision-config.json \
  -c 8192 -np 2 -b 256 -ub 128 --host 127.0.0.1 --port 8080

curl -sS http://127.0.0.1:8080/v1/models
curl -sS -H 'Content-Type: application/json' --data-binary @examples/dual-mode/request.json \
  http://127.0.0.1:8080/v1/systemone
python examples/dual-mode/client.py
```

For LLM-only serving, supply the model path and omit the three decision options. The example uses two scheduler slots. Their context windows must each accommodate the state and the longest individual question. Increase the logical batch size if the suffix from the first option end to the final decision marker exceeds one batch.

## Reproduce the scheduler exercise

```sh
build-dual/bin/test-dual-mode -m models/gemma/gemma-4-E2B-it-Q4_K_M.gguf \
  --decision-adapter models/d1a/adapter-f32.gguf --decision-head models/d1a/head-f32.gguf \
  -c 1024 -np 2 -b 128 -ub 128 -t 4 --threads-batch 4 -ngl 0 --no-warmup
```

The test calls the same route handlers and scheduler used by the HTTP listener. It checks all three question types, isolated and grouped results, mixed requests, normalized probabilities, zero generated tokens and the addresses of the backing tensors. It reports backend allocation sizes. HTTP transport can be checked separately using the client above.

The protocol represents score criteria as an ordered JSON array. Results use zero-based level keys and report their probability-weighted mean. Noul returns the probability of the affirmative option. Choice returns the most probable key and the TypeSafe confidence computed from the distribution.
