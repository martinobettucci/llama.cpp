# ADR 1 · One Gemma model and scheduler

**Implementation decision.** Use upstream release v1.0.0 at `2d8a32502909ca065c41c4cf5f2fb1c427c047fc`. Its server already parses typed questions, creates parent and child tasks for a shared prefix, reads per-token embeddings and serializes answers. The system-one fork at `acc45ff0e9814453c847648de5aeafe1ccefaa53` implements additional CLI, batch and diffusion workflows. The release already supplies the HTTP and scheduler primitives needed for the text port.

**Weights and execution.** The scheduler owns one model and one context. It loads the D1A adapter at scale zero. When launching a decision task it sets that slot's D1A scale to one, so the effective update is alpha/rank times BA. The learned matrices stay separate. The decision task uses its own causal sequence, BOS, state, question, option delimiters and final decision token. Each independent question continues the common prefix with its own sequence positions. Requests can arrive together. The scheduler executes compatible slots together and switches adapter and graph on its inference thread.

**Cache boundary.** Both transitions compare the incoming LoRA configuration with the previous slot configuration. An incompatible transition removes that sequence from KV memory and clears its prompt. The cross-slot saved prompt cache is disabled in hybrid mode. The decision adapter is reserved for decision tasks, including when another request supplies LoRA overrides. Persisted slot files and backend sampling are currently unsupported with D1A.

**Decision output.** Gemma exposes its post-final-normalization embeddings. A decision batch skips the vocabulary projection and returns embeddings for its prefill. The four F32 head tensors are loaded once. A CPU GGML graph evaluates affine projections of the final decision state and the option end states, takes their dot products and divides by the square root of the pointer width. The existing System One formatter divides by the stored temperature once and applies softmax. No sampler or decode loop participates. When the backbone runs on a GPU, the readout consumes hidden rows on the host. A future device-resident head can reduce that transfer.

**Compatibility.** The decision bundle records SHA-256 digests for each accepted backbone, adapter and head, and the training revision. The server verifies the bundle before loading the hybrid model. It checks the Gemma architecture, layer count, embedding width, five delimiter spellings, readout type, matrix shapes and temperature. Callers should select a trusted config alongside the weights. A local config is a compatibility declaration, not a signature from the publisher.

**Current limits.** The decision port accepts text and can insert the shared Gemma image, audio and video input spans after the D1A state delimiter. The generative and decision routes use the same server-owned projector context. A decision row must fit the slot context. The scheduler copies the hidden rows at option endings and the final decision position into request-local storage as each logical batch finishes. Releasing the slot clears those rows. The host CUDA tests exercised the RTX 4070 Laptop GPU. Metal and ROCm still require suitable hardware. The loopback HTTP tests exercise the native server listener, routes and scheduler in the same process.

## Measured CPU allocations

The host RTX 4070 Laptop GPU subsequently passed all 108 native cases at five backbone precisions and served both APIs over loopback. The Q8_0 and BF16 native argmaxes agreed with the D1A CUDA reference on all 108 inputs. The CUDA backend places decoder weights and the LoRA on the GPU and keeps host allocations for embeddings. The pointer graph reads selected hidden states on the CPU. Results, including lower-precision disagreements, are in the workspace benchmark directories.

On the Ryzen 7 7735HS, the Q4_K_M Linux build reported 2,195,564,684 bytes of host model buffers and 1,121,845,248 bytes of CPU repack buffers. The active decision bundle added 96,632,832 bytes of LoRA buffers and a 3,149,616-byte pointer arena. That is 3.01% of the backbone allocation. Sharing the backbone reduces the sum of those weight allocations by 49.26% relative to two independent native loads, calculated as `1 - (B + D) / (2B + D)`, with B the backbone allocation and D the decision allocation.

Linux can share file-backed pages across two independent processes. The peak sampled PSS was 3.815 GiB across both warmed Q4_K_M processes and 3.072 GiB for the mixed hybrid process in this run. That is a 19.5% reduction in peak sampled PSS. The dual-process comparator here uses a native Q4_K_M decision process. The original D1A Torch process requires a separate comparison. The CPU backend reports a distinct compute buffer and an 18,874,368-byte context allocation for the 1024-token two-slot workload.

## Separate contexts on one model

The CPU probe attached a second chat context directly to the same model pointer. On one 82-token decision row, all 35 residual-layer dumps and the final normalized readout rows were byte-identical between the one-context and two-context probes. Chat logits in the isolated context retained their original digest after the decision. Each 256-token context reported 4,718,592 bytes of context memory and 143,663,104 bytes of compute buffers with the trace settings. The model buffers describe the same shared allocation in both reports. The production scheduler uses one context to avoid the second set of context and compute buffers.

## ADR 2 · Reuse the upstream scheduler and adapt the decision readout

The pinned system-one fork has its own `tools/system-one` CLI, batch tool and diffusion runner. It also exposes `/v1/systemone` in its HTTP server. Its readouts include letter distributions, masked slots and a causal pointer. Its packing and tokenizer depend on the checkpoint. For some templates the reference tokenizer processes segments individually. The fork's causal pointer keeps option keys across microbatches until the final query arrives. Its converter can fold calibration into the weights.

The selected upstream release already parses typed questions, schedules related sequences and formats option distributions. The hybrid uses these implementations. The D1A port adds its own delimiter tokenization, conditional LoRA, final-normalized hidden rows, affine Q/K pointer and checkpoint temperature. It retains marked rows even when a question crosses batch boundaries. This keeps the D1A calibration and the original chat graph independent. The Gemma graph already schedules the per-layer token lookup in host memory. Replacing the scheduler or importing the fork's diffusion graph would add code outside this causal checkpoint's execution path.

These choices can be checked in the fork snapshots at `tools/system-one/{README.md,system-one.cpp}` and `tools/server/server.cpp`, and in the upstream `tools/server/server-decision.cpp` and `src/models/gemma4.cpp`. The codebase and model revision identifiers are listed in the workspace source manifest.

## ADR 3 · Share the Gemma projector

The original D1A media implementation puts projected media between the learned state delimiter and the state text. The server builds that prefix from the two original token IDs and the existing mtmd input chunks. The option and pointer positions include the length of the media span. Text-only requests continue through the original tokenization path. The F16 projector adds a 985,654,080-byte distribution file and uses the upstream Gemma vision and audio encoders.

On the Q4_K_M CPU build, two uniformly colored images, two synthetic spoken color names and two single-color videos yielded the expected choice and zero output tokens. The image requests also covered two equivalent input forms and one grouped yes/no question. All three runs retained the 602 tracked backbone tensor allocations and reproduced the initial text chat logit digest. These fixtures exercise data flow and isolation. Media quality on natural scenes and conversational audio requires a separate evaluation.

## ADR 4 · Schedule decision prefills during streaming generation

On two slots with different adapter settings, a running decoder previously claimed every batch until its stream ended. A Q8_0 loopback test on the RTX 4070 Laptop measured 2.412 s for a one-question decision submitted after the first content from a 192-token completion. The generation slot had been released by the time the decision returned.

When a D1A prefill has a slot and the preceding batch used another mode, the scheduler gives the decision a batch. On the following turn an active decoder can advance again. Each batch keeps one compatible adapter configuration. Admission still requires an available slot.

On the same RTX, the decision returned in 36.4 ms while the same stream task was active. Its probability matched the isolated control, it generated zero tokens, and the complete stream text matched the isolated deterministic completion. Reproduce this check with `scripts/dual-mode/check-http.py --stream-concurrency` and its model and output arguments.
