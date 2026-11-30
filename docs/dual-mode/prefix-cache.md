# Chat and decision prefix reuse on the RTX 4070 Laptop

The test alternated a chat, a decision on a ledger, a continuation of the chat, then a different decision question on the same ledger. Both routes used one resident backbone. The first warm trial omitted the slot and cache identifiers. Each profile ran 24 paired warm and cold trials through the loopback HTTP APIs with two slots, 4096 total context tokens, batch 256 and microbatch 128. E2B used Q4 WSP and E4B used Q4_K_M. The complete sequence produced 432 logged requests per profile, with additional trials for single-slot restoration, eviction, authentication and streaming.

| Request | Input | Reused | Recomputed | E2B cold p50 / p95 (ms) | E2B warm p50 / p95 (ms) | E4B cold p50 / p95 (ms) | E4B warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continue chat after a decision | 261 | 246 | 15 | 85.56 / 91.20 | 65.61 / 74.63 | 150.92 / 162.60 | 107.52 / 118.08 |
| Change the decision question after chat | 261 | 246 | 15 | 89.17 / 93.02 | 36.07 / 39.82 | 139.77 / 143.94 | 56.12 / 62.42 |
| Repeat the decision | 261 | 256 | 5 | 83.04 / 88.78 | 28.33 / 30.08 | 133.26 / 137.79 | 45.96 / 48.99 |
| Repeat the chat | 261 | 260 | 1 | 83.40 / 87.64 | 51.72 / 56.20 | 149.73 / 161.12 | 80.38 / 85.52 |
| Edit the chat inside the ledger | 243 | 118 | 125 | 49.24 / 52.09 | 36.88 / 39.63 | 95.18 / 98.03 | 64.97 / 67.58 |

The table gives client-observed end-to-end latency. Each cold request processed every input token. A repeated decision needs its option markers and pointer readout again. A repeated chat needs the logits at its final input position. Peak sampled process VRAM during the two-slot short runs was 1756 MiB for E2B and 3350 MiB for E4B.

Both profiles also ran on a 4860-token document with two 8192-token slots. After switching routes, a continued chat reused 4875/4890 tokens, a new decision question reused 4863/4878, and a late edit to the document reused 3327/3688. All measured scores matched the corresponding warm run that stayed on one route. In the native full-vocabulary probe, all 262144 chat logits matched that same-route warm control exactly on both sizes. Maximum absolute cold-to-warm logit differences were 0.429 on E2B and 0.325 on E4B. Changing the length of a CUDA prefill can change floating-point results. The HTTP test checks the returned answers and compares the selected token log probabilities and decision probabilities with independently measured cold batch shapes.

A four-slot control submitted three typed questions, inserted a chat and then submitted four questions on the same ledger. At microbatch 1 the grouped and independent cold probabilities matched exactly. At microbatch 128 the largest absolute grouped-versus-independent probability differences on the changed request were 0.01094 (E2B) and 0.01128 (E4B). Those same differences appeared when the server ran only decisions. Inserting the chat changed the measured probabilities by zero on both backbones. Reproduce this control with `scripts/dual-mode/check-multi-kv.py SERVER BUNDLE OUTPUT --size E4B` or the E2B profile.

Two different API keys produced separate cold first requests. Returning to the first key reused 244 chat tokens or 263 decision tokens. A one-slot run restored prefixes from host RAM. Under an intentionally small budget of 9 MiB on E2B or 28 MiB on E4B, an evicted prefix became cold and produced the same answer. A decision submitted during a 192-token stream finished while that stream was still active on both sizes.

In a separate single-slot replay at 4096 context tokens, changing the host cache budget from 0 to 512 MiB made both cross-route hits possible. The largest observed saved snapshot totals were 11.36 MiB for E2B and 36.87 MiB for E4B. After the last request, process PSS was 14.8 MiB higher on E2B and 49.1 MiB higher on E4B. The corresponding GPU readings were unchanged at 1746 MiB and 3322 MiB. These are measured costs for this request sequence. Longer prompts and more active sessions can consume more of the configured budget.

With each size's F16 projector, a repeated test image, audio clip or video reused 98, 48 or 359 decision input tokens respectively. Changing the content left only 3, 3 or 5 reusable leading tokens. Both sizes gave the expected red and blue choices. These measurements cover the supplied color images, spoken labels and single-color clips.

## Held-out decision traffic

All 2947 held-out decisions were also sent through HTTP with the default cache, one local client, and fresh servers for the two test partitions. The cache included valid leading tokens reused across different questions. Both Q4 profiles used the same 1179445 input tokens.

| Backbone | Tokens reused | Correct with cache | Correct in independent cold evaluation | Same winning label as cold |
|---|---:|---:|---:|---:|
| E2B Q4 WSP | 234754 | 1709 / 2947 | 1708 / 2947 | 2876 / 2947 |
| E4B Q4_K_M | 122372 | 1957 / 2947 | 1960 / 2947 | 2926 / 2947 |

The same host cache budget holds fewer E4B states because its snapshots are larger. Cache-hit counts depend on request order and eviction. The largest cold reference margins for a changed label were 0.0931 on E2B and 0.0315 on E4B. Applications that need the exact cold result can set `cache_prompt: false` on that request.

Run the [HTTP reproduction command](README.md#numerical-and-concurrency-checks) to generate per-request JSONL including actual token counts, durations, process PSS and GPU memory. The [scheduler description](architecture.md) covers cache ownership and eviction.
