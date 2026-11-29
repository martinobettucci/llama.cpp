# Q4 backbones for dual-mode Gemma 4 E2B-it

Three ways to bring a Q4-sized backbone closer to Q8_0 were compared with the original D1A adapter and head:

1. **Fixed-code refit**: keep every integer code of Unsloth's Q4_K_M and refit the FP16 block scales against BF16. Q4 WSP is
   the earlier unweighted refit (`refit-q4.py`). WSP11 weights the refit by Unsloth's importance matrix
   (`q4-study/refit_weighted.py`).
2. **Same-size reallocation**: requantize the BF16 GGUF with Unsloth's importance matrix and a different tensor-type plan, at a
   file size no larger than Unsloth's Q4_K_M (3 106 738 272 bytes). R0 rebuilds the stock types as a control. M1, M2 and M3 are
   manual plans (`q4-study/plan.py`). AUTO uses `llama-quantize --target-size`.
3. **Reallocation plus a distilled adapter**: train the D1A LoRA on the selected backbone to reproduce D1A on BF16.

The November 27 release selected Q4 M1 as its default. The current workspace defaults to Q4 WSP. Build M1 with `scripts/dual-mode/make-q4-m1.sh`.

## Benchmark and protocol

The System One benchmark (`q4-study/build.py`, seed `gemma-s1-bench-01`) has three disjoint splits: test (1521 questions:
JevBench easy and hard, the strands-decider evaluation files, six Kev test suites), development (400) and a distillation prompt
pool. Every state and group appears in one split only, and the earlier evaluation corpora are excluded. The reference is the
original D1A on BF16 in Torch. The selection rule was fixed before the run: lowest development mean KL to D1A-BF16, eligible
only at or below the stock size and at or below stock Q4_K_M chat KL. The test split was read only after the choice was
recorded. Chat KL is the token-level KL against BF16 from `llama-perplexity --kl-divergence` on 512-token chunks of benchmark
states (16 chunks for test). All measurements ran on an NVIDIA GeForce RTX 4070 Laptop GPU with the weights allocated on CUDA0.

## Test results (1521 questions)

D1A-BF16 in Torch answers 69.43 % correctly.

| Backbone | Correct | Agree with D1A-BF16 | Decision KL | Chat KL | Same top token | File MiB | GPU weights MiB | Host weights MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 69.76 % | 98.62 % | 0.0007 | 0.0058 | 97.5 % | 4814 | 2419 | 2788 |
| Q4_K_M (Unsloth) | 68.70 % | 93.23 % | 0.0151 | 0.1384 | 88.2 % | 2963 | 1408 | 1756 |
| Q4 WSP | 69.17 % | 92.50 % | 0.0152 | 0.1458 | 87.8 % | 2963 | 1408 | 1756 |
| WSP11 | 68.77 % | 93.10 % | 0.0154 | 0.1390 | 88.2 % | 2963 | 1408 | 1756 |
| R0 (control) | 68.77 % | 92.97 % | 0.0151 | 0.1364 | 88.1 % | 2962 | 1407 | 1756 |
| **Q4 M1** | **70.22 %** | **97.76 %** | **0.0020** | **0.0316** | **94.3 %** | 2895 | 1918 | 1178 |
| M3 | 70.09 % | 97.30 % | 0.0025 | 0.0391 | 93.6 % | 2772 | 1794 | 1178 |
| AUTO | 68.97 % | 97.44 % | 0.0032 | 0.0329 | 93.7 % | 2963 | 1688 | 1575 |
| M2 | 69.49 % | 96.98 % | 0.0044 | 0.0537 | 92.4 % | 2870 | 1595 | 1476 |
| M1 + distilled D1A | 70.15 % | 97.76 % | 0.0021 | 0.0316 | 94.3 % | 2895 | 1918 | 1178 |

Paired bootstrap 95 % intervals on the same questions:

- **M1 vs Q4_K_M:** correct +1.51 points [+0.33, +2.76], agreement +4.54 [+3.29, +5.92].
- **M1 vs Q8_0:** correct +0.46 [−0.13, +1.05], agreement −0.85 [−1.58, −0.20].
- **Q4 WSP vs Q4_K_M:** correct +0.46 [−0.07, +0.99], agreement −0.72 [−1.31, −0.13].

M1's tensor types: per-layer embedding table Q3_K, all attention projections Q8_0, all FFN projections Q6_K. The tensors that
Unsloth's Q4_K_M stores as Q6_K are raised to Q8_0. `token_embd` stays Q4_K. The K/V projections of the KV-sharing layers 15–34
are never read and stay Q4_0, as `llama-quantize` writes them. The memory columns are the CUDA0 and host weight buffers that the
server reported with `-c 16384 -np 2`. The KV cache and compute buffers add 135 MiB on the GPU for every backbone.

## Findings

- **Refitting scales on fixed codes does not move the Q4 error.** Q4 WSP and WSP11 keep the stock decision KL and chat KL. On
  this test, Q4 WSP agrees slightly less with D1A than the stock file does.
- **Reallocation at the same file size recovers most of the gap.** M1 closes about 91 % of the Q4_K_M → Q8_0 gap in decision KL
  and about 80 % in chat KL, and its accuracy is within noise of Q8_0. The bytes come from the per-layer embedding table, which
  tolerates Q3_K and lives in host memory. They are spent on GPU-resident attention and FFN weights. M1 therefore uses 510 MiB
  more VRAM and 578 MiB less host memory than Q4_K_M, and 501 MiB less VRAM than Q8_0. No variant was built at equal VRAM.
- **The archived distilled adapter gained no test accuracy.** The historical trainer cast the original F32 adapter to BF16
  before optimization and consumed 5,232 of the 5,247 available cases. Step 41 of 327 lowered Torch development KL from
  0.00179 to 0.00164. In native test inference the selected adapter scored 1,067/1,521 with mean KL 0.002053. The original
  adapter scored 1,068/1,521 with mean KL 0.002038. Both agreed with D1A on 1,487 cases. Distillation improved the
  99th-percentile KL from 0.027 to 0.022. The published bundle uses the original adapter.

## Files

- [`q4-study/test.md`](q4-study/test.md) and [`q4-study/development.md`](q4-study/development.md): full reports, including
  results by suite, Brier and ECE. The matching `.json` files hold the machine-readable values.
- [`q4-study/sizes.json`](q4-study/sizes.json): variant sizes and SHA-256.
- [`q4-study/chat-kl-test.json`](q4-study/chat-kl-test.json) and [`q4-study/chat-kl-development.json`](q4-study/chat-kl-development.json):
  chat KL measurements.
- [`q4-study/s1-bench-manifest.json`](q4-study/s1-bench-manifest.json) and [`q4-study/distill-pool-manifest.json`](q4-study/distill-pool-manifest.json):
  split contents and digests.
- [`q4-study/distill-log.jsonl`](q4-study/distill-log.jsonl) and [`q4-study/distill-selected.json`](q4-study/distill-selected.json):
  the distillation run.
- `scripts/dual-mode/q4-study/`: the scripts that produced these results. Run them from the workspace root, through the
  workspace launcher.

The [recovery study](recovery/README.md) covers the corrected adapter training, the optional token-table variant and the broader decision tests.
