# Gemma Q4 recovery audit

The November 29 replay reproduced every option probability in the four archived Q4 runs. All 400 development and 1,521 test requests and labels matched their pinned source rows. The frozen split SHA-256 digests matched the manifest. The 17 release files listed in SHA256SUMS verified. [Replay results](replication.json) · [Source verifier](../../../scripts/dual-mode/q4-study/verify-recovery.py) · [Release verification](release-checksums.txt)

## Reproduced test results

All four runs used the same 1,521 requests and the physical NVIDIA GeForce RTX 4070 Laptop GPU. Agreement counts matches to the original D1A Torch reference on BF16. KL measures the difference between the reference and native probability distributions. Lower is closer.

| Backbone and adapter | Correct | Agree | Mean decision KL | Vectors exactly reproduced |
|---|---:|---:|---:|---:|
| Stock Q4_K_M | 1,045 | 1,418 | 0.015125 | 1,521 |
| Q4 WSP | 1,052 | 1,407 | 0.015235 | 1,521 |
| M1 | 1,068 | 1,487 | 0.002038 | 1,521 |
| M1 with archived distilled adapter | 1,067 | 1,487 | 0.002053 | 1,521 |

The archived November 27 publication selected M1. The current workspace instructions specify WSP as the local default. The resident launcher, package defaults and qualification script now follow that instruction. The packaging checks rederive historical acceptance from the raw measurements. [Regression checks](regression-checks.json)

## What the decision tests cover

The 400 development decisions choose the checkpoint by mean KL to D1A. The separate 1,521 test decisions contain 800 Kev, 562 Strands and 159 JevBench examples. Across sources, they comprise 674 yes/no decisions, 741 choices and 106 ordinal scores. Of these, 247 exceed 1,536 tokens. JevBench includes all 48 public easy and 111 public hard cases. The 72 public original cases are in the historical regression set below. [Split counts and overlap](split-audit.json) · [Test results by suite](native-test.md)

For a broader accuracy check, the frozen checkpoints also ran on 108 historical regressions, a separately reserved 320-case Kev test and a pinned 1,000-item MMLU-Pro test sample. Two MMLU-Pro rows repeated a normalized state within that sample. The remaining 998 cover 14 subjects. The Kev set spans 17 source groups, including reading comprehension, sentiment, natural language inference, classification and compositional tasks. The check used answer labels for scoring and made no checkpoint changes. Original foundation-model pretraining exposure to these public sources is unknown. [Case provenance and hashes](extended/manifest.json) · [Accuracy by source and subject](extended/accuracy.json)

| Decision test | Cases | Native BF16 | Corrected M1 | M1 with Q5_K token table |
|---|---:|---:|---:|---:|
| Main fixed test | 1,521 | 1,058 | 1,068 | 1,067 |
| Historical regressions | 108 | 96 | 96 | 95 |
| Reserved Kev test | 320 | 257 | 256 | 255 |
| External MMLU-Pro, distinct states | 998 | 317 | 319 | 316 |

Entries are correct answers. The 2,947 test cases exclude the 400 used for checkpoint selection. The main BF16 row uses the verified study archive. All three backbones ran on the three additional sets in this audit. The MMLU-Pro accuracy near 32% across models shows that the larger gap on those academic questions is already present with the BF16 backbone. These are single-question text decisions. The archived M1 qualification also covers HTTP decisions, concurrent streaming and mixed requests. [Native BF16 scores](extended/BF16/metrics.json) · [Archived interface qualification](m1-qualification.json)

## The tied embedding experiment

M1 leaves 70,914,080 bytes below stock Q4_K_M. Changing its tied input/output token table from Q4_K to Q5_K uses 50,331,648 of those bytes. The candidate is 3,086,155,840 bytes. The original D1A head and adapter are shared with M1. The selection criteria were recorded before construction in the operations journal. [Recipe](../../../scripts/dual-mode/q4-study/embedding-recovery.sh) · [Model configuration and SHA-256](embedding/decision-config.json)

| Measurement | M1 | M1 with Q5_K token table |
|---|---:|---:|
| Development decision KL, 400 questions | 0.002110 | 0.001791 |
| Development next-token KL, 2,040 positions | 0.020803 | 0.016247 |
| Test decision KL, 1,521 questions | 0.002038 | 0.001821 |
| Test next-token KL, 4,080 positions | 0.031616 | 0.026922 |
| Test correct | 1,068 | 1,067 |
| Test agreement with D1A | 1,487 | 1,485 |
| Test same top token as BF16 | 94.289% | 95.049% |
| Median warm chat decode, 24 trials per model | 92.14 tok/s | 90.57 tok/s |

Hashing all 601 tensor payloads found exactly 600 identical, with the sole difference in `token_embd.weight`. The candidate met both development quality criteria and fit the stock size budget. [Tensor hashes](embedding/tensor-diff.json) Its retrospective benefit was closer probability distributions. It gained seven correct answers and lost eight. The paired 95% interval was −0.59 to +0.46 percentage points for accuracy and −0.000416 to −0.000039 for mean decision KL. [Paired comparisons](embedding-comparison.json) The table uses the final full-decoder CUDA run for generation. It allocated 4,384.87 MiB of BF16 weights on the GPU and reproduced the archived M1 mean KL on both splits. Across 4,080 test positions, the candidate cut mean next-token KL by 14.85%. Perplexity on those positions rose from 30.526 to 30.756. These generation measurements cover benchmark state text. [Development generation](embedding/generation-development-fullcuda/summary.json) · [Test generation](embedding/generation-test-fullcuda/summary.json)

The warm decode measurements used four alternating blocks in M1/candidate/candidate/M1 order. Two external processes shared GPU memory during timing. An earlier generation control with partial BF16 offload also favored the candidate on both splits. [Warm timings](embedding/timing/comparison.json) · [Partial-offload development](embedding/generation-development/summary.json) · [Partial-offload test](embedding/generation-test/summary.json)

## Distillation defects

The serving loader cast the F32 LoRA factors to BF16 before the optimizer received them. All 24,158,208 values in the archived F32 export were exactly representable in BF16. Only 371 values in the original F32 adapter were. At the selected checkpoint, 17,066,640 values still equalled the rounded original. The old accumulation loop processed 5,232 of 5,247 cases. The trainer now restores every F32 factor from the distributed checkpoint, checks token identity and per-option train/eval probabilities, processes the final group with its actual size, and saves improved checkpoints during training. [Weight comparison](adapter-precision.json) · [Split lengths, sources and overlap](split-audit.json) · [Trainer](../../../scripts/dual-mode/q4-study/distill.py)

The Torch student uses dequantized backbone weights cast to the backbone load dtype and Torch attention. The deployment comparison uses the quantized GGUF and native CUDA kernels. Checkpoint selection uses Torch development KL, and the native decision replay measures any benefit in the shipped engine.

The corrected run completed all 5,247 cases in 328 optimizer updates on the RTX 4070 Laptop GPU, with zero out-of-memory skips. It compared the starting adapter and eight trained checkpoints on the same 400 development cases. The starting adapter had the lowest mean KL (0.001731). The final update reached 0.001814. The native replay of the selected adapter scored 275/400 on development and 1,068/1,521 on test. Relative to the archived distilled adapter it gained six correct test answers and lost five, a net difference of one. The paired 95% interval for the accuracy difference was −0.33 to +0.53 percentage points. [Training log](training.jsonl) · [Selected checkpoint](selected.json) · [Native results and paired intervals](final.json)

The selected export matched all 24,158,208 original F32 values across 410 tensors. Its native CUDA option probabilities matched M1 exactly on all 400 development and 1,521 test cases. [Tensor and output equality checks](final-control.json)

The journal records earlier corrections for an overnight memory stall, a temperature mismatch and a short-input-heavy training pool. The final historical pool has no overlapping normalized states or groups with development or test. Every public JevBench row was already reserved for evaluation or regression. The test was published before this audit. New comparisons on it are retrospective.

To reproduce the corrected training and native evaluation in a prepared workspace, use the command below. The final phase reuses a completed corrected run if present. Historical BF16 training outputs are stored separately.

```sh
./run-limited.sh env LR=1e-5 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 bash engine/scripts/dual-mode/q4-study/final-phase.sh M1
```

## Use the optional backbone

Download `gemma-M1-token-Q5_K.gguf`, `adapter-f32.gguf`, `head-f32.gguf` and the accompanying `decision-config.json` from the [model distribution](https://huggingface.co/P2Enjoy/gemma-4-E2B-it-D1A-GGUF). Follow the model card's server command and select `gemma-M1-token-Q5_K.gguf` with `-m`. The published configuration accepts both the original M1 and the optional backbone.
