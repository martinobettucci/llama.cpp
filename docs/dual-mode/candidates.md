# Decision checkpoint inventory

The counts below come from the safetensors headers at the linked revisions. The byte column covers tensor payloads in those files. Auxiliary files such as PyTorch-format heads are outside that column. A matching name and shape establishes a candidate for numerical comparison.

| Checkpoint | Tensors | Payload bytes | Integration evidence |
|---|---:|---:|---|
| [JohnP1/d1a-e2b-it](https://huggingface.co/JohnP1/d1a-e2b-it/tree/0b96589e3140efe5467a2a9d28eb3f3db262209c) | 414 | 99,780,608 | D1A v0.6 names the exact IT training revision. Separate LoRA, F32 pointer and scalar temperature. First native port. |
| [ninhnv/chon-1.0-e2b](https://huggingface.co/ninhnv/chon-1.0-e2b/tree/5ef9c07c77bfb7637637f1882743703ea139ee8e) | 410 | 386,531,328 | IT adapter rank 64, alpha 64. Reads option letters through the LM head. Grouping, reordered options and post-calibration matter for parity. |
| [StrandsAgents/strands-decider-E2B-gemma4-v1-2610](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v1-2610/tree/49942ec11bd4678fa916d6b5f1abf460063bc4db) | 416 | 299,354,112 | IT. Three seeds composed into a rank-48 adapter. Six head tensors and per-primitive calibration. |
| [StrandsAgents/strands-decider-E2B-gemma4-v2-2611](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611/tree/eca68159a790d1e7ff93559d166dc3fbe24d5975) | 2,012 | 10,247,141,318 | IT, merged. Dedicated readout and prefix-bidirectional attention without the sliding window. No separate adapter in this snapshot. |
| [BricksDisplay/jevling-e2b-v1](https://huggingface.co/BricksDisplay/jevling-e2b-v1/tree/8257dcaeb8935488629d08f0418dedcdd18e3673) | 1,951 | 10,208,596,934 | IT full checkpoint. Calibration is folded into the last norm. Cross-mode reuse requires recovering the original generative weights. |
| [JohnP1/d1a-e2b](https://huggingface.co/JohnP1/d1a-e2b/tree/42f61942442f06b9f4c572c071b63684f3ac0dea) | 414 | 99,780,608 | Pretrained trunk. The adapter geometry matches the IT variant, but the training base differs. |
| [sungwon1110/gemma4-e2b-gev](https://huggingface.co/sungwon1110/gemma4-e2b-gev/tree/47026a10c24f17f309c4fea65d5a86eea0e7b2e3) | 410 | 96,632,832 | Pretrained trunk, rank 16, alpha 32. The separate head is distributed in head.pt. |
| [onatm/gev-e2b](https://huggingface.co/onatm/gev-e2b/tree/ba812a5c846dbdbd14ee5c1f615f636bcaa42549) | 414 | 99,780,608 | Pretrained trunk. LoRA, pointer and calibration are public. At this revision the model card describes a private inference implementation. |
| [jeff-legacy/Jeff-Gemma4-E2B](https://huggingface.co/jeff-legacy/Jeff-Gemma4-E2B/tree/e0fbb941b29635acbc69af49021576027e79cfd6) | 541 | 9,257,922,118 | IT-derived text-only shards and a separate readout. After namespace alignment, 92 text tensors match Google IT byte for byte and 448 changed. |
| [devops-thiago/classone-gemma4-e2b](https://huggingface.co/devops-thiago/classone-gemma4-e2b/tree/2ba24ffa7716c132485c6b441b0a34bb723749ac) | 540 | 9,257,138,758 | The v1.1 repair card identifies unmodified IT text and per-layer embeddings plus v1.0 heads. Stage 2 can shortlist 16 options. All 540 distributed trunk tensors matched the original IT text and PLE tensors byte for byte. The three heads are in a separate PyTorch-format file. |
| [mlx-community/gemma-4-e2b-it-OptiQ-4bit-decision](https://huggingface.co/mlx-community/gemma-4-e2b-it-OptiQ-4bit-decision/tree/e833529ae8ad5a276221fb3011b6372d86f258bf) | 3,039 | 5,380,710,350 | Trained on the MLX OptiQ 4-bit trunk. Joint schema head has 122 tensors. Porting needs an equivalent quantized base and readout. |
| [System One Open](https://github.com/mithalouni/system-one-open/tree/77f1f7cccf8aa752e0ed7edcc8d2094bac707bdc) | — | — | The reference repository documents attention LoRA training on IT. Its README places merged weights on a Modal volume and marks the Hugging Face upload as pending. No tensor payload was obtained from that repository. |

## First implementation choice

D1A E2B-it exposes both learned components separately and names the Google revision used in training. Its original runtime supplies the delimiter order, the hidden states required by the pointer and the calibration rule. That made it possible to build and exercise both paths with the existing llama.cpp scheduler. Chon adds a larger adapter. Strands v1 adds three composed seeds. ClassOne v1.1 permits exact head-only weight sharing on the text trunk. Its codebook and staged scoring require a different readout. The matched reference runs below cover three public samples. The workspace CUDA qualification records the independently loaded two-process memory control alongside the hybrid.

## Separate LoRA measurements

The six PEFT adapters and the OptiQ MLX adapter each contain 205 matched A/B pairs. For each target, reduced QR factorizations of B and A-transpose reduce the singular-value calculation for the effective update to a square matrix of the configured rank. The numbers below use the actual source factors and alpha/r scaling. The last column gives the minimum, median and maximum number of singular values needed to explain 99% of the squared Frobenius norm across the 205 updates.

| Adapter | Rank | Alpha | Scale | Parameters | Rank at 99% energy |
|---|---:|---:|---:|---:|---:|
| D1A E2B-it | 16 | 32 | 2 | 24,158,208 | 1 / 14 / 16 |
| D1A E2B pretrained | 16 | 32 | 2 | 24,158,208 | 3 / 15 / 16 |
| Strands v1 | 48 | 96 | 2 | 72,474,624 | 4 / 41 / 47 |
| Chon | 64 | 64 | 1 | 96,632,832 | 11 / 47 / 61 |
| Gev sungwon1110 | 16 | 32 | 2 | 24,158,208 | 3 / 14 / 16 |
| Gev onatm | 16 | 32 | 2 | 24,158,208 | 1 / 14 / 16 |
| OptiQ MLX | 16 | direct scale | 1 | 24,158,208 | 3 / 13 / 16 |

D1A E2B-it targets attention Q/K/V/output and feed-forward gate/up/down projections where those weights exist. The 24,158,208 factors occupy 96,632,832 bytes in F32 and would occupy 48,316,416 bytes in BF16. The two low-rank multiplications across all targets add approximately 48.3 million floating-point operations per input token, counting a multiply-add as two operations. This arithmetic estimate excludes memory traffic and kernel dispatch. The deployed F32 LoRA buffer measured 96,632,832 bytes. The 786,944 head parameters occupy 3,147,776 bytes of tensor payload. Detailed spectra are generated by `scripts/dual-mode/adapter-spectrum.py`.

## ClassOne v1.1 payload comparison

Both ClassOne shards passed their pinned LFS SHA-256 checks. After aligning the text model namespace, all 540 candidate tensors had the same shape, dtype and raw SHA-256 as the corresponding Google IT tensors. They contain 9,257,138,758 identical bytes, or 100% of the candidate trunk and 90.35% of Google's complete multimodal payload. The remaining 1,471 Google tensors are absent from the ClassOne shards. The 12,092,177-byte auxiliary file contains 33 BF16 tensors with 6,039,558 parameters (12,079,116 payload bytes). The yes/no head contains seven tensors and the choice and score heads each contain thirteen. The published runtime promotes the heads to FP32. Parameter counts and hashes for each tensor are in `audit/differentials/classone-heads.json`. Per-tensor hashes and norms are in the workspace's `audit/differentials/classone-it.json`.

## Reference inference on the RTX 4070 Laptop GPU

The published ClassOne Stage 2 reader at `d615e28fadd7ecac6b97512404645e61d5b9cb88` loaded its three auxiliary heads strictly, promoted them to FP32 and evaluated the verified text checkpoint. It held 4,583,676,440 parameter bytes on the RTX. Each of the 108 requests invoked the first decoder layer once on CUDA. JevBench Brier score was 0.441 with median latency 38.3 ms. The adapter-based D1A IT scored 0.109 and 54.9 ms on the same 72 JevBench inputs in its PyTorch reference. The public score rubrics are one-based in ClassOne and zero-based in the case file. The evaluator preserves the original JSON and aligns those indices only when calculating metrics.

The ClassOne codebook has 180 entries. On exact-code lookup requests, the runtime selected the correct key with 32 and 63 options in one pass. With 64 and 180 options it selected the correct key after a second pass on the shortlist. The published reader rejected 255 options before the first decoder call. The 108-case results are in `benchmarks/cuda-classone.jsonl` and `benchmarks/cuda-classone-metrics.json`. The boundary traces are in `benchmarks/cuda-classone-codebook/results.jsonl`.

The original D1A, Chon, ClassOne and Strands runtimes and the published Jevling readout received the same 108 typed requests. Counts are correct choices against the dataset labels. Each runtime used a BF16 decoder with per-layer embeddings on the host.

| Runtime | JevBench original (72) | Kev sample (24) | Strands generated sample (12) | Total (108) |
|---|---:|---:|---:|---:|
| D1A IT | 68 | 20 | 8 | 96 |
| D1A pretrained, original training backbone | 57 | 17 | 2 | 76 |
| Chon | 68 | 16 | 10 | 94 |
| ClassOne v1.1, published Stage 2 | 47 | 10 | 5 | 62 |
| Jeff Gemma4 v1.0, public release reader | 67 | 15 | 6 | 88 |
| Jevling BF16 | 68 | 15 | 7 | 90 |
| Strands v1 | 68 | 16 | 11 | 95 |
| Strands v2 | 70 | 15 | 11 | 96 |

The two Strands runtimes reported one output token per request. Their calibrated probability API rounds each probability to four decimals. The metric calculation normalizes these distributions after checking the maximum possible rounding error. The saved JSONL preserves each original response. Strands v1 used the Google IT revision named in its provenance and placed 4,849,416,704 parameter bytes on CUDA. Strands v2 placed 4,896,606,720 bytes on CUDA.

D1A and Strands v2 tied overall and differed by suite. D1A matched the target architecture with a standalone rank-16 adapter, a compact pointer head, and prefill-only decisions. Chon has four times as many LoRA parameters and Strands v1 has three times as many. The Strands v2 storage and approximation costs are measured below.

### Selection on the common workstation

The numerical columns below use the same 72 JevBench questions on the RTX. Brier score and expected calibration error (ECE) use the returned probabilities. Median latency covers a single request through each Python reader with the model already loaded. Source payload means specialization weights in the publisher's representation; for merged checkpoints it includes the complete unmatched tensors against Google IT. The deployed native Q8 D1A adapter and head instead occupy 99,782,448 allocated bytes. All byte counts exclude the common backbone.

| Reader | Source payload, bytes | Brier | ECE | Median ms | Requirements for a shared native engine |
|---|---:|---:|---:|---:|---|
| D1A IT | 99,780,608 | .109 | .055 | 54.9 | Conditional rank-16 adapter and four-tensor pointer. Native Q8 passed generation, decision and concurrent tests. |
| ClassOne | 12,079,116 | .441 | .196 | 38.3 | Exact IT text trunk. Separate heads, letter codebook and shortlist. The tested reader supports up to 180 codes. |
| Chon | 386,531,328 | .082 | .053 | 60.3 | Separate rank-64 adapter. Reproduce grouped letter scoring and calibration, including the second pass for large choices. |
| Strands v1 | 299,354,112 | .156 | .160 | 59.1 | Three-seed composition and six head tensors. Match per-primitive calibration. |
| Strands v2 | 3,726,898,176 | .044 | .035 | 45.0 | Merged weights and different prefix attention. The approximation study below quantifies the residual at each tested rank. |
| Jevling | 3,671,067,648 | .087 | .034 | 40.8 | Merged projections and updated final norm. Chat needs the original norm and weights. |
| Jeff | 4,560,212,992 | .112 | .043 | 39.9 | Full-weight training and a separate 255-code readout. The merged projection deltas retain high residuals even at rank 64. |

Section 7 of the brief gives memory 35%, quality 20%, architecture 15%, latency 10%, integration 10%, quantization and backends 5%, and licensing and reproducibility 5%. Exact sharing and preservation of ordinary chat are mandatory before those preferences apply. ClassOne provides the smallest directly shareable specialization but loses 34 correct decisions to D1A across the 108 matched requests. Strands v2 achieves the best JevBench calibration in this comparison but requires changes to both the shared weights and the attention graph. D1A reproduces the published reader on BF16 and Q8 with the original chat logits and a single resident backbone. Only D1A has measured native latency, quantization parity and concurrency here. A weighted numerical total for the other ports would require those measurements. The source licenses used for redistribution are recorded in the release notices and in each pinned Hub manifest.

## Strands v2 merged weights

The SHA-256-verified merged file contains 2,011 tensors with matching names and shapes in the Google IT training snapshot. Of these, 1,736 match byte for byte and 275 BF16 tensors changed. The separate readout adds one tensor. The unchanged buffers account for 6,520,243,142 bytes (63.63% of the Google backbone). Storing every changed tensor and the readout in their published representations would add 3,726,898,176 bytes. The per-layer embedding table matches exactly.

Of the 245 attention and MLP projection matrices, 205 changed. In each changed matrix, a 64 × 64 submatrix of the BF16 weight difference had numerical rank above 48 in FP64. Across all 245 complete projection matrices, a randomized SVD on the RTX 4070 Laptop GPU achieved relative Frobenius residuals of 42.47% at rank 16, 29.40% at rank 48 and 25.31% at rank 64. These residuals measure reconstruction of the published differences. Task accuracy with an approximated adapter would require a separate inference evaluation. The Strands prefix-bidirectional attention and dedicated readout also require a separate decision graph.

See the workspace results in `audit/differentials/strands-v2-it.json` and `audit/differentials/strands-v2-rank-cuda.json`. The comparison used `audit-models.py` on the backbone plus readout and `merged-rank.py` on the matched decoder projections.


## Jevling merged weights

The verified BF16 checkpoint contains 1,951 tensors. The comparison with Google IT found 1,745 byte-identical tensors and 206 modified tensors. The other 60 Google tensors are absent from this export. Both the ordinary token embedding table and the per-layer embedding table match exactly. All 205 retained decoder attention/MLP projection weights changed, as did the final text normalization weight. Exact sharing covers 6,537,529,286 bytes (63.80% of Google IT). Storing the unmatched weights as published would add 3,671,067,648 bytes. See `audit/differentials/jevling-it.json` for each tensor.

The published reader tokenizes the state and each question separately, reads the logits of answer letters at the last token of each question and applies softmax. The model card states that calibration at temperature 1.10 was folded into the final normalization. This changes a chat weight as well as the decision logits. [Jevling model card at the audited revision](https://huggingface.co/BricksDisplay/jevling-e2b-v1/blob/8257dcaeb8935488629d08f0418dedcdd18e3673/README.md)

On the matched suite, the BF16 Jevling reader used 4,559,518,208 bytes of CUDA decoder parameters. Each of the 108 requests invoked the first text decoder layer once and produced zero output tokens. The runner follows the published segmented prompt, with string levels for scores and compact JSON for structured fields. It gathers logits at the answer position and applies softmax over the eligible single-token letters. The checkpoint already includes temperature in its final normalization. Result rows are in `benchmarks/cuda-jevling.jsonl`.

## Jeff-Gemma4-E2B v1.0

The two verified shards contain 540 text tensors. The 92 exact matches include the 4,697,620,480-byte per-layer token embedding table. The other 448 tensors changed. Jeff also stores a dedicated 255 × 1,536 BF16 readout. In total 4,697,709,126 bytes are shareable with the complete Google IT checkpoint (45.85%). Preserving all unmatched Jeff tensors in their original representations would add 4,560,212,992 bytes. The 1,471 remaining Google tensors are absent from the text-only export. The per-tensor hashes and errors are recorded in `audit/differentials/jeff-it.json`.

The training configuration names the same Google IT revision as D1A. Jeff's full-weight fine-tune reads option codes, applies a scalar temperature of 1.01919 and uses a restricted set of answer logits. Its model card reports 81.6% panel accuracy and 29 ms per request on an RTX PRO 6000. The publisher used a separate panel and workstation. [Jeff model card at the audited revision](https://huggingface.co/jeff-legacy/Jeff-Gemma4-E2B/blob/e0fbb941b29635acbc69af49021576027e79cfd6/README.md)

### Low-rank approximation on the RTX

Jeff's v1.0 release tag resolves to `23db01ac8d3257809f2dff3da8de9dbbc9ef78c3`. Its Gemma reader loads the published two-shard model and readout, applies the checkpoint temperature and uses the model's chat template. The 108 requests each executed the first decoder block once on the RTX with 4,560,301,568 parameter bytes on CUDA. The recorded outputs and suite metrics are `benchmarks/cuda-jeff.jsonl` and `benchmarks/cuda-jeff-metrics.json`. The training commit named in the checkpoint could not be retrieved from the published repository. Its recorded decoder-source hash differs from the release tag. These are results for the released reader. [Jeff v1.0 serving code](https://github.com/firelex/jeff/blob/23db01ac8d3257809f2dff3da8de9dbbc9ef78c3/src/jeff/decoder.py)

Jeff and Jevling each retain 205 of Google's 245 decoder attention and MLP projections. The CUDA comparison covered each retained matrix in full. Each report also identifies the 40 omitted reference projections. The table gives achieved Frobenius residuals relative to the total difference over the retained matrices.

| Merged checkpoint | Rank 16 | Rank 48 | Rank 64 |
|---|---:|---:|---:|
| Jeff | 82.18% | 72.51% | 69.34% |
| Jevling | 14.69% | 14.29% | 14.13% |

Jevling's projection differences admit a closer approximation than Jeff's. An approximation of its projections still leaves an independently changed final normalization weight and requires a decision-quality evaluation. The exact standalone D1A adapter avoids that approximation. Reproduction uses `merged-rank.py --allow-missing` with the full Google IT file and the candidate file containing its decoder projections. Reports are `audit/differentials/jeff-rank-cuda.json` and `audit/differentials/jevling-rank-cuda.json`.

## Google pretrained and instruction-tuned backbones

The Google pretrained checkpoint at `433813a669639fd7eaa83155828e9000ed357d53` has the same 2,011 tensor shapes as the Google IT training snapshot. Of these, 1,486 tensors matched byte for byte and 525 changed. Exact matches account for only 949,141,890 bytes (9.26% of the model). Both embedding tables changed. Their relative Frobenius differences with IT were 0.6387 for token embeddings and 0.3530 for per-layer embeddings. The measured files and per-tensor statistics are in `audit/differentials/google-pretrained-it.json`.

The pretrained D1A and sungwon1110 Gev training metadata name Google pretrained revision `d29ff6b45f081a49ee2733a859c9c9c2d95d1a6f`. Their 16-rank adapters have the same target dimensions as D1A IT. The two D1A F32 pointer heads also have matching shapes, but all four tensors differ. The official training-revision manifest and the later pretrained snapshot name the same verified model SHA-256, `76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57`. The pretrained D1A replay used its own training revision for the configuration, tokenizer and weights. The RTX held 4,610,982,400 parameter bytes during both D1A reference runs. Their measured results are in the table above. The production bundle pins the IT checkpoint and its separately trained head. [Pretrained D1A provenance](https://huggingface.co/JohnP1/d1a-e2b) · [Gev training provenance](https://huggingface.co/sungwon1110/gemma4-e2b-gev)

## Other scoring paths

**D1A pretrained, MLX 8-bit export.** At revision `41e8369c4d018617e3c90993209780b5ce36a41a` the verified text, media and head files contain 4,698,323,910 tensor bytes. Relative to Google pretrained BF16, 1,673 complete tensors match byte for byte, accounting for 952,030,150 bytes (9.29%). A further 278 tensors have different shapes in the packed export. The 560 additional names include quantization data. The four F32 pointer tensors match the original pretrained D1A head exactly, for all 3,147,776 bytes. Using that head with the Google IT model would change its training backbone. The reports are `audit/differentials/d1a-mlx8-pretrained.json` and `d1a-mlx8-head.json`. [Published checkpoint](https://huggingface.co/mlx-community/d1a-e2b-8bit/tree/41e8369c4d018617e3c90993209780b5ce36a41a)

**Chon.** The HF reader uses the existing LM head at the final prompt position and gathers its answer-letter logits. It applies type-specific temperatures of 0.9928 for choice, 0.503 for yes/no and 0.8899 for score, followed by the configured post-calibration. For large choices, the pinned implementation handles at most 16 labels per group. A 32-option question needs two group scores followed by a score between the winners. A 255-option question needs 16 group scores and a final score between their winners. Group scores may share a batched forward call. The final probability is the group probability times the conditional probability within that group. [Pinned inference code](https://github.com/xoai/chon/blob/455e7b95853364a575253f8d960c9b04b51fe050/chon/infer.py)

On the RTX with the unmerged Chon adapter, the first text decoder layer ran twice for both long-choice fixtures. The 32-way request used a batch of two 129-token rows, then one 44-token row. The 255-way request used a batch of sixteen 146-token rows, then one 140-token row. Both used zero output tokens. These are actual forward invocations recorded in `benchmarks/cuda-chon-long-options.jsonl`.

**System One Open.** The public trainer supports attention-only LoRA on Q/K/V/output projections with alpha equal to twice the rank. The inference code extracts hidden rows at answer slots and projects them onto selected rows of the existing LM head. Its server calls that engine for typed requests. The repository reports 78.31% accuracy on its in-task panel and 74.16% on its held-out panel for the E2B run. These are publisher measurements. Repeating them requires the trained checkpoint on the publisher's Modal volume. [Inference implementation](https://github.com/mithalouni/system-one-open/blob/77f1f7cccf8aa752e0ed7edcc8d2094bac707bdc/s1/engine.py) · [Published evaluation](https://github.com/mithalouni/system-one-open/blob/77f1f7cccf8aa752e0ed7edcc8d2094bac707bdc/results/e2b-full.summary.json)

**Gev.** The fingerprint-verified sungwon1110 head contains four F32 tensors (786,944 parameters, 3,147,776 payload bytes). The publisher describes separate causal question rows continuing a cached state and reports its own FP32 cached-versus-training comparison. The onatm variant publishes a pointer and a fitted temperature of 1.6245. Its private serving implementation limits independent reproduction. [sungwon1110 checkpoint](https://huggingface.co/sungwon1110/gemma4-e2b-gev) · [onatm checkpoint](https://huggingface.co/onatm/gev-e2b)

The Gev patch for Kev commit `0c142be` maps the state, question, option start, option end and decision markers to `<unused0>` through `<unused4>` and prepends Gemma's BOS. It routes sliding-window backbones through one causal row per question, so other questions do not shift a branch's window relative to its state. Serving can prefill the common state once and continue each branch from a copy of its cache. The publisher reports a maximum probability difference of 1.1e-5 between cached serving and its FP32 training path on a 2,172-token state. This figure comes from the publisher. The verified adapter targets Q, K, V, output, gate, up and down projections on the pretrained checkpoint. The adapter and pointer therefore cannot establish parity on the IT backbone used here. [Published Gemma patch](https://huggingface.co/sungwon1110/gemma4-e2b-gev/blob/47026a10c24f17f309c4fea65d5a86eea0e7b2e3/kev-gemma4.patch)

**OptiQ Decision.** The pinned configuration specifies affine, 4-bit MLX quantization with groups of 64 and per-module overrides. Its rank-16 adapter uses scale 1.0. The joint head uses hidden width 1,536, internal width 512, two routing layers, four layers and eight heads. Three fitted temperatures are stored alongside the head. A GGML port would need to match the packed weight groups, the head and the calibration against the original reader. The model card describes training on the benchmark's own train split. [OptiQ snapshot and configurations](https://huggingface.co/mlx-community/gemma-4-e2b-it-OptiQ-4bit-decision/tree/e833529ae8ad5a276221fb3011b6372d86f258bf)


The original OptiQ MLX base snapshot at `977e9a6008a8e59c1e979a1307087767eafeb6b9` shares the complete text and media weight files with OptiQ Decision by published SHA-256, verified against the local decision payload. The model configuration, tokenizer and quantization metadata match too. Relative to this packed MLX base, specialization adds 96,632,832 bytes of adapters and 57,797,640 bytes of head tensors, or 2.95% of the original weight payload. Relative to Google BF16, only 951,831,238 bytes can be shared exactly and 292 tensors have different packed shapes. The checkpoint's own quantization metadata reports 5.258 achieved bits per weight. The precise scope and two base revisions are recorded in `audit/differentials/optiq-mlx-base.json` and `optiq-it.json`.
