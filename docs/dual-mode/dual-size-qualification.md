# E2B and E4B decision qualification

The physical NVIDIA GeForce RTX 4070 Laptop GPU ran each profile separately. Both routes use the same backbone. The test partition holds 1521 cases and the extended partition holds 1426. Their case identifiers, request bodies and states are disjoint from each other and from the 400 development cases. All decision requests produced zero generated tokens.

## Independent cold decisions

ECE uses ten confidence bins. Brier is the sum of squared errors across classes per case. NLL uses natural logarithms. Latencies are single-request measurements after model startup, with two 8192-token slots for the native engines.

| Profile | Correct | Accuracy | ECE | Brier | NLL | p50 / p95 (ms) | Decisions/s |
|---|---|---|---|---|---|---|---|
| E2B Q4 WSP | 1708 / 2947 | 57.96% | 0.0567 | 0.5222 | 1.1001 | 60.6 / 417.8 | 9.01 |
| E4B Q4 | 1960 / 2947 | 66.51% | 0.0415 | 0.4323 | 0.9143 | 98.9 / 677.5 | 5.53 |
| E4B Q8 | 1973 / 2947 | 66.95% | 0.0348 | 0.4261 | 0.9041 | 118.5 / 727.4 | 4.90 |
| E4B Torch | 1969 / 2947 | 66.81% | 0.0324 | 0.4259 | 0.9042 | 540.7 / 962.0 | 1.64 |

## Correct answers by held-out suite

| Suite | Cases | E2B Q4 WSP | E4B Q4 | E4B Q8 | E4B Torch |
|---|---|---|---|---|---|
| kev-noul | 250 | 203 | 212 | 217 | 217 |
| kev-choice | 450 | 322 | 362 | 356 | 355 |
| kev-score | 100 | 54 | 55 | 51 | 52 |
| jevbench-hard | 111 | 48 | 57 | 55 | 56 |
| jevbench-easy | 48 | 48 | 48 | 48 | 48 |
| strands-generated_v16_eval | 300 | 194 | 230 | 228 | 229 |
| strands-adequacy_gen_eval | 252 | 172 | 196 | 200 | 199 |
| strands-flips_v20_eval | 10 | 7 | 4 | 4 | 4 |
| historical | 108 | 93 | 95 | 96 | 96 |
| reserved-kev | 320 | 255 | 261 | 266 | 266 |
| external-mmlupro | 998 | 312 | 440 | 452 | 447 |

The 998 external MMLU-Pro cases cover academic subjects. The other suites include document adequacy, policies, routing, classification and ordinal scoring. The ten-case flips subset has limited precision. The full metrics also group every case by scenario and question type. [Metrics by scenario and question type](dual-size-metrics.json)

## Development selection

Each entry below uses the same 400 development cases and the published adapter and pointer head. No holdout labels entered a training update.

| Profile | Correct / 400 | Brier |
|---|---|---|
| E2B Q4 WSP | 266 | 0.4558 |
| E4B Q4 | 301 | 0.3597 |
| E4B Q8 | 305 | 0.3528 |

## Profile selection

E4B Q4 is the balanced choice on this RTX. It improves held-out decision accuracy by 8.55 percentage points over E2B Q4 WSP and uses about 3.5 GiB of GPU memory at two 8192-token slots. E2B Q4 WSP suits latency-sensitive chat and repeated short decisions. Median decode throughput in 24 streaming trials was 116.2 tokens/s for E2B and 66.0 for E4B Q4. E4B Q8 suits accuracy- and calibration-sensitive requests when another roughly 2 GiB of GPU memory is available. Its advantage over E4B Q4 was 13 correct decisions out of 2947. Q4 scored higher on some suites. When preserving the upstream decision or its probability matters, prefer E4B Q8. Its winning label matched upstream on 98.81% of cases versus 92.64% for Q4. The largest single probability differences were 0.1412 and 0.4501, respectively.

## Serving with the cache enabled

Each live HTTP replay used the normal cache, the same held-out requests and a single client. Both sizes processed 1179445 logical input tokens. E2B Q4 WSP reused 234754, answered 1709 cases correctly and kept the cold winning label in 2876 cases. E4B Q4 reused 122372, answered 1957 correctly and kept the cold label in 2926. Prefix length and CUDA batch geometry can affect probabilities. Across four isolated outlier probes, inserting an intervening chat added zero measured probability error. With a single-token microbatch each probe matched its cold response exactly. Hardware and cold/warm latency measurements are in the fork's `docs/dual-mode/prefix-cache.md`.

## Original unmerged E4B reference

The original JohnP1 checkpoint ran on its pinned Google backbone in Torch. Its large per-layer table remained on the host and the decoder ran on CUDA. Agreement below compares each native winning label with the upstream winning label on the same case. Outside-boundary cases have a reference top-two probability margin greater than 0.05.

| Profile | All-case agreement | Outside-boundary cases | Outside-boundary agreement | Mean KL | Max probability error |
|---|---|---|---|---|---|
| E4B Q4 | 92.64% | 2619 | 96.75% | 0.01277 | 0.4501 |
| E4B Q8 | 98.81% | 2619 | 99.92% | 0.00048 | 0.1412 |

The official encoder and native encoder produced identical IDs and readout positions for 124 causal rows. The E4B sequence begins with BOS token 2. The following trace compares the 42 decoder layers on the same decision row. Layer indices start at zero. The divergence threshold is 1% relative L2. The head replay applies the original F32 head to the native final states.

| Backbone | First layer over 1% | Final relative L2 | Max raw score error | Head replay probability error |
|---|---|---|---|---|
| BF16 | l_out-16 | 0.02174 | 0.048452 | 0.00000003 |
| Q8_0 | l_out-15 | 0.04663 | 0.101355 | 0.00000000 |
| Q4_K_M | l_out-0 | 0.16812 | 0.396938 | 0.00000002 |

The entire 5,637,144,576-byte BF16 per-layer token table matched the Google safetensors bytes. On 58 distinct tokens in the trace, the maximum relative L2 error across the 42 layer slices was 0.04320 for the Q5_K table inside Q4_K_M and 0.00775 for Q8_0. All three converted backbones use the same F32 decision adapter and head.

The original stage-one checkpoint and labelled pull-request training set are private according to the D1A author. The published, unmerged adapter and head supplied the F32 conversion masters. The [upstream E4B checkpoint record](https://huggingface.co/JohnP1/d1a-e4b-it/tree/6b107019adc1be61b3398d8c6119ff18f0bdbf48) identifies the training sources and the exact Google revision.
