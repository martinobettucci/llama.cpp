"""Summarize matched streaming trials with one warmup omitted by the native harness."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(files):
    samples = []
    for path in files:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        runs = [row for row in rows if "chat_run" in row]
        if not runs or not any("logits_sha256_after" in row for row in rows):
            raise ValueError(f"incomplete run: {path}")
        samples.extend(runs)
    fields = {k: [r[k] for r in samples] for k in ("ttft_s", "total_s")}
    for k in ("prompt_per_second", "predicted_per_second"):
        fields[k] = [r["timings"][k] for r in samples]
    settings = {(r["timings"]["cache_n"], r["timings"]["prompt_n"], r["timings"]["predicted_n"]) for r in samples}
    if len(settings) != 1:
        raise ValueError("unequal workload in " + str(files))
    return dict(n=len(samples), cache_prompt_output_tokens=list(settings.pop()),
                percentiles={k: dict(zip(("p50", "p95", "p99"), map(float, np.percentile(v, [50, 95, 99]))))
                             for k, v in fields.items()})


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--upstream", type=Path, required=True, nargs="+")
parser.add_argument("--hybrid", type=Path, required=True, nargs="+")
args = parser.parse_args()
base, hybrid = summarize(args.upstream), summarize(args.hybrid)
if base["cache_prompt_output_tokens"] != hybrid["cache_prompt_output_tokens"] or base["n"] != hybrid["n"]:
    raise ValueError("the upstream and hybrid trials must have matching token and sample counts")
ratio = hybrid["percentiles"]["predicted_per_second"]["p50"] / base["percentiles"]["predicted_per_second"]["p50"]
print(json.dumps(dict(upstream=base, hybrid=hybrid, median_decode_change_percent=(ratio-1)*100), indent=2))
