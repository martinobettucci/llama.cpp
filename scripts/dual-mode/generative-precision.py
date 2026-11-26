"""Compare next-token predictions across Gemma precisions on matched public text."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


CONTEXT = 256
EXCERPTS_PER_SUITE = 6


def make_corpus(cases, output):
    groups = defaultdict(list)
    for line in cases.read_text().splitlines():
        case = json.loads(line)
        group = groups[case["suite"]]
        state = case["request"]["state"]
        if len(group) < EXCERPTS_PER_SUITE and isinstance(state, str):
            excerpt = " ".join(state.split()[:96])
            if excerpt and all(text != excerpt for _, text in group):
                group.append((case["id"], excerpt))
    if len(groups) != 3 or any(len(group) != EXCERPTS_PER_SUITE for group in groups.values()):
        raise ValueError("expected six distinct text excerpts from each public suite")
    entries = [entry for trio in zip(*groups.values(), strict=True) for entry in trio]
    output.write_text("\n\n".join(text for _, text in entries) + "\n")
    return [case_id for case_id, _ in entries]


def number(log, pattern):
    value = re.search(pattern, log)
    if not value:
        raise ValueError(f"missing output matching {pattern}")
    return float(value[1])


def compare(binary, models, cases, output):
    corpus = output / "corpus.txt"
    ids = make_corpus(cases, corpus)
    rows = {}
    variants = {name: models / "gemma" / f"gemma-4-E2B-it-{name}.gguf"
                for name in ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")}
    variants["Q4_K_M-ple-BF16"] = models / "ple-google-bf16/gemma-4-E2B-it-Q4_K_M-ple-BF16.gguf"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        logits = Path(tmp) / "bf16.logits"
        for name, model in variants.items():
            cmd = [str(binary.resolve()), "-m", str(model), "-c", str(CONTEXT), "-b", str(CONTEXT),
                   "-ub", "128", "-t", "2", "--threads-batch", "2", "--device", "CUDA0", "-ngl", "99",
                   "--no-warmup", "--verbosity", "4", "--kl-divergence-base", str(logits)]
            if name == "BF16":
                cmd.extend(["-f", str(corpus)])
            else:
                cmd.append("--kl-divergence")
            path = output / f"{name}.log"
            with path.open("w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            log = path.read_text()
            device = re.search(r"using device CUDA0 \(([^)]+)\)", log)
            mib = number(log, r"CUDA0\s+model buffer size\s*=\s*([\d.]+) MiB")
            if not device or mib <= 0:
                raise ValueError(f"missing physical device or weight allocation in {path}")
            chunks = int(number(log, r"(?:calculating perplexity|computing) over (\d+) chunks"))
            row = dict(device=device[1], cuda_model_mib=mib, chunks=chunks, command=cmd)
            if name == "BF16":
                row["perplexity"] = number(log, r"Final estimate: PPL = ([\d.]+)")
            else:
                row["perplexity"] = number(log, r"Mean PPL\(Q\)\s*:\s*([\d.]+)")
                row["mean_kl_from_bf16"] = number(log, r"Mean\s+KLD:\s*([-\d.]+)")
                row["top_token_agreement_percent"] = number(log, r"Same top p:\s*([\d.]+)")
                if chunks != rows["BF16"]["chunks"]:
                    raise ValueError("evaluated chunk counts differ")
            rows[name] = row
    return dict(context=CONTEXT, scored_tokens=rows["BF16"]["chunks"] * (CONTEXT // 2 - 1), case_ids=ids,
                corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(), precisions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    result = compare(args.binary, args.models, args.cases, args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
