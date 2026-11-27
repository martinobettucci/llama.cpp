"""Next-token KL from BF16 on documents of one s1-bench split: gen_kl.py PERPLEXITY SPLIT CHUNKS OUT NAME=MODEL ...

The first NAME=MODEL is the base (BF16). Each later model is scored on the same chunks with llama-perplexity
--kl-divergence on CUDA0. CONTEXT 512: each chunk scores its second half.
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CONTEXT = 512
binary, split, chunks, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
specs = [s.split("=", 1) for s in sys.argv[5:]]
out.mkdir(parents=True, exist_ok=True)


def number(log, pattern):
    m = re.search(pattern, log)
    if not m:
        raise ValueError(f"missing {pattern}")
    return float(m[1])


seen, docs = set(), []
for line in split.read_text().splitlines():
    state = json.loads(line)["request"]["state"]
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    if text not in seen and len(text) > 200:
        seen.add(text)
        docs.append(text)
corpus = out / "corpus.txt"
corpus.write_text("\n\n".join(docs) + "\n")
rows = {}
with tempfile.TemporaryDirectory(dir=out) as tmp:
    base = Path(tmp) / "base.logits"
    for i, (name, model) in enumerate(specs):
        cmd = [str(binary.resolve()), "-m", model, "-c", str(CONTEXT), "-b", str(CONTEXT), "-ub", "128", "--chunks", str(chunks),
               "-t", "2", "--threads-batch", "2", "--device", "CUDA0", "-ngl", "99", "--no-warmup", "--verbosity", "4",
               "--kl-divergence-base", str(base)]
        cmd += ["-f", str(corpus)] if i == 0 else ["--kl-divergence"]
        path = out / f"{name}.log"
        with path.open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        log = path.read_text()
        device = re.search(r"using device CUDA0 \(([^)]+)\)", log)
        mib = number(log, r"CUDA0\s+model buffer size\s*=\s*([\d.]+) MiB")
        if not device or mib <= 0:
            raise ValueError(f"no CUDA weight allocation in {path}")
        row = dict(model=model, sha256=hashlib.sha256(Path(model).read_bytes()).hexdigest(), bytes=Path(model).stat().st_size,
                   device=device[1], cuda_model_mib=mib)
        if i == 0:
            row["perplexity"] = number(log, r"Final estimate: PPL = ([\d.]+)")
        else:
            row.update(perplexity=number(log, r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), mean_kl=number(log, r"Mean\s+KLD:\s*([-\d.]+)"),
                       kl_p99=number(log, r"99\.0%\s+KLD:\s*([-\d.]+)"), top_token_percent=number(log, r"Same top p:\s*([\d.]+)"))
        rows[name] = row
        (out / "summary.json").write_text(json.dumps(dict(split=str(split), context=CONTEXT, chunks=chunks,
                                                          scored_tokens=chunks * (CONTEXT // 2 - 1),
                                                          corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
                                                          models=rows), indent=2) + "\n")
