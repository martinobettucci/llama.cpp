"""Next-token KL from BF16 on documents of one s1-bench split: gen_kl.py PERPLEXITY SPLIT CHUNKS OUT NAME=MODEL ...

The first NAME=MODEL is the base (BF16). Each later model is scored on the same chunks with llama-perplexity
--kl-divergence on CUDA0. CONTEXT 512: each chunk scores its second half.
"""
import hashlib
import json
import os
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
body = ("\n\n".join(docs) + "\n").encode()
corpus_digest = hashlib.sha256(body).hexdigest()
settings = dict(split=str(split), context=CONTEXT, chunks=chunks, scored_tokens=chunks * (CONTEXT // 2 - 1),
                corpus_sha256=corpus_digest)
base_layers = os.environ.get("S1_KL_BASE_GPU_LAYERS", "99")
if base_layers != "99":
    settings["base_gpu_layers"] = base_layers
summary = out / "summary.json"
if summary.exists():
    saved = json.loads(summary.read_text())
    if saved.get("base_gpu_layers", "99") != base_layers or any(saved.get(k) != v for k, v in settings.items()):
        raise ValueError(f"{summary} belongs to a different corpus or chunk configuration")
    models = dict(specs)
    if next(iter(saved["models"]), None) != specs[0][0]:
        raise ValueError(f"{summary} uses a different reference model")
    for name, row in saved["models"].items():
        if name not in models:
            raise ValueError(f"{summary} contains an unexpected model {name}")
        with Path(models[name]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"{name} weights differ from {summary}")
    if set(saved["models"]) == set(models):
        print(f"Verified complete cached run {summary}")
        sys.exit(0)
    # Older versions published a partial summary after each model. Retry the whole matched comparison.
    with tempfile.NamedTemporaryFile(dir=out, prefix="partial-summary-", suffix=".json", delete=False) as backup:
        backup.write(summary.read_bytes())
    summary.unlink()
corpus.write_bytes(body)
rows = {}
with tempfile.TemporaryDirectory(dir=out) as tmp:
    base = Path(tmp) / "base.logits"
    for i, (name, model) in enumerate(specs):
        cmd = [str(binary.resolve()), "-m", model, "-c", str(CONTEXT), "-b", str(CONTEXT), "-ub", "128", "--chunks", str(chunks),
               "-t", "2", "--threads-batch", "2", "--device", "CUDA0", "-ngl", base_layers if i == 0 else "99", "--no-warmup", "--verbosity", "4",
               "--kl-divergence-base", str(base)]
        if i == 0 and base_layers == "auto":
            cmd += ["--fit", "on", "--fit-ctx", str(CONTEXT)]
        cmd += ["-f", str(corpus)] if i == 0 else ["--kl-divergence"]
        path = out / f"{name}.log"
        with path.open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        log = path.read_text()
        device = re.search(r"using device CUDA0 \(([^)]+)\)", log)
        mib = number(log, r"CUDA0\s+model buffer size\s*=\s*([\d.]+) MiB")
        if not device or mib <= 0:
            raise ValueError(f"no CUDA weight allocation in {path}")
        if int(number(log, r"(?:computing|perplexity) over (\d+) chunks")) != chunks:
            raise ValueError(f"unexpected measured chunk count in {path}")
        with Path(model).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        row = dict(model=model, sha256=digest, bytes=Path(model).stat().st_size,
                   device=device[1], cuda_model_mib=mib)
        if i == 0:
            row["perplexity"] = number(log, r"Final estimate: PPL = ([\d.]+)")
        else:
            row.update(perplexity=number(log, r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), mean_kl=number(log, r"Mean\s+KLD:\s*([-\d.]+)"),
                       kl_p99=number(log, r"99\.0%\s+KLD:\s*([-\d.]+)"), top_token_percent=number(log, r"Same top p:\s*([\d.]+)"))
        rows[name] = row
pending = out / "summary.json.part"
pending.write_text(json.dumps(dict(**settings, models=rows), indent=2) + "\n")
pending.replace(summary)
