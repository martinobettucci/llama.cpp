"""Alternate pristine and hybrid runs on one CUDA device and compare complete logits and streaming timings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path)
parser.add_argument("hybrid", type=Path)
parser.add_argument("backbone", type=Path)
parser.add_argument("bundle", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--lora", type=Path, action="append", default=[], help="chat adapter loaded by both binaries")
args = parser.parse_args()
args.output.mkdir()
bundle = ["--decision-adapter", args.bundle / "adapter-f32.gguf", "--decision-head", args.bundle / "head-f32.gguf",
          "--decision-config", args.bundle / "decision-config.json"]
common = ["--bench-chat", "12", "-m", args.backbone, "-c", "2048", "-np", "2", "-b", "256", "-ub", "128",
          "-t", "2", "--threads-batch", "2", "--device", "CUDA0", "-ngl", "99", "--no-warmup", "--jinja", "--reasoning", "off",
          *[x for lora in args.lora for x in ("--lora", lora)]]
files = {"upstream": [], "hybrid": []}
records = []
for iteration, name in enumerate(["upstream", "hybrid", "hybrid", "upstream"], start=1):
    binary = args.upstream if name == "upstream" else args.hybrid
    cmd = [str(s) for s in [binary.resolve(), *common, *(bundle if name == "hybrid" else [])]]
    output = args.output / f"{iteration}-{name}.jsonl"
    with output.open("w") as out, output.with_suffix(".log").open("w") as log:
        subprocess.run(cmd, stdout=out, stderr=log, check=True)
    rows = [json.loads(s) for s in output.read_text().splitlines()]
    placement = next(r["backend_memory"] for r in rows if r.get("phase") == "after_load")
    if not any(r["backend"] == "CUDA0" and r["model_bytes"] > 0 for r in placement):
        raise ValueError("missing CUDA weight allocation")
    probe = next(r for r in rows if "logits_sha256_after" in r)
    if probe["logits_sha256_after"] != probe["logits_sha256_before"]:
        raise ValueError("logits changed during test")
    records.append(dict(command=cmd, fingerprint=probe["logits_sha256_after"], backend_memory=placement))
    files[name].append(output)
(args.output / "runs.json").write_text(json.dumps(records, indent=2) + "\n")
if len({r["fingerprint"] for r in records}) != 1:
    raise ValueError("pristine and hybrid logits differ")
with (args.output / "metrics.json").open("w") as out:
    subprocess.run([sys.executable, Path(__file__).with_name("chat-metrics.py"),
                    "--upstream", *files["upstream"], "--hybrid", *files["hybrid"]], stdout=out, check=True)
